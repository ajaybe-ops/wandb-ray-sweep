"""Deterministic synthetic teacher-student regression and the training loop.

Why synthetic data?  The sweep must be reproducible on a laptop and in CI
without downloading a dataset or requiring a GPU.  A fixed random teacher MLP
generates a non-linear regression target; a student MLP is trained with AdamW.
The task is deliberately small but sensitive to both ``learning_rate`` and
``weight_decay``, so the sweep has a real signal.

The training loop is a *pure function* (:func:`train_once`).  The Ray Tune
trainable and the driver-side reproducibility check both call it, which is what
makes the repro assertion meaningful: there is no second implementation that
could drift.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

# Imported before numpy/torch on purpose: ``utils`` pins BLAS/OpenMP threads
# before torch is imported (see the comment there).
try:  # imported as ``src.train`` (tests / ``python -m src.sweep``)
    from .utils import (
        atomic_write_json,
        derive_trial_seed,
        ensure_dir,
        seed_everything,
    )
except ImportError:  # imported as ``train`` (``python src/sweep.py``)
    from utils import (  # type: ignore[no-redef]
        atomic_write_json,
        derive_trial_seed,
        ensure_dir,
        seed_everything,
    )

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetConfig:
    """A fixed, fully synthetic regression problem."""

    n_train: int = 8192
    n_val: int = 2048
    n_features: int = 48
    teacher_hidden: int = 64
    noise: float = 0.35
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_train < 1 or self.n_val < 1:
            raise ValueError("n_train and n_val must be positive")
        if self.n_features < 1 or self.teacher_hidden < 1:
            raise ValueError("n_features and teacher_hidden must be positive")
        if self.noise < 0:
            raise ValueError("noise must be non-negative")


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 256
    depth: int = 2
    batch_size: int = 128

    def __post_init__(self) -> None:
        if self.hidden < 1:
            raise ValueError("model.hidden must be >= 1")
        if self.depth < 1:
            raise ValueError("model.depth must be >= 1")
        if self.batch_size < 1:
            raise ValueError("model.batch_size must be >= 1")


@dataclass(frozen=True)
class TrainConfig:
    """Everything needed for one deterministic training run."""

    learning_rate: float
    weight_decay: float
    epochs: int
    seed: int
    data_seed: int
    dataset: DatasetConfig
    model: ModelConfig
    trial_id: str = "repro"
    checkpoint_path: Path | None = None
    progress_path: Path | None = None

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")


@dataclass(frozen=True)
class TrainResult:
    """Outcome of :func:`train_once`."""

    best_val_loss: float
    best_epoch: int
    final_val_loss: float
    seed: int
    history: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "final_val_loss": self.final_val_loss,
            "seed": self.seed,
            "history": list(self.history),
        }


EpochCallback = Callable[[dict[str, Any]], None]


class NonFiniteLossError(RuntimeError):
    """Raised when the loss becomes NaN/Inf (the trial is marked failed)."""


# ---------------------------------------------------------------------------
# Deterministic data
# ---------------------------------------------------------------------------
def _teacher_weights(
    n_features: int, hidden: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random teacher MLP, drawn with NumPy so it is independent of Torch RNG."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, math.sqrt(2.0 / n_features), size=(hidden, n_features))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, math.sqrt(2.0 / hidden), size=(1, hidden))
    b2 = np.zeros(1)
    return (
        w1.astype(np.float32),
        b1.astype(np.float32),
        w2.astype(np.float32),
        b2.astype(np.float32),
    )


def make_dataset(
    cfg: DatasetConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the train/val tensors deterministically from ``cfg.seed``."""
    rng = np.random.default_rng(cfg.seed)
    x_train = rng.standard_normal((cfg.n_train, cfg.n_features)).astype(np.float32)
    x_val = rng.standard_normal((cfg.n_val, cfg.n_features)).astype(np.float32)

    w1, b1, w2, b2 = _teacher_weights(cfg.n_features, cfg.teacher_hidden, cfg.seed)
    hidden_train = np.tanh(x_train @ w1.T + b1)
    hidden_val = np.tanh(x_val @ w1.T + b1)
    y_train = (hidden_train @ w2.T + b2).ravel()
    y_val = (hidden_val @ w2.T + b2).ravel()
    y_train = y_train + cfg.noise * rng.standard_normal(cfg.n_train).astype(np.float32)
    y_val = y_val + cfg.noise * rng.standard_normal(cfg.n_val).astype(np.float32)

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-8
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    return (
        torch.from_numpy(np.ascontiguousarray(x_train)),
        torch.from_numpy(np.ascontiguousarray(y_train)).unsqueeze(1),
        torch.from_numpy(np.ascontiguousarray(x_val)),
        torch.from_numpy(np.ascontiguousarray(y_val)).unsqueeze(1),
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _linear(
    in_features: int, out_features: int, generator: torch.Generator
) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    with torch.no_grad():
        scale = math.sqrt(2.0 / max(in_features, 1))
        layer.weight.copy_(
            torch.randn(out_features, in_features, generator=generator) * scale
        )
        layer.bias.zero_()
    return layer


def build_model(input_dim: int, cfg: ModelConfig, seed: int) -> nn.Sequential:
    """Build the student MLP with an explicit generator (no global RNG)."""
    generator = torch.Generator().manual_seed(int(seed))
    layers: list[nn.Module] = []
    in_dim = input_dim
    for _ in range(cfg.depth):
        layers.append(_linear(in_dim, cfg.hidden, generator))
        layers.append(nn.ReLU())
        in_dim = cfg.hidden
    layers.append(_linear(in_dim, 1, generator))
    return nn.Sequential(*layers)


def _iter_batches(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    n = x.shape[0]
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield x[idx], y[idx]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: Path,
    state_dict: Mapping[str, torch.Tensor],
    cfg: TrainConfig,
    best_val_loss: float,
    best_epoch: int,
) -> None:
    """Atomically write the best-so-far model and its provenance."""
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "state_dict": dict(state_dict),
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "learning_rate": float(cfg.learning_rate),
            "weight_decay": float(cfg.weight_decay),
            "seed": int(cfg.seed),
            "data_seed": int(cfg.data_seed),
            "model": {
                "hidden": cfg.model.hidden,
                "depth": cfg.model.depth,
                "batch_size": cfg.model.batch_size,
            },
            "dataset": {
                "n_train": cfg.dataset.n_train,
                "n_val": cfg.dataset.n_val,
                "n_features": cfg.dataset.n_features,
                "teacher_hidden": cfg.dataset.teacher_hidden,
                "noise": cfg.dataset.noise,
            },
        },
        tmp,
    )
    tmp.replace(path)


def train_once(cfg: TrainConfig, on_epoch: EpochCallback | None = None) -> TrainResult:
    """Train one model deterministically.

    ``on_epoch`` is called *after* the checkpoint/progress are persisted, so an
    ASHA ``SystemExit`` raised by ``tune.report`` can never lose the current best
    epoch.  The callback is what couples the pure loop to Ray Tune.
    """
    seed_everything(cfg.seed)
    # ``data_seed`` is the single source of truth for the dataset; the seed
    # field on DatasetConfig is only a default used when building it directly.
    x_train, y_train, x_val, y_val = make_dataset(
        replace(cfg.dataset, seed=cfg.data_seed)
    )
    model = build_model(cfg.dataset.n_features, cfg.model, cfg.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.MSELoss()

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        shuffle = torch.Generator().manual_seed(cfg.seed + epoch)
        total_loss = 0.0
        seen = 0
        for xb, yb in _iter_batches(x_train, y_train, cfg.model.batch_size, shuffle):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = loss_fn(prediction, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * int(xb.shape[0])
            seen += int(xb.shape[0])
        train_loss = total_loss / max(seen, 1)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val))

        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise NonFiniteLossError(
                f"non-finite loss at epoch {epoch}: train={train_loss!r} val={val_loss!r}"
            )

        metrics: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": float(cfg.learning_rate),
            "weight_decay": float(cfg.weight_decay),
        }
        history.append(metrics)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
            if cfg.checkpoint_path is not None:
                save_checkpoint(
                    cfg.checkpoint_path, best_state, cfg, best_val_loss, best_epoch
                )

        if cfg.progress_path is not None:
            atomic_write_json(
                cfg.progress_path,
                {
                    "trial_id": cfg.trial_id,
                    "seed": cfg.seed,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "epochs_run": epoch,
                    "history": history,
                },
            )

        if on_epoch is not None:
            on_epoch(metrics)

    return TrainResult(
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        final_val_loss=float(history[-1]["val_loss"]),
        seed=cfg.seed,
        history=tuple(history),
    )


# ---------------------------------------------------------------------------
# Failure classification
# ---------------------------------------------------------------------------
def classify_failure(exc: BaseException) -> str:
    """Map an exception to a small, stable failure vocabulary."""
    if isinstance(exc, SystemExit):
        return "interrupted"
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted"
    if isinstance(exc, NonFiniteLossError):
        return "diverged"
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "oom"
    text = f"{type(exc).__name__}: {exc}".lower()
    if (
        "out of memory" in text
        or "cuda oom" in text
        or "cublas_status_alloc_failed" in text
    ):
        return "oom"
    return "error"


# ---------------------------------------------------------------------------
# Ray Tune trainable
# ---------------------------------------------------------------------------
def trainable(config: Mapping[str, Any]) -> dict[str, Any]:
    """Ray Tune entry point.

    The only W&B coupling is the driver-side logger callback in ``sweep.py``;
    this trainable is deliberately pure so it can be unit-tested without W&B.
    """
    import ray.tune as tune

    experiment: Mapping[str, Any] = config["_experiment"]
    trial_id = tune.get_context().get_trial_id()
    learning_rate = float(config["learning_rate"])
    weight_decay = float(config["weight_decay"])
    base_seed = int(experiment["seed"])
    data_seed = int(experiment["data_seed"])

    # Seed is a pure function of the *config*, never of trial order.  Replaying
    # the same config therefore reproduces the same model bit-for-bit.
    seed = derive_trial_seed(
        base_seed,
        {"learning_rate": learning_rate, "weight_decay": weight_decay},
    )

    checkpoint_dir = Path(experiment["checkpoint_dir"])
    progress_dir = Path(experiment["progress_dir"])
    failure_dir = Path(experiment["failure_dir"])
    cfg = TrainConfig(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        epochs=int(experiment["epochs"]),
        seed=seed,
        data_seed=data_seed,
        dataset=DatasetConfig(**experiment["dataset"]),
        model=ModelConfig(**experiment["model"]),
        trial_id=trial_id,
        checkpoint_path=checkpoint_dir / f"{trial_id}.pt",
        progress_path=progress_dir / f"{trial_id}.json",
    )

    try:
        result = train_once(cfg, on_epoch=lambda metrics: tune.report(dict(metrics)))
    except SystemExit:
        # ASHA asked us to stop between epochs.  Tune's own stop machinery
        # expects the SystemExit to propagate; checkpoint/progress are already
        # on disk because train_once persists before reporting.
        raise
    except BaseException as exc:
        ensure_dir(failure_dir)
        atomic_write_json(
            failure_dir / f"{trial_id}.json",
            {
                "trial_id": trial_id,
                "reason": classify_failure(exc),
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise

    return {
        "val_loss": result.best_val_loss,
        "best_val_loss": result.best_val_loss,
        "best_epoch": result.best_epoch,
        "final_val_loss": result.final_val_loss,
        "seed": seed,
    }
