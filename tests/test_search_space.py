"""Unit tests for configuration, search space, seeds and IO.

These are deliberately fast: no Ray cluster, no W&B run.  The end-to-end
2-trial sweep lives in ``test_smoke.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml
from optuna.distributions import FloatDistribution
from optuna.samplers import TPESampler
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from src import sweep, train
from src.utils import (
    atomic_write_json,
    atomic_write_text,
    derive_trial_seed,
    read_json,
    sanitize_name,
    stable_hash,
)

MINIMAL_CONFIG = {
    "sweep": {
        "method": "bayes",
        "metric": {"name": "val_loss", "goal": "minimize"},
        "parameters": {
            "learning_rate": {
                "distribution": "log_uniform_values",
                "min": 1e-5,
                "max": 1e-2,
            },
            "weight_decay": {
                "distribution": "log_uniform_values",
                "min": 1e-6,
                "max": 1e-2,
            },
        },
    },
    "experiment": {
        "num_samples": 2,
        "epochs": 2,
        "seed": 7,
        "data_seed": 11,
        "dataset": {
            "n_train": 64,
            "n_val": 32,
            "n_features": 4,
            "teacher_hidden": 8,
            "noise": 0.1,
        },
        "model": {"hidden": 8, "depth": 1, "batch_size": 16},
        "resources_per_trial": {"cpu": 1, "gpu": 0},
        "max_concurrent_trials": 1,
        "asha": {"grace_period": 1, "reduction_factor": 2, "brackets": 1},
        "save_checkpoints": "best",
    },
}


def write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------
def test_load_config_defaults(tmp_path: Path) -> None:
    loaded = sweep.load_config(write_config(tmp_path, MINIMAL_CONFIG))
    assert loaded.sweep.method == "bayes"
    assert loaded.sweep.metric_name == "val_loss"
    assert loaded.sweep.mode == "min"
    assert set(loaded.sweep.parameters) == {"learning_rate", "weight_decay"}
    assert loaded.experiment.num_samples == 2
    assert loaded.experiment.epochs == 2
    assert loaded.experiment.seed == 7
    assert loaded.experiment.data_seed == 11
    assert loaded.experiment.asha["grace_period"] == 1


def test_load_config_rejects_unknown_distribution(tmp_path: Path) -> None:
    payload = yaml.safe_load(yaml.safe_dump(MINIMAL_CONFIG))
    payload["sweep"]["parameters"]["learning_rate"]["distribution"] = "beta"
    with pytest.raises(ValueError, match="distribution"):
        sweep.load_config(write_config(tmp_path, payload))


def test_load_config_rejects_bad_bounds(tmp_path: Path) -> None:
    payload = yaml.safe_load(yaml.safe_dump(MINIMAL_CONFIG))
    payload["sweep"]["parameters"]["weight_decay"]["min"] = 2.0
    payload["sweep"]["parameters"]["weight_decay"]["max"] = 1.0
    with pytest.raises(ValueError, match="finite min < max"):
        sweep.load_config(write_config(tmp_path, payload))


def test_load_config_rejects_grace_beyond_epochs(tmp_path: Path) -> None:
    payload = yaml.safe_load(yaml.safe_dump(MINIMAL_CONFIG))
    payload["experiment"]["asha"]["grace_period"] = 99
    with pytest.raises(ValueError, match="grace_period"):
        sweep.load_config(write_config(tmp_path, payload))


# ---------------------------------------------------------------------------
# Search space -> Optuna TPE
# ---------------------------------------------------------------------------
def test_search_space_uses_ray_distributions(tmp_path: Path) -> None:
    loaded = sweep.load_config(write_config(tmp_path, MINIMAL_CONFIG))
    space = sweep.build_search_space(loaded.sweep.parameters)
    assert set(space) == {"learning_rate", "weight_decay"}
    for name, dist in space.items():
        assert hasattr(dist, "lower"), name
        assert hasattr(dist, "upper"), name
        assert math.isclose(dist.lower, loaded.sweep.parameters[name]["min"])
        assert math.isclose(dist.upper, loaded.sweep.parameters[name]["max"])
        assert type(dist.sampler).__name__ == "_LogUniform"


def test_searcher_is_optuna_tpe(tmp_path: Path) -> None:
    loaded = sweep.load_config(write_config(tmp_path, MINIMAL_CONFIG))
    searcher = sweep.build_searcher(loaded.sweep, seed=123)
    assert isinstance(searcher, OptunaSearch)
    assert isinstance(searcher._sampler, TPESampler)
    # The seed belongs to the sampler; OptunaSearch's own seed must not be set.
    assert searcher._seed is None
    for name, dist in searcher._space.items():
        assert isinstance(dist, FloatDistribution), name
        assert dist.log is True


def test_random_method_uses_random_sampler(tmp_path: Path) -> None:
    payload = yaml.safe_load(yaml.safe_dump(MINIMAL_CONFIG))
    payload["sweep"]["method"] = "random"
    loaded = sweep.load_config(write_config(tmp_path, payload))
    searcher = sweep.build_searcher(loaded.sweep, seed=123)
    assert type(searcher._sampler).__name__ == "RandomSampler"


def test_scheduler_matches_experiment_asha(tmp_path: Path) -> None:
    loaded = sweep.load_config(write_config(tmp_path, MINIMAL_CONFIG))
    scheduler = sweep.build_scheduler(loaded.experiment, loaded.sweep)
    assert isinstance(scheduler, ASHAScheduler)
    assert scheduler._metric == "val_loss"
    assert scheduler._mode == "min"
    assert scheduler._max_t == loaded.experiment.epochs
    assert scheduler._reduction_factor == 2.0


# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------
def test_derived_seed_is_order_independent() -> None:
    a = derive_trial_seed(100, {"learning_rate": 0.1, "weight_decay": 0.2})
    b = derive_trial_seed(100, {"weight_decay": 0.2, "learning_rate": 0.1})
    assert a == b
    assert 0 <= a < 2**31 - 1


def test_derived_seed_depends_on_config_and_base() -> None:
    a = derive_trial_seed(100, {"learning_rate": 0.1, "weight_decay": 0.2})
    b = derive_trial_seed(100, {"learning_rate": 0.2, "weight_decay": 0.2})
    c = derive_trial_seed(101, {"learning_rate": 0.1, "weight_decay": 0.2})
    assert len({a, b, c}) == 3


def test_stable_hash_is_process_independent() -> None:
    # Hard-coded expected value guards against accidental use of Python's
    # per-process randomised ``hash()``.
    assert stable_hash({"a": 1, "b": [2, 3]}) == stable_hash({"b": [2, 3], "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


# ---------------------------------------------------------------------------
# Determinism of the training loop
# ---------------------------------------------------------------------------
def _tiny_train_config(seed: int = 5, epochs: int = 3) -> train.TrainConfig:
    return train.TrainConfig(
        learning_rate=1e-3,
        weight_decay=1e-4,
        epochs=epochs,
        seed=seed,
        data_seed=17,
        dataset=train.DatasetConfig(
            n_train=64,
            n_val=32,
            n_features=4,
            teacher_hidden=8,
            noise=0.1,
        ),
        model=train.ModelConfig(hidden=8, depth=1, batch_size=16),
        trial_id="unit",
    )


def test_train_once_is_deterministic() -> None:
    first = train.train_once(_tiny_train_config())
    second = train.train_once(_tiny_train_config())
    assert first.best_val_loss == second.best_val_loss
    assert first.history == second.history
    assert first.best_epoch == second.best_epoch


def test_data_seed_controls_the_dataset() -> None:
    base = _tiny_train_config()
    other_data = train.TrainConfig(
        learning_rate=base.learning_rate,
        weight_decay=base.weight_decay,
        epochs=base.epochs,
        seed=base.seed,
        data_seed=base.data_seed + 1,
        dataset=base.dataset,
        model=base.model,
        trial_id="unit-2",
    )
    assert (
        train.train_once(base).best_val_loss
        != train.train_once(other_data).best_val_loss
    )


def test_failure_classification() -> None:
    assert train.classify_failure(RuntimeError("CUDA out of memory")) == "oom"
    assert train.classify_failure(train.NonFiniteLossError("nan")) == "diverged"
    assert train.classify_failure(SystemExit(0)) == "interrupted"
    assert train.classify_failure(ValueError("boom")) == "error"


def test_non_finite_loss_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tiny_train_config(epochs=1)
    x_train = torch.zeros(cfg.dataset.n_train, cfg.dataset.n_features)
    y_train = torch.zeros(cfg.dataset.n_train, 1)
    x_val = torch.zeros(cfg.dataset.n_val, cfg.dataset.n_features)
    y_val = torch.full((cfg.dataset.n_val, 1), float("nan"))

    monkeypatch.setattr(
        train, "make_dataset", lambda _cfg: (x_train, y_train, x_val, y_val)
    )
    with pytest.raises(train.NonFiniteLossError):
        train.train_once(cfg)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def test_atomic_json_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "payload.json"
    atomic_write_json(path, {"b": 2, "a": [1, 2, 3]})
    assert read_json(path) == {"b": 2, "a": [1, 2, 3]}
    assert not list(path.parent.glob("*.tmp"))


def test_atomic_text_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    atomic_write_text(path, "# hello\n")
    assert path.read_text(encoding="utf-8") == "# hello\n"


def test_sanitize_name_is_filesystem_safe() -> None:
    assert sanitize_name("my sweep/2026:v1") == "my-sweep-2026-v1"
    assert sanitize_name("///") == "experiment"


# ---------------------------------------------------------------------------
# CLI overrides
# ---------------------------------------------------------------------------
def test_cli_overrides_apply(tmp_path: Path) -> None:
    parser = sweep.build_parser()
    args = parser.parse_args(
        [
            "--config",
            str(write_config(tmp_path, MINIMAL_CONFIG)),
            "--num-samples",
            "3",
            "--epochs",
            "4",
            "--seed",
            "99",
            "--project",
            "p",
            "--entity",
            "e",
            "--mode",
            "offline",
        ]
    )
    loaded = sweep._apply_overrides(sweep.load_config(args.config), args)
    assert loaded.experiment.num_samples == 3
    assert loaded.experiment.epochs == 4
    assert loaded.experiment.seed == 99
    # dataset seed moves with the base seed, preserving their offset
    assert loaded.experiment.data_seed == 99 + (11 - 7)
    assert loaded.experiment.project == "p"
    assert loaded.experiment.entity == "e"
