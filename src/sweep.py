"""Ray Tune + Optuna(TPE) + ASHA sweep driver.

W&B integration path (deliberate, documented in README):

    Ray Tune executes trials and emits every epoch to the *driver* through
    ``LoggerCallback`` events.  ``WandbRunLogger`` (below) turns those events
    into real W&B runs in the driver process.

We do **not** use Ray's built-in ``WandbLoggerCallback``: it forwards results to
a fire-and-forget actor, ignores failure/exit state, and finishes failed runs as
successful.  A driver-side callback is synchronous, can mark failed runs with
``exit_code=1``, can log ASHA stop events, and flushes reliably (including on
Windows, where Ray kills trial actors immediately after they return).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:  # imported as ``src.sweep``
    from . import train as train_module
    from .utils import (
        DEFAULT_CONFIG_PATH,
        DEFAULT_RESULTS_DIR,
        LOGGER,
        PROJECT_ROOT,
        atomic_write_json,
        configure_logging,
        configure_wandb_env,
        derive_trial_seed,
        dump_yaml,
        ensure_dir,
        env_info,
        git_provenance,
        load_yaml,
        new_experiment_id,
        read_json,
        read_json_if_exists,
        resolve_wandb_mode,
        thread_env_vars,
        utc_now,
    )
except ImportError:  # imported as ``sweep`` (``python src/sweep.py``)
    import train as train_module  # type: ignore[no-redef]
    from utils import (  # type: ignore[no-redef]
        DEFAULT_CONFIG_PATH,
        DEFAULT_RESULTS_DIR,
        LOGGER,
        PROJECT_ROOT,
        atomic_write_json,
        configure_logging,
        configure_wandb_env,
        derive_trial_seed,
        dump_yaml,
        ensure_dir,
        env_info,
        git_provenance,
        load_yaml,
        new_experiment_id,
        read_json,
        read_json_if_exists,
        resolve_wandb_mode,
        thread_env_vars,
        utc_now,
    )

import wandb
from ray import tune
from ray.tune.logger import LoggerCallback
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch


# ---------------------------------------------------------------------------
# Configuration model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SweepSpec:
    method: str
    metric_name: str
    goal: str
    parameters: dict[str, dict[str, Any]]
    early_terminate: dict[str, Any] = field(default_factory=dict)

    @property
    def mode(self) -> str:
        return "min" if self.goal == "minimize" else "max"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    num_samples: int
    epochs: int
    seed: int
    data_seed: int
    project: str
    entity: str | None
    dataset: dict[str, Any]
    model: dict[str, Any]
    optimizer: str
    resources_per_trial: dict[str, float]
    max_concurrent_trials: int
    asha: dict[str, Any]
    save_checkpoints: str


@dataclass(frozen=True)
class LoadedConfig:
    sweep: SweepSpec
    experiment: ExperimentSpec
    raw: dict[str, Any]


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"config: {name!r} must be a mapping")
    return dict(value)


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> LoadedConfig:
    """Load and validate ``config/sweep.yaml`` without third-party schema deps."""
    raw = load_yaml(path)
    sweep_raw = _require_mapping(raw.get("sweep"), "sweep")
    exp_raw = _require_mapping(raw.get("experiment"), "experiment")

    method = str(sweep_raw.get("method", "bayes")).lower()
    if method not in {"bayes", "random"}:
        raise ValueError(
            "sweep.method must be 'bayes' (Optuna TPE) or 'random'; " f"got {method!r}"
        )
    metric_raw = _require_mapping(sweep_raw.get("metric"), "sweep.metric")
    metric_name = str(metric_raw.get("name", "val_loss"))
    goal = str(metric_raw.get("goal", "minimize")).lower()
    if goal not in {"minimize", "maximize"}:
        raise ValueError("sweep.metric.goal must be 'minimize' or 'maximize'")
    parameters = _require_mapping(sweep_raw.get("parameters"), "sweep.parameters")
    if not parameters:
        raise ValueError("sweep.parameters must contain at least one parameter")
    for name, spec in parameters.items():
        spec = _require_mapping(spec, f"sweep.parameters.{name}")
        dist = str(spec.get("distribution", "")).lower()
        if dist not in {
            "log_uniform_values",
            "loguniform",
            "uniform",
            "linear",
            "choice",
            "categorical",
        }:
            raise ValueError(
                f"sweep.parameters.{name}.distribution {dist!r} is not supported"
            )
        if dist in {"choice", "categorical"}:
            if not spec.get("values"):
                raise ValueError(f"sweep.parameters.{name}.values must be non-empty")
        else:
            low = float(spec.get("min", math.nan))
            high = float(spec.get("max", math.nan))
            if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
                raise ValueError(
                    f"sweep.parameters.{name} needs finite min < max, got {low}..{high}"
                )

    dataset = _require_mapping(exp_raw.get("dataset", {}), "experiment.dataset")
    model = _require_mapping(exp_raw.get("model", {}), "experiment.model")
    optimizer = str(
        _require_mapping(exp_raw.get("optimizer", {}), "experiment.optimizer").get(
            "name", "adamw"
        )
    )
    if optimizer.lower() != "adamw":
        raise ValueError(
            "this repo implements AdamW only; set experiment.optimizer.name: adamw"
        )

    # Validate trainable-facing dataclasses early (fail fast before Ray starts).
    train_module.DatasetConfig(**dataset)
    train_module.ModelConfig(**model)

    seed = int(exp_raw.get("seed", 1234))
    data_seed = int(exp_raw.get("data_seed", seed + 1))
    asha = _require_mapping(exp_raw.get("asha", {}), "experiment.asha")
    resources = _require_mapping(
        exp_raw.get("resources_per_trial", {"cpu": 1.0, "gpu": 0.0}),
        "experiment.resources_per_trial",
    )
    save_checkpoints = str(exp_raw.get("save_checkpoints", "best")).lower()
    if save_checkpoints not in {"best", "none"}:
        raise ValueError("experiment.save_checkpoints must be 'best' or 'none'")

    experiment = ExperimentSpec(
        name=str(exp_raw.get("name", "sweep")),
        num_samples=int(exp_raw.get("num_samples", 20)),
        epochs=int(exp_raw.get("epochs", 10)),
        seed=seed,
        data_seed=data_seed,
        project=str(exp_raw.get("project", "wandb-ray-sweep")),
        entity=(str(exp_raw["entity"]) if exp_raw.get("entity") else None),
        dataset=dataset,
        model=model,
        optimizer=optimizer,
        resources_per_trial={k: float(v) for k, v in resources.items()},
        max_concurrent_trials=int(exp_raw.get("max_concurrent_trials", 1)),
        asha=asha,
        save_checkpoints=save_checkpoints,
    )
    _validate_experiment(experiment)

    sweep = SweepSpec(
        method=method,
        metric_name=metric_name,
        goal=goal,
        parameters={
            name: _require_mapping(spec, f"sweep.parameters.{name}")
            for name, spec in parameters.items()
        },
        early_terminate=_require_mapping(
            sweep_raw.get("early_terminate", {}), "sweep.early_terminate"
        ),
    )
    return LoadedConfig(sweep=sweep, experiment=experiment, raw=dict(raw))


def _validate_experiment(exp: ExperimentSpec) -> None:
    if exp.num_samples < 1:
        raise ValueError("experiment.num_samples must be >= 1")
    if exp.epochs < 1:
        raise ValueError("experiment.epochs must be >= 1")
    if exp.max_concurrent_trials < 1:
        raise ValueError("experiment.max_concurrent_trials must be >= 1")
    grace = int(exp.asha.get("grace_period", 1))
    reduction = float(exp.asha.get("reduction_factor", 4))
    if grace < 1:
        raise ValueError("experiment.asha.grace_period must be >= 1")
    if grace > exp.epochs:
        raise ValueError("experiment.asha.grace_period cannot exceed experiment.epochs")
    if reduction < 2:
        raise ValueError("experiment.asha.reduction_factor must be >= 2")
    if float(exp.resources_per_trial.get("cpu", 0)) <= 0:
        raise ValueError("experiment.resources_per_trial.cpu must be > 0")


# ---------------------------------------------------------------------------
# Search space / scheduler
# ---------------------------------------------------------------------------
def build_search_space(parameters: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Translate the W&B-style sweep block into Ray Tune distributions."""
    space: dict[str, Any] = {}
    for name, spec in parameters.items():
        dist = str(spec.get("distribution", "")).lower()
        if dist in {"log_uniform_values", "loguniform"}:
            space[name] = tune.loguniform(float(spec["min"]), float(spec["max"]))
        elif dist in {"uniform", "linear"}:
            space[name] = tune.uniform(float(spec["min"]), float(spec["max"]))
        elif dist in {"choice", "categorical"}:
            space[name] = tune.choice(list(spec["values"]))
        else:  # pragma: no cover - validated earlier
            raise ValueError(f"unsupported distribution {dist!r}")
    return space


def build_searcher(spec: SweepSpec, seed: int) -> OptunaSearch:
    """Optuna TPE (``method: bayes``) or seeded random search.

    The Ray distributions are converted with ``OptunaSearch.convert_search_space``
    so Optuna receives fully resolved distribution objects (no conversion
    warning at the first trial).  Seeding happens on the sampler only: passing
    ``seed`` as well is ignored by Ray and would be misleading.
    """
    import optuna
    from optuna.distributions import (
        CategoricalDistribution,
        FloatDistribution,
        IntDistribution,
    )

    converted = OptunaSearch.convert_search_space(build_search_space(spec.parameters))
    space: dict[str, Any] = {}
    for name, value in converted.items():
        if not isinstance(
            value, FloatDistribution | IntDistribution | CategoricalDistribution
        ):  # pragma: no cover - defensive: pinned Ray returns Optuna objects
            raise TypeError(
                f"converted search-space entry {name!r} is not an Optuna "
                f"distribution: {type(value).__name__}"
            )
        space[name] = value

    if spec.method == "bayes":
        sampler: optuna.samplers.BaseSampler = optuna.samplers.TPESampler(seed=seed)
    else:
        sampler = optuna.samplers.RandomSampler(seed=seed)
    return OptunaSearch(
        space=space,
        metric=spec.metric_name,
        mode=spec.mode,
        sampler=sampler,
    )


def build_scheduler(experiment: ExperimentSpec, spec: SweepSpec) -> ASHAScheduler:
    """ASHA uses ``experiment.asha``; ``sweep.early_terminate`` is the W&B spec.

    The two are kept separate on purpose: the Ray scheduler is the enforcer of
    early stopping, while the W&B sweep block documents the intended policy to
    W&B (and is used when registering the post-hoc Sweep entity online).
    """
    asha = experiment.asha
    return ASHAScheduler(
        metric=spec.metric_name,
        mode=spec.mode,
        max_t=experiment.epochs,
        grace_period=int(asha.get("grace_period", 1)),
        reduction_factor=float(asha.get("reduction_factor", 2)),
        brackets=int(asha.get("brackets", 1)),
        stop_last_trials=True,
    )


# ---------------------------------------------------------------------------
# Driver-side W&B callback
# ---------------------------------------------------------------------------
class WandbRunLogger(LoggerCallback):
    """Log every Ray Tune trial/epoch to a real W&B run.

    One W&B run per trial.  Runs are kept open until :meth:`finalize` so the
    driver can mark the winner and attach the best checkpoint artifact.
    """

    def __init__(
        self,
        *,
        experiment: ExperimentSpec,
        experiment_id: str,
        experiment_dir: Path,
        mode: str,
        search_method: str,
        provenance: Mapping[str, Any],
        environment: Mapping[str, Any],
    ) -> None:
        self.experiment = experiment
        self.experiment_id = experiment_id
        self.experiment_dir = Path(experiment_dir)
        self.mode = mode
        self.search_method = search_method
        self.provenance = dict(provenance)
        self.environment = dict(environment)

        self.run_root = ensure_dir(self.experiment_dir / "wandb")
        self.failure_dir = ensure_dir(self.experiment_dir / "failures")
        self.ledger_path = self.experiment_dir / "trials.json"

        self._runs: dict[str, Any] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._finished: set[str] = set()
        self._best_trial_id: str | None = None

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _search_params(config: Mapping[str, Any]) -> dict[str, float]:
        return {
            "learning_rate": float(config["learning_rate"]),
            "weight_decay": float(config["weight_decay"]),
        }

    def _init_run(self, trial: Any, trials: Iterable[Any] = ()) -> dict[str, Any]:
        trial_id = str(trial.trial_id)
        if trial_id in self._records:
            return self._records[trial_id]

        params = self._search_params(trial.config)
        experiment_cfg = trial.config.get("_experiment", {})
        base_seed = int(experiment_cfg.get("seed", self.experiment.seed))
        data_seed = int(experiment_cfg.get("data_seed", self.experiment.data_seed))
        seed = derive_trial_seed(base_seed, params)
        run_dir = ensure_dir(self.run_root / trial_id)

        run = wandb.init(
            project=self.experiment.project,
            entity=self.experiment.entity,
            mode=self.mode,
            name=f"{self.experiment_id}-{trial_id}",
            group=self.experiment_id,
            job_type="trial",
            tags=["ray-tune", f"search:{self.search_method}", "sweep"],
            config={
                **params,
                "trial_id": trial_id,
                "experiment_id": self.experiment_id,
                "seed": seed,
                "data_seed": data_seed,
                "epochs": self.experiment.epochs,
                "git_sha": self.provenance.get("git_sha"),
                "git_branch": self.provenance.get("git_branch"),
                "git_dirty": self.provenance.get("git_dirty"),
            },
            dir=str(run_dir),
            reinit=True,
        )
        record: dict[str, Any] = {
            "trial_id": trial_id,
            "learning_rate": params["learning_rate"],
            "weight_decay": params["weight_decay"],
            "seed": seed,
            "status": "running",
            "started_at": utc_now(),
            "started_monotonic": time.time(),
            "history": [],
            "best_val_loss": None,
            "best_epoch": None,
            "final_val_loss": None,
            "epochs_run": 0,
            "failure_reason": None,
            "error": None,
            "wandb_run_id": run.id,
            "wandb_run_url": getattr(run, "url", None),
            "wandb_run_dir": str(run_dir),
        }
        self._runs[trial_id] = run
        self._records[trial_id] = record
        self._order.append(trial_id)
        self._persist()
        return record

    def _persist(self) -> None:
        atomic_write_json(
            self.ledger_path,
            {"experiment_id": self.experiment_id, "trials": self.records()},
        )

    def _read_failure(self, trial: Any) -> dict[str, Any]:
        trial_id = str(trial.trial_id)
        marker = self.failure_dir / f"{trial_id}.json"
        payload = read_json_if_exists(marker)
        if isinstance(payload, Mapping):
            return dict(payload)
        error_file = getattr(trial, "error_file", None)
        if error_file and Path(error_file).exists():
            text = Path(error_file).read_text(encoding="utf-8", errors="ignore")
            return {"reason": "error", "error": text[-4000:]}
        return {"reason": "error", "error": "unknown trial failure"}

    def records(self) -> list[dict[str, Any]]:
        return [self._records[tid] for tid in self._order]

    # -- Ray callbacks ----------------------------------------------------
    def on_trial_start(
        self,
        iteration: int,
        trials: list[Any],
        trial: Any,
        **info: Any,
    ) -> None:
        self._init_run(trial, trials)

    def on_trial_result(
        self,
        iteration: int,
        trials: list[Any],
        trial: Any,
        result: dict[str, Any],
        **info: Any,
    ) -> None:
        record = self._init_run(trial, trials)
        run = self._runs[str(trial.trial_id)]
        epoch = int(
            result.get(
                "epoch", result.get("training_iteration", len(record["history"]) + 1)
            )
        )
        payload = {
            "epoch": epoch,
            "train_loss": float(result.get("train_loss", float("nan"))),
            "val_loss": float(result.get("val_loss", float("nan"))),
            "lr": float(result.get("lr", record["learning_rate"])),
            "weight_decay": float(result.get("weight_decay", record["weight_decay"])),
        }
        run.log(payload, step=epoch)
        record["history"].append(payload)
        record["epochs_run"] = epoch
        record["final_val_loss"] = payload["val_loss"]
        best = min(
            (
                row["val_loss"]
                for row in record["history"]
                if math.isfinite(row["val_loss"])
            ),
            default=None,
        )
        if best is not None:
            record["best_val_loss"] = best
            record["best_epoch"] = min(
                (
                    row["epoch"]
                    for row in record["history"]
                    if math.isfinite(row["val_loss"]) and row["val_loss"] == best
                ),
                default=epoch,
            )
        self._persist()

    def on_trial_complete(
        self,
        iteration: int,
        trials: list[Any],
        trial: Any,
        **info: Any,
    ) -> None:
        record = self._init_run(trial, trials)
        run = self._runs[str(trial.trial_id)]
        last = dict(getattr(trial, "last_result", {}) or {})
        epochs_run = int(last.get("training_iteration", record["epochs_run"]))
        if epochs_run:
            record["epochs_run"] = epochs_run
        if last.get("best_val_loss") is not None:
            record["best_val_loss"] = float(last["best_val_loss"])
        if last.get("best_epoch") is not None:
            record["best_epoch"] = int(last["best_epoch"])
        if record["best_val_loss"] is None and record["final_val_loss"] is not None:
            finite = [
                row["val_loss"]
                for row in record["history"]
                if math.isfinite(row["val_loss"])
            ]
            if finite:
                record["best_val_loss"] = min(finite)
        stopped = epochs_run < self.experiment.epochs
        record["status"] = "early_stopped" if stopped else "completed"
        record["duration_s"] = round(
            time.time() - float(record["started_monotonic"]), 3
        )

        summary: dict[str, Any] = {
            "status": record["status"],
            "best_val_loss": record["best_val_loss"],
            "best_epoch": record["best_epoch"],
            "epochs_run": epochs_run,
        }
        if stopped:
            # ASHA's stop decision is a first-class W&B event, not just an
            # implicit shorter history.
            run.log(
                {
                    "asha_stop": 1,
                    "stopped_at_epoch": epochs_run,
                    "best_val_loss": record["best_val_loss"],
                },
                step=epochs_run + 1,
            )
            summary.update(
                {
                    "asha_stopped": True,
                    "asha_stopped_at_epoch": epochs_run,
                    "asha_metric": self.experiment.asha,
                }
            )
        else:
            summary["asha_stopped"] = False
        run.summary.update(summary)
        try:
            # Close each run as soon as its trial is terminal.  W&B only keeps
            # one active run per process, so leaving it open would make the
            # next trial's wandb.init() finish it implicitly.
            run.finish(exit_code=0)
        finally:
            self._finished.add(str(trial.trial_id))
        self._persist()

    def on_trial_error(
        self,
        iteration: int,
        trials: list[Any],
        trial: Any,
        **info: Any,
    ) -> None:
        record = self._init_run(trial, trials)
        run = self._runs[str(trial.trial_id)]
        failure = self._read_failure(trial)
        record["status"] = "failed"
        record["failure_reason"] = failure.get("reason", "error")
        record["error"] = failure.get("error", "")
        record["duration_s"] = round(
            time.time() - float(record["started_monotonic"]), 3
        )
        try:
            run.log(
                {"trial_failed": 1, "failure_reason": str(record["failure_reason"])}
            )
            run.summary.update(
                {
                    "status": "failed",
                    "failure_reason": record["failure_reason"],
                    "error": str(record["error"])[:4000],
                }
            )
            run.finish(exit_code=1)
        finally:
            self._finished.add(str(trial.trial_id))
        self._persist()

    # -- driver-side finalization ----------------------------------------
    def _tag_best_run_online(self, record: Mapping[str, Any]) -> None:
        """Tag the winner in the W&B UI. Offline runs cannot be mutated."""
        run_id = record.get("wandb_run_id")
        project = self.experiment.project
        if not run_id or not project:
            return
        entity = self.experiment.entity
        path = f"{entity}/{project}/{run_id}" if entity else f"{project}/{run_id}"
        try:
            api_run = wandb.Api().run(path)
            tags = list(getattr(api_run, "tags", []) or [])
            if "best-trial" not in tags:
                tags.append("best-trial")
            api_run.tags = tags
            api_run.update()
            LOGGER.info("tagged best run %s as best-trial", path)
        except Exception as exc:  # pragma: no cover - requires online W&B
            LOGGER.warning("could not tag best run %s: %s", path, exc)

    def mark_best(
        self,
        trial_id: str,
        *,
        checkpoint_path: Path | None,
        artifact_name: str | None,
    ) -> None:
        """Mark the winner in the ledger and online; record its artifact.

        The artifact itself is logged by the sweep-summary run
        (:func:`_log_summary_run`), because every trial run is finished as soon
        as its trial completes.  Offline W&B runs are immutable, so the winner
        is recorded in ``trials.json`` and in the summary run; online it is
        also tagged in the W&B UI.
        """
        record = self._records.get(trial_id)
        if record is None:
            return
        self._best_trial_id = trial_id
        record["best_trial"] = True
        if (
            checkpoint_path is not None
            and Path(checkpoint_path).exists()
            and artifact_name
        ):
            record["checkpoint_path"] = str(checkpoint_path)
            record["artifact_name"] = artifact_name
        if self.mode == "online":
            self._tag_best_run_online(record)
        self._persist()

    def finalize(self) -> list[dict[str, Any]]:
        """Finish every still-open run and return the ledger."""
        for trial_id, run in self._runs.items():
            if trial_id in self._finished:
                continue
            try:
                run.finish(exit_code=0)
            except Exception:  # pragma: no cover - defensive
                LOGGER.exception("failed to finish W&B run for trial %s", trial_id)
            self._finished.add(trial_id)
        self._persist()
        return self.records()


# ---------------------------------------------------------------------------
# Finalizer / summary W&B run
# ---------------------------------------------------------------------------
def _log_summary_run(
    *,
    experiment: ExperimentSpec,
    experiment_id: str,
    experiment_dir: Path,
    mode: str,
    provenance: Mapping[str, Any],
    environment: Mapping[str, Any],
    summary: dict[str, Any],
    records: Sequence[dict[str, Any]],
    winner: Mapping[str, Any],
    checkpoint_path: Path | None,
    artifact_name: str | None,
) -> None:
    run_dir = ensure_dir(experiment_dir / "wandb" / "summary")
    run = wandb.init(
        project=experiment.project,
        entity=experiment.entity,
        mode=mode,
        name=f"{experiment_id}-summary",
        group=experiment_id,
        job_type="sweep",
        tags=["ray-tune", "sweep-summary"],
        config={
            "experiment_id": experiment_id,
            "num_samples": experiment.num_samples,
            "epochs": experiment.epochs,
            "seed": experiment.seed,
            "data_seed": experiment.data_seed,
            "method": summary.get("method"),
            "git_sha": provenance.get("git_sha"),
            "git_branch": provenance.get("git_branch"),
            "git_dirty": provenance.get("git_dirty"),
            "environment": dict(environment),
        },
        dir=str(run_dir),
        reinit=True,
    )
    try:
        run.summary.update(
            {
                "num_trials": summary["num_trials"],
                "num_completed": summary["num_completed"],
                "num_early_stopped": summary["num_early_stopped"],
                "num_failed": summary["num_failed"],
                "best_trial_id": summary["best_trial_id"],
                "best_learning_rate": summary["best_learning_rate"],
                "best_weight_decay": summary["best_weight_decay"],
                "best_val_loss": summary["best_val_loss"],
                "best_epoch": summary["best_epoch"],
                "best_run_id": summary.get("best_wandb_run_id"),
                "best_run_url": summary.get("best_wandb_run_url"),
                "repro_passed": summary["repro"]["passed"],
                "repro_delta": summary["repro"]["delta"],
            }
        )
        columns = [
            "trial_id",
            "learning_rate",
            "weight_decay",
            "best_val_loss",
            "best_epoch",
            "epochs_run",
            "status",
            "failure_reason",
        ]
        table = wandb.Table(columns=columns)
        for record in records:
            table.add_data(
                record.get("trial_id"),
                record.get("learning_rate"),
                record.get("weight_decay"),
                record.get("best_val_loss"),
                record.get("best_epoch"),
                record.get("epochs_run"),
                record.get("status"),
                record.get("failure_reason"),
            )
        run.log({"trials": table})
        ledger = experiment_dir / "trials.json"
        trace = experiment_dir / "search_trace.json"
        artifact = wandb.Artifact(
            name=f"sweep-ledger-{experiment_id}",
            type="dataset",
            description=f"Trial ledger for {experiment_id}",
        )
        if ledger.exists():
            artifact.add_file(str(ledger), name="trials.json")
        if trace.exists():
            artifact.add_file(str(trace), name="search_trace.json")
        run.log_artifact(artifact)

        if (
            checkpoint_path is not None
            and Path(checkpoint_path).exists()
            and artifact_name
        ):
            model_artifact = wandb.Artifact(
                name=artifact_name,
                type="model",
                description=(
                    f"Best model from Ray Tune sweep {experiment_id} "
                    f"(trial {winner.get('trial_id')})"
                ),
                metadata={
                    "experiment_id": experiment_id,
                    "trial_id": winner.get("trial_id"),
                    "learning_rate": winner.get("learning_rate"),
                    "weight_decay": winner.get("weight_decay"),
                    "best_val_loss": winner.get("best_val_loss"),
                    "best_epoch": winner.get("best_epoch"),
                    "seed": winner.get("seed"),
                    "git_sha": provenance.get("git_sha"),
                },
            )
            model_artifact.add_file(str(checkpoint_path), name="checkpoint.pt")
            run.log_artifact(model_artifact)
            LOGGER.info(
                "logged W&B artifact %s from %s", artifact_name, checkpoint_path
            )
    finally:
        run.finish(exit_code=0)


# ---------------------------------------------------------------------------
# Sweep execution
# ---------------------------------------------------------------------------
def _apply_overrides(loaded: LoadedConfig, args: argparse.Namespace) -> LoadedConfig:
    exp = loaded.experiment
    sweep = loaded.sweep
    seed = int(args.seed) if args.seed is not None else exp.seed
    data_seed = (
        int(args.data_seed)
        if args.data_seed is not None
        else (seed + (exp.data_seed - exp.seed))
    )
    epochs = int(args.epochs) if args.epochs is not None else exp.epochs
    num_samples = (
        int(args.num_samples) if args.num_samples is not None else exp.num_samples
    )
    max_concurrent = (
        int(args.max_concurrent)
        if args.max_concurrent is not None
        else exp.max_concurrent_trials
    )
    project = args.project or exp.project
    entity = args.entity if args.entity is not None else exp.entity
    entity = entity or None
    new_exp = ExperimentSpec(
        name=exp.name,
        num_samples=num_samples,
        epochs=epochs,
        seed=seed,
        data_seed=data_seed,
        project=project,
        entity=entity,
        dataset=exp.dataset,
        model=exp.model,
        optimizer=exp.optimizer,
        resources_per_trial=exp.resources_per_trial,
        max_concurrent_trials=max_concurrent,
        asha=exp.asha,
        save_checkpoints=exp.save_checkpoints,
    )
    _validate_experiment(new_exp)
    return LoadedConfig(sweep=sweep, experiment=new_exp, raw=loaded.raw)


def _select_winner(records: Sequence[dict[str, Any]], goal: str) -> dict[str, Any]:
    candidates = [
        r
        for r in records
        if r.get("status") in {"completed", "early_stopped"}
        and r.get("best_val_loss") is not None
        and math.isfinite(float(r["best_val_loss"]))
    ]
    if not candidates:
        raise RuntimeError("no successful trials; cannot select a winner")
    reverse = goal == "maximize"
    return sorted(candidates, key=lambda r: float(r["best_val_loss"]), reverse=reverse)[
        0
    ]


def _write_trace(
    path: Path,
    *,
    experiment: ExperimentSpec,
    sweep: SweepSpec,
    records: Sequence[dict[str, Any]],
    experiment_id: str,
) -> None:
    payload = {
        "experiment_id": experiment_id,
        "method": sweep.method,
        "metric": sweep.metric_name,
        "goal": sweep.goal,
        "base_seed": experiment.seed,
        "data_seed": experiment.data_seed,
        "epochs": experiment.epochs,
        "dataset": experiment.dataset,
        "model": experiment.model,
        "resources_per_trial": experiment.resources_per_trial,
        "trials": [
            {
                "trial_id": r.get("trial_id"),
                "learning_rate": r.get("learning_rate"),
                "weight_decay": r.get("weight_decay"),
                "seed": r.get("seed"),
                "epochs_run": r.get("epochs_run"),
                "best_val_loss": r.get("best_val_loss"),
                "best_epoch": r.get("best_epoch"),
                "status": r.get("status"),
            }
            for r in records
            if r.get("status") in {"completed", "early_stopped"}
        ],
    }
    atomic_write_json(path, payload)


def _register_online_sweep(
    loaded: LoadedConfig,
    summary: dict[str, Any],
    records: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[str | None, str | None]:
    if summary["mode"] != "online" or args.no_register_sweep:
        return None, None
    run_ids = [str(r["wandb_run_id"]) for r in records if r.get("wandb_run_id")]
    try:
        sweep_cfg = dict(loaded.raw["sweep"])
        # W&B needs a program for agents; this sweep is driven by Ray, so we
        # only attach the completed runs to a real Sweep entity.
        sweep_cfg.setdefault("program", "src/sweep.py")
        sweep_id = wandb.sweep(
            sweep_cfg,
            entity=loaded.experiment.entity,
            project=loaded.experiment.project,
            prior_runs=run_ids,
        )
        api = wandb.Api()
        path = (
            f"{loaded.experiment.entity}/{loaded.experiment.project}/{sweep_id}"
            if loaded.experiment.entity
            else f"{loaded.experiment.project}/{sweep_id}"
        )
        sweep = api.sweep(path)
        LOGGER.info("registered W&B sweep %s (%s)", sweep_id, sweep.url)
        return sweep_id, sweep.url
    except Exception as exc:  # pragma: no cover - requires online W&B
        LOGGER.warning("could not register a W&B sweep entity: %s", exc)
        return None, None


def _run_train_once(
    cfg: train_module.TrainConfig,
    *,
    num_cpus: float | None,
) -> train_module.TrainResult:
    """Run :func:`train_once` in a Ray worker, matching the trial environment.

    Bit-for-bit replay needs the same BLAS/OpenMP thread count as the original
    trial.  Ray derives that count from the trial's CPU reservation, so the
    faithful way to replay is to ask Ray for the same reservation instead of
    running in the driver (whose thread count differs).  ``num_cpus=None`` runs
    locally and is only used when Ray is not part of the picture.
    """
    if num_cpus is None:
        return train_module.train_once(cfg)
    import ray

    if not ray.is_initialized():  # pragma: no cover - replay CLI
        ray.init(
            include_dashboard=False,
            logging_level="ERROR",
            runtime_env={"env_vars": thread_env_vars()},
        )
    remote = ray.remote(num_cpus=max(float(num_cpus), 0.001))(train_module.train_once)
    return ray.get(remote.remote(cfg))


def _reproduce_best(
    *,
    winner: Mapping[str, Any],
    experiment: ExperimentSpec,
    tolerance: float,
) -> dict[str, Any]:
    """Rerun the winner with its exact seed and epoch budget."""
    epochs = int(winner.get("epochs_run") or experiment.epochs)
    cfg = train_module.TrainConfig(
        learning_rate=float(winner["learning_rate"]),
        weight_decay=float(winner["weight_decay"]),
        epochs=epochs,
        seed=int(winner["seed"]),
        data_seed=experiment.data_seed,
        dataset=train_module.DatasetConfig(**experiment.dataset),
        model=train_module.ModelConfig(**experiment.model),
        trial_id="repro",
    )
    result = _run_train_once(cfg, num_cpus=experiment.resources_per_trial.get("cpu", 1))
    expected = float(winner["best_val_loss"])
    actual = float(result.best_val_loss)
    delta = abs(expected - actual)
    passed = delta <= tolerance
    return {
        "expected": expected,
        "actual": actual,
        "delta": delta,
        "tolerance": tolerance,
        "passed": passed,
        "epochs": epochs,
        "seed": int(winner["seed"]),
        "data_seed": experiment.data_seed,
        "executor": "ray-worker",
    }


def run_sweep(args: argparse.Namespace) -> int:
    configure_logging(args.log_level)
    loaded = _apply_overrides(load_config(args.config), args)
    experiment = loaded.experiment
    sweep = loaded.sweep
    mode = resolve_wandb_mode(None if args.mode == "auto" else args.mode)

    experiment_id = new_experiment_id(experiment.name)
    results_root = Path(args.results_dir).resolve()
    experiment_dir = ensure_dir(results_root / experiment_id)
    wandb_root = ensure_dir(experiment_dir / "wandb")
    configure_wandb_env(mode, wandb_root)

    checkpoint_dir = ensure_dir(experiment_dir / "checkpoints")
    progress_dir = ensure_dir(experiment_dir / "progress")
    failure_dir = ensure_dir(experiment_dir / "failures")
    trace_path = experiment_dir / "search_trace.json"
    summary_path = experiment_dir / "summary.json"

    provenance = git_provenance(PROJECT_ROOT)
    environment = env_info()
    started_at = utc_now()
    started_monotonic = time.time()
    command = " ".join([sys.executable, *sys.argv])

    LOGGER.info("experiment %s", experiment_id)
    LOGGER.info("results dir %s", experiment_dir)
    LOGGER.info(
        "W&B mode %s (project=%s entity=%s)",
        mode,
        experiment.project,
        experiment.entity,
    )

    # Persist the *effective* config (after CLI overrides) before anything can fail.
    dump_yaml(
        experiment_dir / "effective_config.yaml",
        {"sweep": asdict(sweep), "experiment": asdict(experiment)},
    )
    atomic_write_json(
        experiment_dir / "run.json",
        {
            "experiment_id": experiment_id,
            "command": command,
            "mode": mode,
            "started_at": started_at,
            "git": provenance,
            "env": environment,
            "sweep": asdict(sweep),
            "experiment": asdict(experiment),
        },
    )

    # Ray ------------------------------------------------------------------
    import ray

    ray_kwargs: dict[str, Any] = {
        "include_dashboard": False,
        "logging_level": "ERROR",
        # Pin BLAS/OpenMP threads in every worker *before* it imports torch.
        # Ray would otherwise set OMP_NUM_THREADS to the trial's CPU count,
        # which changes float32 reduction order and breaks replay equality.
        "runtime_env": {"env_vars": thread_env_vars()},
    }
    if args.num_cpus is not None:
        ray_kwargs["num_cpus"] = int(args.num_cpus)
    if not ray.is_initialized():
        if args.ray_address == "local":
            ray.init(**ray_kwargs)
        else:
            address = "auto" if args.ray_address == "auto" else args.ray_address
            ray.init(address=address, **ray_kwargs)

    # Search + scheduling --------------------------------------------------
    searcher = build_searcher(sweep, experiment.seed)
    scheduler = build_scheduler(experiment, sweep)
    callback = WandbRunLogger(
        experiment=experiment,
        experiment_id=experiment_id,
        experiment_dir=experiment_dir,
        mode=mode,
        search_method=sweep.method,
        provenance=provenance,
        environment=environment,
    )

    base_config: dict[str, Any] = {
        "_experiment": {
            "name": experiment.name,
            "seed": experiment.seed,
            "data_seed": experiment.data_seed,
            "epochs": experiment.epochs,
            "dataset": asdict(train_module.DatasetConfig(**experiment.dataset)),
            "model": asdict(train_module.ModelConfig(**experiment.model)),
            "checkpoint_dir": str(checkpoint_dir),
            "progress_dir": str(progress_dir),
            "failure_dir": str(failure_dir),
        },
    }

    LOGGER.info(
        "starting Ray Tune: method=%s metric=%s goal=%s trials=%d epochs=%d",
        sweep.method,
        sweep.metric_name,
        sweep.goal,
        experiment.num_samples,
        experiment.epochs,
    )
    analysis = tune.run(
        train_module.trainable,
        config=base_config,
        num_samples=experiment.num_samples,
        search_alg=searcher,
        scheduler=scheduler,
        callbacks=[callback],
        max_concurrent_trials=experiment.max_concurrent_trials,
        resources_per_trial=experiment.resources_per_trial,
        max_failures=0,
        raise_on_failed_trial=False,
        verbose=args.verbose,
        storage_path=str(experiment_dir / "ray"),
        name=experiment_id,
    )

    # Reconcile callback records with Ray's final trial states.
    records = callback.records()
    known = {str(r["trial_id"]) for r in records}
    for trial in analysis.trials:
        if str(trial.trial_id) not in known:
            record = callback._init_run(trial, analysis.trials)
            record["status"] = (
                "failed" if str(trial.status) == "ERROR" else str(trial.status).lower()
            )
    records = callback.records()

    try:
        winner = _select_winner(records, sweep.goal)
    except RuntimeError as exc:
        LOGGER.error("sweep failed: %s", exc)
        callback.finalize()
        atomic_write_json(
            summary_path,
            {
                "experiment_id": experiment_id,
                "mode": mode,
                "error": str(exc),
                "trials": records,
            },
        )
        return 1

    artifact_name = (
        f"best-model-{experiment_id}" if experiment.save_checkpoints == "best" else None
    )
    checkpoint_path = (
        checkpoint_dir / f"{winner['trial_id']}.pt"
        if experiment.save_checkpoints == "best"
        else None
    )
    callback.mark_best(
        str(winner["trial_id"]),
        checkpoint_path=checkpoint_path,
        artifact_name=artifact_name,
    )

    repro = _reproduce_best(
        winner=winner,
        experiment=experiment,
        tolerance=float(args.repro_tol),
    )
    if not repro["passed"]:
        LOGGER.error(
            "reproducibility assertion FAILED: expected %.12g got %.12g (delta %.3g > tol %.3g)",
            repro["expected"],
            repro["actual"],
            repro["delta"],
            repro["tolerance"],
        )
    else:
        LOGGER.info(
            "reproducibility assertion passed: expected=%.12g actual=%.12g delta=%.3g",
            repro["expected"],
            repro["actual"],
            repro["delta"],
        )

    records = callback.finalize()
    finished_at = utc_now()
    duration = round(time.time() - started_monotonic, 3)

    num_completed = sum(1 for r in records if r["status"] == "completed")
    num_early = sum(1 for r in records if r["status"] == "early_stopped")
    num_failed = sum(1 for r in records if r["status"] == "failed")

    _write_trace(
        trace_path,
        experiment=experiment,
        sweep=sweep,
        records=records,
        experiment_id=experiment_id,
    )

    summary: dict[str, Any] = {
        "experiment_id": experiment_id,
        "project": experiment.project,
        "entity": experiment.entity,
        "mode": mode,
        "command": command,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": duration,
        "git": provenance,
        "env": environment,
        "method": sweep.method,
        "metric": sweep.metric_name,
        "goal": sweep.goal,
        "num_trials": len(records),
        "num_completed": num_completed,
        "num_early_stopped": num_early,
        "num_failed": num_failed,
        "best_trial_id": winner["trial_id"],
        "best_learning_rate": winner["learning_rate"],
        "best_weight_decay": winner["weight_decay"],
        "best_val_loss": winner["best_val_loss"],
        "best_epoch": winner["best_epoch"],
        "best_epochs_run": winner["epochs_run"],
        "best_seed": winner["seed"],
        "best_wandb_run_id": winner.get("wandb_run_id"),
        "best_wandb_run_url": winner.get("wandb_run_url"),
        "best_wandb_run_dir": winner.get("wandb_run_dir"),
        "best_checkpoint_path": winner.get("checkpoint_path"),
        "artifact_name": winner.get("artifact_name"),
        "repro": repro,
        "sweep_id": None,
        "sweep_url": None,
        "failures": [r for r in records if r["status"] == "failed"],
        "early_stops": [r for r in records if r["status"] == "early_stopped"],
    }

    sweep_id, sweep_url = _register_online_sweep(loaded, summary, records, args)
    summary["sweep_id"] = sweep_id
    summary["sweep_url"] = sweep_url
    atomic_write_json(summary_path, summary)

    try:
        _log_summary_run(
            experiment=experiment,
            experiment_id=experiment_id,
            experiment_dir=experiment_dir,
            mode=mode,
            provenance=provenance,
            environment=environment,
            summary=summary,
            records=records,
            winner=winner,
            checkpoint_path=checkpoint_path,
            artifact_name=artifact_name,
        )
    except Exception:  # pragma: no cover - W&B online failure should be visible
        LOGGER.exception("failed to write the W&B summary run")

    if not args.no_report:
        try:
            from .report import generate_report
        except ImportError:
            from report import generate_report  # type: ignore[no-redef]
        generate_report(
            experiment_dir=experiment_dir,
            mode=mode,
            project=experiment.project,
            entity=experiment.entity,
            tolerance=float(args.repro_tol),
            log_artifact=not args.no_report_artifact,
        )

    LOGGER.info(
        "best trial %s: lr=%g wd=%g best_val_loss=%.6g",
        winner["trial_id"],
        winner["learning_rate"],
        winner["weight_decay"],
        winner["best_val_loss"],
    )
    LOGGER.info("artifacts: %s", experiment_dir)

    if not repro["passed"]:
        raise AssertionError(
            "reproducibility assertion failed: "
            f"expected={repro['expected']} actual={repro['actual']} "
            f"delta={repro['delta']} tolerance={repro['tolerance']}"
        )
    return 0


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------
def replay_trace(
    trace_path: Path | str,
    *,
    mode: str,
    project: str,
    entity: str | None,
    tolerance: float,
) -> int:
    """Replay every recorded config through the same pure training loop."""
    trace = read_json(trace_path)
    if not isinstance(trace, Mapping):
        raise ValueError(f"{trace_path}: expected a mapping")
    trials = trace.get("trials", [])
    if not isinstance(trials, list) or not trials:
        raise ValueError(f"{trace_path}: no trials to replay")
    dataset = train_module.DatasetConfig(**trace["dataset"])
    model = train_module.ModelConfig(**trace["model"])
    data_seed = int(trace["data_seed"])
    resources = trace.get("resources_per_trial") or {}
    replay_cpus = resources.get("cpu", 1) if isinstance(resources, Mapping) else 1
    configure_wandb_env(mode, Path(trace_path).resolve().parent / "wandb" / "replay")
    run = wandb.init(
        project=project,
        entity=entity,
        mode=mode,
        name=f"replay-{trace.get('experiment_id', 'trace')}",
        job_type="replay",
        config={
            "source_trace": str(trace_path),
            "num_trials": len(trials),
            "tolerance": tolerance,
        },
        dir=str(Path(trace_path).resolve().parent / "wandb" / "replay"),
        reinit=True,
    )
    report: list[dict[str, Any]] = []
    failures = 0
    try:
        for row in trials:
            cfg = train_module.TrainConfig(
                learning_rate=float(row["learning_rate"]),
                weight_decay=float(row["weight_decay"]),
                epochs=int(row.get("epochs_run") or trace["epochs"]),
                seed=int(row["seed"]),
                data_seed=data_seed,
                dataset=dataset,
                model=model,
                trial_id=str(row.get("trial_id", "replay")),
            )
            result = _run_train_once(cfg, num_cpus=replay_cpus)
            expected = float(row["best_val_loss"])
            delta = abs(result.best_val_loss - expected)
            passed = delta <= tolerance
            failures += 0 if passed else 1
            report.append(
                {
                    "trial_id": row.get("trial_id"),
                    "learning_rate": cfg.learning_rate,
                    "weight_decay": cfg.weight_decay,
                    "epochs": cfg.epochs,
                    "seed": cfg.seed,
                    "expected": expected,
                    "actual": result.best_val_loss,
                    "delta": delta,
                    "passed": passed,
                }
            )
        run.log({"replay_trials": len(report), "replay_failures": failures})
        artifact = wandb.Artifact(
            name=f"replay-{trace.get('experiment_id', 'trace')}",
            type="report",
            description="Deterministic replay of a recorded sweep",
        )
        artifact.add_file(str(trace_path), name="search_trace.json")
        run.log_artifact(artifact)
    finally:
        run.finish(exit_code=0 if failures == 0 else 1)

    out = Path(trace_path).resolve().parent / "replay.json"
    atomic_write_json(
        out,
        {
            "source": str(trace_path),
            "tolerance": tolerance,
            "failures": failures,
            "trials": report,
        },
    )
    LOGGER.info(
        "replay finished: %d trials, %d mismatches -> %s", len(report), failures, out
    )
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ray Tune + Optuna/TPE + ASHA hyperparameter sweep with W&B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="path to sweep.yaml"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="where experiment directories are written",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="number of trials (overrides YAML)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="epochs per trial (overrides YAML)"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="base search seed (overrides YAML)"
    )
    parser.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="synthetic dataset seed (overrides YAML)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="max concurrent trials (overrides YAML)",
    )
    parser.add_argument(
        "--project", type=str, default=None, help="W&B project (overrides YAML)"
    )
    parser.add_argument(
        "--entity", type=str, default=None, help="W&B entity (overrides YAML)"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "online", "offline"],
        default="auto",
        help="W&B mode; auto = online only if credentials exist",
    )
    parser.add_argument(
        "--ray-address",
        default="local",
        help="'local', 'auto', or an existing Ray address",
    )
    parser.add_argument(
        "--num-cpus", type=int, default=None, help="CPUs for a local Ray instance"
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="replay a search_trace.json and assert determinism",
    )
    parser.add_argument(
        "--repro-tol",
        type=float,
        default=1e-6,
        help="absolute tolerance for the reproducibility assertion",
    )
    parser.add_argument(
        "--no-report", action="store_true", help="skip markdown report generation"
    )
    parser.add_argument(
        "--no-report-artifact",
        action="store_true",
        help="generate report.md but do not log a W&B report artifact",
    )
    parser.add_argument(
        "--no-register-sweep",
        action="store_true",
        help="do not create a post-hoc W&B Sweep entity online",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        choices=[0, 1, 2, 3],
        default=1,
        help="Ray Tune verbosity",
    )
    parser.add_argument("--log-level", default="INFO", help="project logger level")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.log_level = str(args.log_level).upper()
    if args.replay is not None:
        configure_logging(args.log_level)
        mode = resolve_wandb_mode(None if args.mode == "auto" else args.mode)
        loaded = _apply_overrides(load_config(args.config), args)
        return replay_trace(
            args.replay,
            mode=mode,
            project=loaded.experiment.project,
            entity=loaded.experiment.entity,
            tolerance=float(args.repro_tol),
        )
    return run_sweep(args)


if __name__ == "__main__":
    raise SystemExit(main())
