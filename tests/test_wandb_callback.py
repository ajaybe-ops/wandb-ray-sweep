"""Focused tests for the driver-side W&B logger.

Ray's own ``WandbLoggerCallback`` is intentionally not used, so the behaviour
that matters is exactly the behaviour exercised here:

* every trial gets a W&B run with per-epoch metrics,
* an ASHA stop is written as an explicit W&B event,
* a failed/OOM trial is recorded as failed (never silently successful),
* the winner is tagged and its checkpoint is logged as a ``model`` artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src import sweep
from src.utils import configure_wandb_env, ensure_dir

EXPERIMENT = sweep.ExperimentSpec(
    name="unit",
    num_samples=2,
    epochs=4,
    seed=1,
    data_seed=2,
    project="unit-project",
    entity=None,
    dataset={
        "n_train": 8,
        "n_val": 8,
        "n_features": 2,
        "teacher_hidden": 2,
        "noise": 0.1,
    },
    model={"hidden": 2, "depth": 1, "batch_size": 4},
    optimizer="adamw",
    resources_per_trial={"cpu": 1.0, "gpu": 0.0},
    max_concurrent_trials=1,
    asha={"grace_period": 1},
    save_checkpoints="best",
)

TRIAL_CONFIG = {
    "learning_rate": 0.01,
    "weight_decay": 0.001,
    "_experiment": {"seed": 1, "data_seed": 2},
}


class FakeTrial:
    """The subset of ``ray.tune.experiment.Trial`` the callback touches."""

    def __init__(
        self, trial_id: str, last_result: dict[str, Any] | None = None
    ) -> None:
        self.trial_id = trial_id
        self.config = dict(TRIAL_CONFIG)
        self.last_result = last_result or {}
        self.error_file = None


def _wandb_blob(run_root: Path) -> bytes:
    files = [path for path in run_root.rglob("*.wandb") if path.is_file()]
    assert files, f"no .wandb file under {run_root}"
    return b"".join(path.read_bytes() for path in files)


def test_callback_records_early_stop_failure_and_artifact(tmp_path: Path) -> None:
    configure_wandb_env("offline", tmp_path / "wandb")
    callback = sweep.WandbRunLogger(
        experiment=EXPERIMENT,
        experiment_id="unit-exp",
        experiment_dir=tmp_path / "unit-exp",
        mode="offline",
        search_method="bayes",
        provenance={"git_sha": "deadbeef", "git_branch": "test", "git_dirty": False},
        environment={"python": "3.10"},
    )

    # -- trial 1: ASHA stops it after 2 of 4 epochs, then it wins -------
    stopped = FakeTrial("t-stop")
    callback.on_trial_start(0, [stopped], stopped)
    for epoch in (1, 2):
        callback.on_trial_result(
            0,
            [stopped],
            stopped,
            {
                "epoch": epoch,
                "train_loss": 1.0 / epoch,
                "val_loss": 1.0 / epoch,
                "lr": 0.01,
                "weight_decay": 0.001,
            },
        )
    stopped.last_result = {
        "training_iteration": 2,
        "best_val_loss": 0.5,
        "best_epoch": 2,
    }
    callback.on_trial_complete(0, [stopped], stopped)

    checkpoint = ensure_dir(tmp_path / "unit-exp" / "checkpoints") / "t-stop.pt"
    checkpoint.write_bytes(b"weights")
    callback.mark_best(
        "t-stop",
        checkpoint_path=checkpoint,
        artifact_name="best-model-unit-exp",
    )

    # -- trial 2: an OOM failure ---------------------------------------
    failed = FakeTrial("t-oom")
    callback.on_trial_start(0, [failed], failed)
    callback.on_trial_result(
        0,
        [failed],
        failed,
        {
            "epoch": 1,
            "train_loss": 2.0,
            "val_loss": 2.0,
            "lr": 0.01,
            "weight_decay": 0.001,
        },
    )
    ensure_dir(callback.failure_dir)
    (callback.failure_dir / "t-oom.json").write_text(
        json.dumps(
            {"trial_id": "t-oom", "reason": "oom", "error": "CUDA out of memory"}
        ),
        encoding="utf-8",
    )
    callback.on_trial_error(0, [failed], failed)

    records = {record["trial_id"]: record for record in callback.finalize()}

    # -- ledger ---------------------------------------------------------
    assert records["t-stop"]["status"] == "early_stopped"
    assert records["t-stop"]["epochs_run"] == 2
    assert records["t-stop"]["best_val_loss"] == 0.5
    assert records["t-stop"]["best_trial"] is True
    assert records["t-stop"]["artifact_name"] == "best-model-unit-exp"

    assert records["t-oom"]["status"] == "failed"
    assert records["t-oom"]["failure_reason"] == "oom"
    assert "out of memory" in records["t-oom"]["error"]

    # -- W&B evidence ---------------------------------------------------
    stopped_blob = _wandb_blob(tmp_path / "unit-exp" / "wandb" / "t-stop")
    assert b"asha_stop" in stopped_blob
    assert b"stopped_at_epoch" in stopped_blob

    failed_blob = _wandb_blob(tmp_path / "unit-exp" / "wandb" / "t-oom")
    assert b"failure_reason" in failed_blob
    assert b"oom" in failed_blob
    assert b"trial_failed" in failed_blob

    # -- summary run owns the best-model artifact -----------------------
    summary_payload = {
        "method": "bayes",
        "num_trials": 2,
        "num_completed": 0,
        "num_early_stopped": 1,
        "num_failed": 1,
        "best_trial_id": "t-stop",
        "best_learning_rate": 0.01,
        "best_weight_decay": 0.001,
        "best_val_loss": 0.5,
        "best_epoch": 2,
        "best_wandb_run_id": records["t-stop"]["wandb_run_id"],
        "best_wandb_run_url": records["t-stop"]["wandb_run_url"],
        "repro": {"passed": True, "delta": 0.0},
    }
    sweep._log_summary_run(
        experiment=EXPERIMENT,
        experiment_id="unit-exp",
        experiment_dir=tmp_path / "unit-exp",
        mode="offline",
        provenance={"git_sha": "deadbeef", "git_branch": "test", "git_dirty": False},
        environment={"python": "3.10"},
        summary=summary_payload,
        records=list(records.values()),
        winner=records["t-stop"],
        checkpoint_path=checkpoint,
        artifact_name="best-model-unit-exp",
    )
    summary_blob = _wandb_blob(tmp_path / "unit-exp" / "wandb" / "summary")
    assert b"best-model-unit-exp" in summary_blob
    assert b"sweep-ledger-unit-exp" in summary_blob
    assert b"repro_passed" in summary_blob

    # -- ledger on disk -------------------------------------------------
    ledger = json.loads(
        (tmp_path / "unit-exp" / "trials.json").read_text(encoding="utf-8")
    )
    assert len(ledger["trials"]) == 2
