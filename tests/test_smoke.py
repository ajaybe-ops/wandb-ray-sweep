"""End-to-end 2-trial smoke test.

This is the acceptance test that ties everything together:

* a real local Ray cluster runs two Tune trials,
* Optuna TPE samples the search space,
* ASHA is active (grace period 1, reduction factor 2),
* every trial is a real offline W&B run with non-empty ``.wandb`` data,
* the best checkpoint becomes a ``model`` artifact,
* the reproducibility assertion reruns the winner,
* ``report.md`` is generated.

It is marked ``slow`` for selective runs but included in the default suite so
CI exercises the same path a user does.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from src import sweep

pytestmark = pytest.mark.slow

SMOKE_CONFIG = {
    "sweep": {
        "method": "bayes",
        "metric": {"name": "val_loss", "goal": "minimize"},
        "early_terminate": {"type": "hyperband", "min_iter": 1, "max_iter": 2},
        "parameters": {
            "learning_rate": {
                "distribution": "log_uniform_values",
                "min": 1e-4,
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
        "name": "smoke",
        "num_samples": 2,
        "epochs": 2,
        "seed": 123,
        "data_seed": 456,
        "project": "wandb-ray-sweep-smoke",
        "entity": None,
        "dataset": {
            "n_train": 96,
            "n_val": 48,
            "n_features": 6,
            "teacher_hidden": 12,
            "noise": 0.1,
        },
        "model": {"hidden": 12, "depth": 1, "batch_size": 24},
        "optimizer": {"name": "adamw"},
        "resources_per_trial": {"cpu": 1, "gpu": 0},
        "max_concurrent_trials": 1,
        "asha": {"grace_period": 1, "reduction_factor": 2, "brackets": 1},
        "save_checkpoints": "best",
    },
}


def test_two_trial_sweep_end_to_end(tmp_path: Path) -> None:
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(
        yaml.safe_dump(SMOKE_CONFIG, sort_keys=False), encoding="utf-8"
    )
    results_root = tmp_path / "results"

    args = sweep.build_parser().parse_args(
        [
            "--config",
            str(config_path),
            "--results-dir",
            str(results_root),
            "--num-samples",
            "2",
            "--epochs",
            "2",
            "--max-concurrent",
            "1",
            "--mode",
            "offline",
            "--ray-address",
            "local",
            "--num-cpus",
            "2",
            "--verbose",
            "0",
            "--log-level",
            "WARNING",
            "--no-register-sweep",
            "--no-report-artifact",
        ]
    )

    assert sweep.run_sweep(args) == 0

    experiments = [
        path
        for path in results_root.iterdir()
        if path.is_dir() and (path / "summary.json").exists()
    ]
    assert len(experiments) == 1, experiments
    exp = experiments[0]

    summary = json.loads((exp / "summary.json").read_text(encoding="utf-8"))
    trials = json.loads((exp / "trials.json").read_text(encoding="utf-8"))["trials"]

    # -- trial accounting --------------------------------------------------
    assert summary["num_trials"] == 2
    assert len(trials) == 2
    ids = {row["trial_id"] for row in trials}
    assert summary["best_trial_id"] in ids
    assert (
        summary["num_completed"] + summary["num_early_stopped"] + summary["num_failed"]
        == 2
    )
    assert summary["num_failed"] == 0
    assert all(row["status"] in {"completed", "early_stopped"} for row in trials)

    # -- W&B is the system of record --------------------------------------
    for row in trials:
        assert row["wandb_run_id"], row
        assert row["wandb_run_dir"]
        history = row["history"]
        assert history, f"trial {row['trial_id']} logged no epochs"
        for metric in ("train_loss", "val_loss", "lr", "weight_decay"):
            assert metric in history[0], (row["trial_id"], metric)

    wandb_files = [
        path
        for path in (exp / "wandb").rglob("*.wandb")
        if path.is_file() and path.stat().st_size > 0
    ]
    assert wandb_files, "no non-empty .wandb transaction files were written"
    blob = b"".join(path.read_bytes() for path in wandb_files)
    assert b"val_loss" in blob
    assert b"weight_decay" in blob

    # -- best checkpoint + artifact ---------------------------------------
    assert summary["artifact_name"] == f"best-model-{summary['experiment_id']}"
    checkpoint = Path(summary["best_checkpoint_path"])
    assert checkpoint.exists() and checkpoint.stat().st_size > 0
    assert Path(summary["best_wandb_run_dir"]).exists()

    # -- reproducibility assertion ----------------------------------------
    repro = summary["repro"]
    assert repro["passed"] is True, repro
    assert repro["delta"] <= repro["tolerance"]

    # -- trace + report ----------------------------------------------------
    trace = json.loads((exp / "search_trace.json").read_text(encoding="utf-8"))
    assert trace["metric"] == "val_loss"
    assert trace["goal"] == "minimize"
    assert 1 <= len(trace["trials"]) <= 2

    report = (exp / "report.md").read_text(encoding="utf-8")
    assert "# W&B × Ray Tune Sweep Report" in report
    assert "Reproducibility assertion" in report
    assert "**PASS**" in report
    assert "Top 10 trials" in report
    assert summary["experiment_id"] in report
