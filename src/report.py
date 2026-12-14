"""Markdown report + W&B report artifact for a finished sweep.

Data source policy
------------------
* Online: the W&B public API is authoritative (run states, summaries, URLs).
* Offline: the driver-written ``trials.json`` ledger is authoritative, and the
  local ``.wandb`` transaction files are shown as evidence.  Sync the run
  directory with ``wandb sync results/<experiment>/wandb`` to upload later.

The report is always written to ``<experiment_dir>/report.md`` and (unless
disabled) logged as a real W&B artifact of type ``report``.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import wandb

try:  # imported as ``src.report``
    from .utils import (
        DEFAULT_RESULTS_DIR,
        LOGGER,
        atomic_write_text,
        configure_logging,
        configure_wandb_env,
        ensure_dir,
        format_float,
        read_json,
        read_json_if_exists,
    )
except ImportError:  # imported as ``report`` (``python src/report.py``)
    from utils import (  # type: ignore[no-redef]
        DEFAULT_RESULTS_DIR,
        LOGGER,
        atomic_write_text,
        configure_logging,
        configure_wandb_env,
        ensure_dir,
        format_float,
        read_json,
        read_json_if_exists,
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def find_latest_experiment(results_dir: Path | str = DEFAULT_RESULTS_DIR) -> Path:
    root = Path(results_dir)
    if not root.exists():
        raise FileNotFoundError(f"results directory does not exist: {root}")
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "summary.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"no experiments with summary.json under {root}")
    return max(candidates, key=lambda path: (path / "summary.json").stat().st_mtime)


def load_trials(experiment_dir: Path | str) -> list[dict[str, Any]]:
    payload = read_json_if_exists(Path(experiment_dir) / "trials.json")
    if payload is None:
        return []
    trials = payload.get("trials", []) if isinstance(payload, Mapping) else payload
    return [dict(row) for row in trials if isinstance(row, Mapping)]


def _fetch_wandb_runs(summary: Mapping[str, Any]) -> dict[str, dict[str, Any]] | None:
    if summary.get("mode") != "online":
        return None
    entity = summary.get("entity")
    project = summary.get("project")
    if not project:
        return None
    path = f"{entity}/{project}" if entity else str(project)
    try:
        api = wandb.Api()
        runs = api.runs(path, filters={"group": summary.get("experiment_id")})
        out: dict[str, dict[str, Any]] = {}
        for run in runs:
            config = dict(getattr(run, "config", {}) or {})
            trial_id = str(config.get("trial_id") or "")
            if not trial_id:
                name = str(getattr(run, "name", ""))
                trial_id = name.rsplit("-", 1)[-1]
            out[trial_id] = {
                "id": getattr(run, "id", None),
                "url": getattr(run, "url", None),
                "state": getattr(run, "state", None),
                "summary": dict(getattr(run, "summary", {}) or {}),
            }
        LOGGER.info("loaded %d W&B runs from %s", len(out), path)
        return out
    except Exception as exc:  # pragma: no cover - requires online W&B
        LOGGER.warning("W&B API unavailable (%s); falling back to local ledger", exc)
        return None


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    return format_float(value, digits=digits)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_None._\n"
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join("" if cell is None else str(cell) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([head, sep, *body]) + "\n"


def _run_cell(
    record: Mapping[str, Any], wandb_runs: Mapping[str, dict[str, Any]] | None
) -> str:
    if wandb_runs is not None:
        info = wandb_runs.get(str(record.get("trial_id")))
        if info and info.get("url"):
            return f"[{info.get('id') or 'run'}]({info['url']})"
    run_id = record.get("wandb_run_id") or "—"
    run_dir = record.get("wandb_run_dir")
    if run_dir:
        return f"`{run_id}`"
    return f"`{run_id}`"


def _offline_wandb_evidence(record: Mapping[str, Any]) -> str:
    run_dir = record.get("wandb_run_dir")
    if not run_dir:
        return "—"
    root = Path(str(run_dir))
    files = sorted(root.rglob("*.wandb"))
    if not files:
        return f"`{root.name}` (missing .wandb)"
    return f"`{files[0].name}` ({files[0].stat().st_size:,} B)"


def _sorted_trials(
    trials: Sequence[Mapping[str, Any]], goal: str
) -> list[dict[str, Any]]:
    rows = [dict(row) for row in trials]
    good = [
        row
        for row in rows
        if row.get("best_val_loss") is not None
        and math.isfinite(float(row["best_val_loss"]))
        and row.get("status") in {"completed", "early_stopped"}
    ]
    bad = [row for row in rows if row not in good]
    reverse = goal == "maximize"
    good.sort(key=lambda row: float(row["best_val_loss"]), reverse=reverse)
    return good + bad


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def build_markdown(
    summary: Mapping[str, Any],
    trials: Sequence[Mapping[str, Any]],
    *,
    wandb_runs: Mapping[str, dict[str, Any]] | None = None,
) -> str:
    mode = str(summary.get("mode", "offline"))
    goal = str(summary.get("goal", "minimize"))
    ordered = _sorted_trials(trials, goal)
    best_trial_id = summary.get("best_trial_id")
    repo_path = Path(summary.get("git", {}).get("project_root", "")).name or "repo"

    lines: list[str] = []
    lines.append("# W&B × Ray Tune Sweep Report")
    lines.append("")
    lines.append(
        f"**Experiment** `{summary.get('experiment_id', 'unknown')}` · "
        f"**Project** `{summary.get('project', '')}`"
        + (f" / `{summary.get('entity')}`" if summary.get("entity") else "")
        + f" · **Mode** `{mode}`"
    )
    lines.append("")

    # -- provenance -------------------------------------------------------
    git = summary.get("git", {}) or {}
    env = summary.get("env", {}) or {}
    lines.append("## Run metadata")
    lines.append("")
    lines.append(
        _md_table(
            ["Field", "Value"],
            [
                ["Experiment id", f"`{summary.get('experiment_id')}`"],
                ["W&B mode", f"`{mode}`"],
                ["Search", f"`{summary.get('method')}` (Optuna TPE when `bayes`)"],
                ["Objective", f"`{summary.get('metric')}` ({goal})"],
                [
                    "Trials",
                    f"{summary.get('num_trials')} total · {summary.get('num_completed')} completed · {summary.get('num_early_stopped')} early-stopped · {summary.get('num_failed')} failed",
                ],
                [
                    "Git SHA",
                    f"`{git.get('git_sha')}`"
                    + (" (dirty)" if git.get("git_dirty") else ""),
                ],
                ["Git branch", f"`{git.get('git_branch')}`"],
                [
                    "Python / Ray / W&B",
                    f"`{env.get('python')}` / `{env.get('ray')}` / `{env.get('wandb')}`",
                ],
                ["Torch / NumPy", f"`{env.get('torch')}` / `{env.get('numpy')}`"],
                ["Host", f"`{env.get('platform')}` · `{env.get('hostname')}`"],
                [
                    "Started / finished",
                    f"`{summary.get('started_at')}` → `{summary.get('finished_at')}`",
                ],
                ["Wall clock", f"{summary.get('duration_s')} s"],
                ["Command", f"`{summary.get('command')}`"],
            ],
        )
    )

    # -- winner -----------------------------------------------------------
    winner = next(
        (row for row in trials if str(row.get("trial_id")) == str(best_trial_id)), None
    )
    if winner is None and ordered:
        winner = ordered[0]
    lines.append("## Winner")
    lines.append("")
    if winner is None:
        lines.append("_No successful trial._")
    else:
        best_run_cell = _run_cell(winner, wandb_runs)
        lines.append(
            _md_table(
                ["Field", "Value"],
                [
                    ["Trial", f"`{winner.get('trial_id')}`"],
                    ["learning_rate", f"`{_fmt(winner.get('learning_rate'), 8)}`"],
                    ["weight_decay", f"`{_fmt(winner.get('weight_decay'), 8)}`"],
                    ["Best val_loss", f"**{_fmt(winner.get('best_val_loss'), 8)}**"],
                    ["Best epoch", f"{winner.get('best_epoch')}"],
                    ["Epochs run", f"{winner.get('epochs_run')}"],
                    ["Per-trial seed", f"`{winner.get('seed')}`"],
                    ["W&B run", best_run_cell],
                    ["Checkpoint", f"`{summary.get('best_checkpoint_path') or '—'}`"],
                    ["Artifact", f"`{summary.get('artifact_name') or '—'}`"],
                ],
            )
        )
        if mode == "offline":
            lines.append(f"Offline W&B evidence: {_offline_wandb_evidence(winner)}")
            lines.append("")

    # -- top 10 -----------------------------------------------------------
    lines.append("## Top 10 trials")
    lines.append("")
    top_rows = []
    for rank, row in enumerate(ordered[:10], start=1):
        top_rows.append(
            [
                rank,
                f"`{row.get('trial_id')}`",
                _fmt(row.get("learning_rate"), 8),
                _fmt(row.get("weight_decay"), 8),
                _fmt(row.get("best_val_loss"), 8),
                row.get("best_epoch"),
                row.get("epochs_run"),
                row.get("status"),
                _run_cell(row, wandb_runs),
            ]
        )
    lines.append(
        _md_table(
            [
                "#",
                "Trial",
                "learning_rate",
                "weight_decay",
                "best val_loss",
                "best epoch",
                "epochs run",
                "status",
                "W&B run",
            ],
            top_rows,
        )
    )

    # -- early stops ------------------------------------------------------
    early = [row for row in trials if row.get("status") == "early_stopped"]
    lines.append("## ASHA early stops")
    lines.append("")
    if early:
        lines.append(
            _md_table(
                [
                    "Trial",
                    "Stopped after epoch",
                    "Best val_loss",
                    "Epochs run",
                    "W&B run",
                ],
                [
                    [
                        f"`{row.get('trial_id')}`",
                        row.get("epochs_run"),
                        _fmt(row.get("best_val_loss"), 8),
                        row.get("epochs_run"),
                        _run_cell(row, wandb_runs),
                    ]
                    for row in early
                ],
            )
        )
        lines.append(
            "Each stop is also a W&B event (`asha_stop=1`, `stopped_at_epoch`) and a "
            "run summary field, so the decision is queryable from W&B."
        )
    else:
        lines.append("_No trial was stopped early (all completed their epoch budget)._")
    lines.append("")

    # -- failures ---------------------------------------------------------
    failed = [row for row in trials if row.get("status") == "failed"]
    lines.append("## Failures")
    lines.append("")
    if failed:
        lines.append(
            _md_table(
                ["Trial", "Reason", "Error", "W&B run"],
                [
                    [
                        f"`{row.get('trial_id')}`",
                        row.get("failure_reason"),
                        (str(row.get("error") or "").replace("\n", " ")[:240] or "—"),
                        _run_cell(row, wandb_runs),
                    ]
                    for row in failed
                ],
            )
        )
        lines.append(
            "Failed runs are finished with `exit_code=1`, so W&B marks them failed "
            "rather than silently successful."
        )
    else:
        lines.append("_No failed trials._")
    lines.append("")

    # -- reproducibility --------------------------------------------------
    repro = summary.get("repro", {}) or {}
    lines.append("## Reproducibility assertion")
    lines.append("")
    lines.append(
        _md_table(
            ["Field", "Value"],
            [
                ["Winner rerun epochs", repro.get("epochs")],
                ["Per-trial seed", f"`{repro.get('seed')}`"],
                ["Data seed", f"`{repro.get('data_seed')}`"],
                ["Expected best val_loss", _fmt(repro.get("expected"), 12)],
                ["Actual best val_loss", _fmt(repro.get("actual"), 12)],
                ["Absolute delta", _fmt(repro.get("delta"), 6)],
                ["Tolerance", _fmt(repro.get("tolerance"), 6)],
                ["Executor", f"`{repro.get('executor', 'local')}`"],
                ["Result", "**PASS**" if repro.get("passed") else "**FAIL**"],
            ],
        )
    )
    lines.append(
        "The winner is rerun through the same pure `train_once` path, with the same "
        "config-derived seed and data seed, on a Ray worker with the trial's CPU "
        "reservation so BLAS threads match. A mismatch fails the sweep."
    )
    lines.append("")

    # -- W&B views --------------------------------------------------------
    lines.append("## W&B views & artifacts")
    lines.append("")
    sweep_url = summary.get("sweep_url")
    entity = summary.get("entity")
    project = summary.get("project")
    if sweep_url:
        lines.append(f"- Sweep: [{sweep_url}]({sweep_url})")
    elif summary.get("sweep_id"):
        lines.append(f"- Sweep id: `{summary['sweep_id']}`")
    if mode == "online" and project:
        base = (
            f"https://wandb.ai/{entity}/{project}"
            if entity
            else f"https://wandb.ai/{project}"
        )
        lines.append(f"- Project workspace: [{base}]({base})")
        lines.append(
            f"- Parallel coordinates: open the project workspace and group by `{summary.get('experiment_id')}`."
        )
    else:
        lines.append(
            "- Offline: sync with `wandb sync results/<experiment>/wandb` and open the project "
            "workspace. The local ledger (`trials.json`) and report are complete without the network."
        )
    lines.append("- Ledger: `trials.json` · Trace: `search_trace.json`")
    lines.append(
        f"- Best model artifact: `{summary.get('artifact_name') or '—'}` (type `model`)"
    )
    lines.append(
        f"- Report artifact: `sweep-report-{summary.get('experiment_id')}` (type `report`)"
    )
    lines.append("")

    # -- reproduce --------------------------------------------------------
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append(f"cd {repo_path}")
    lines.append(
        f"python src/sweep.py --num-samples {summary.get('num_trials')} "
        f"--epochs {summary.get('best_epochs_run')} "
        f"--project {summary.get('project')}"
        + (f" --entity {entity}" if entity else "")
    )
    lines.append(
        f"python src/report.py --experiment-dir {summary.get('experiment_id')}"
    )
    lines.append("# deterministic replay of every recorded config:")
    lines.append(
        f"python src/sweep.py --replay results/{summary.get('experiment_id')}/search_trace.json"
    )
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------
def _log_report_artifact(
    *,
    experiment_dir: Path,
    summary: Mapping[str, Any],
    report_path: Path,
    mode: str,
    project: str,
    entity: str | None,
) -> None:
    configure_wandb_env(mode, experiment_dir / "wandb")
    run_dir = ensure_dir(experiment_dir / "wandb" / "report")
    run = wandb.init(
        project=project,
        entity=entity,
        mode=mode,
        name=f"{summary.get('experiment_id')}-report",
        group=str(summary.get("experiment_id")),
        job_type="report",
        tags=["sweep-report"],
        config={
            "experiment_id": summary.get("experiment_id"),
            "best_trial_id": summary.get("best_trial_id"),
            "best_val_loss": summary.get("best_val_loss"),
            "repro_passed": (summary.get("repro") or {}).get("passed"),
        },
        dir=str(run_dir),
        reinit=True,
    )
    try:
        artifact = wandb.Artifact(
            name=f"sweep-report-{summary.get('experiment_id')}",
            type="report",
            description=f"Markdown report for {summary.get('experiment_id')}",
        )
        artifact.add_file(str(report_path), name="report.md")
        for name in ("trials.json", "search_trace.json"):
            candidate = experiment_dir / name
            if candidate.exists():
                artifact.add_file(str(candidate), name=name)
        run.log_artifact(artifact)
        run.summary.update(
            {
                "best_val_loss": summary.get("best_val_loss"),
                "best_trial_id": summary.get("best_trial_id"),
                "repro_passed": (summary.get("repro") or {}).get("passed"),
            }
        )
    finally:
        run.finish(exit_code=0)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def generate_report(
    experiment_dir: Path | str,
    *,
    mode: str | None = None,
    project: str | None = None,
    entity: str | None = None,
    tolerance: float | None = None,
    log_artifact: bool = True,
) -> Path:
    experiment_dir = Path(experiment_dir).resolve()
    summary_path = experiment_dir / "summary.json"
    summary = read_json(summary_path)
    if not isinstance(summary, Mapping):
        raise ValueError(f"{summary_path}: expected a mapping")
    summary = dict(summary)
    if mode:
        summary["mode"] = mode
    if project:
        summary["project"] = project
    if entity is not None:
        summary["entity"] = entity
    if tolerance is not None and isinstance(summary.get("repro"), Mapping):
        summary["repro"] = dict(summary["repro"])

    trials = load_trials(experiment_dir)
    wandb_runs = _fetch_wandb_runs(summary)
    markdown = build_markdown(summary, trials, wandb_runs=wandb_runs)
    report_path = experiment_dir / "report.md"
    atomic_write_text(report_path, markdown)
    LOGGER.info("wrote %s", report_path)

    if log_artifact:
        try:
            _log_report_artifact(
                experiment_dir=experiment_dir,
                summary=summary,
                report_path=report_path,
                mode=str(summary.get("mode", "offline")),
                project=str(summary.get("project")),
                entity=(str(summary["entity"]) if summary.get("entity") else None),
            )
        except Exception:  # pragma: no cover - online/offline W&B failure
            LOGGER.exception("could not log the W&B report artifact")
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a markdown + W&B artifact report for a sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="path to results/<experiment_id>",
    )
    group.add_argument(
        "--latest",
        action="store_true",
        help="use the newest experiment under --results-dir",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="results root used by --latest",
    )
    parser.add_argument(
        "--mode",
        choices=["online", "offline"],
        default=None,
        help="override the report data mode",
    )
    parser.add_argument(
        "--project", type=str, default=None, help="override W&B project"
    )
    parser.add_argument("--entity", type=str, default=None, help="override W&B entity")
    parser.add_argument(
        "--no-artifact",
        action="store_true",
        help="write report.md but do not log a W&B artifact",
    )
    parser.add_argument("--log-level", default="INFO", help="logger level")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(str(args.log_level).upper())
    if args.experiment_dir is not None:
        experiment_dir = Path(args.experiment_dir)
        if not experiment_dir.is_absolute() and not experiment_dir.exists():
            # Convenience: allow `--experiment-dir <id>` from the repo root.
            candidate = Path(args.results_dir) / experiment_dir
            if candidate.exists():
                experiment_dir = candidate
    elif args.latest:
        experiment_dir = find_latest_experiment(args.results_dir)
    else:
        experiment_dir = find_latest_experiment(args.results_dir)
    report_path = generate_report(
        experiment_dir,
        mode=args.mode,
        project=args.project,
        entity=args.entity,
        log_artifact=not args.no_artifact,
    )
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
