# W&B × Ray Tune sweep

A reproducible hyperparameter sweep over `learning_rate` and `weight_decay`:
**Ray Tune** executes trials, **Optuna TPE** proposes them (`method: bayes`),
**ASHA** stops weak trials early, and **Weights & Biases** is the system of
record for every trial, every epoch, the ASHA decisions, the winning model and
the final report.

The task is a deterministic CPU-only teacher–student regression, so the whole
thing runs on a laptop and in CI without a dataset download or a GPU.

---

## Design note

Ray Tune is the execution engine: it owns trial scheduling, checkpoint
plumbing and fault isolation. Bayesian sampling is Optuna's TPE wrapped in
`OptunaSearch`; early stopping is `ASHAScheduler`. The W&B sweep block in
`config/sweep.yaml` is the single source of truth for the space and objective.

There is exactly one W&B integration path, and it is **not** Ray's
`WandbLoggerCallback`. That callback forwards results to a fire-and-forget
actor, ignores trial error state, and finishes failed runs as successful. It
also loses the last epoch when Ray tears down a trial actor. Instead, a custom
driver-side `LoggerCallback` (`WandbRunLogger` in `src/sweep.py`) owns one real
W&B run per trial. The result is synchronous and explicit: per-epoch
`train_loss`, `val_loss`, `lr`, `weight_decay`; `asha_stop` events and
`stopped_at_epoch` when ASHA cuts a trial; `exit_code=1` plus
`failure_reason=oom|diverged|error` when a trial dies; a `best-trial` tag and a
`model` artifact for the winner. The driver also registers a real W&B Sweep
online with `prior_runs`, so the runs are attached to a sweep entity rather
than floating loose.

Reproducibility is structural, not hopeful. The per-trial seed is a stable
hash of the config, never of trial order; the dataset seed is fixed and stored
in every checkpoint; Torch runs single-threaded with deterministic kernels. At
the end the winner is rerun through the same `train_once` function and the
sweep fails if `best_val_loss` differs beyond `--repro-tol`.

Offline is a first-class mode: no API key is required, every trial still
writes a real `.wandb` transaction file, and `wandb sync` uploads later.

*(≈255 words)*

---

## Repository layout

```
wandb-ray-sweep/
├── README.md
├── requirements.txt              # pinned, tested versions
├── pyproject.toml                # black / ruff / mypy / pytest config
├── Makefile                      # make install|sweep|report|test|lint|typecheck
├── config/
│   ├── sweep.yaml                # search space + experiment + ASHA
│   └── cluster.yaml              # optional Ray AWS cluster (inert by default)
├── src/
│   ├── utils.py                  # seeding, provenance, hashing, atomic IO, W&B env
│   ├── train.py                  # deterministic data/model/loop + Tune trainable
│   ├── sweep.py                  # driver, W&B logger callback, repro + replay, CLI
│   └── report.py                 # markdown report + W&B report artifact
├── tests/
│   ├── test_search_space.py      # config, TPE, scheduler, seeds, IO, determinism
│   ├── test_wandb_callback.py    # ASHA-stop / failure / artifact behaviour
│   └── test_smoke.py             # real 2-trial Ray Tune sweep, offline W&B
└── .github/workflows/ci.yml
```

Runtime outputs go to `results/<experiment_id>/` (git-ignored):

```
results/<experiment_id>/
├── report.md                     # the human-readable report
├── summary.json                  # winner, counts, repro result, durations
├── trials.json                   # per-trial ledger (status, history, run ids)
├── search_trace.json             # portable replay input
├── run.json                      # command, git SHA, environment
├── effective_config.yaml         # config after CLI overrides
├── checkpoints/<trial_id>.pt     # best checkpoint per trial
├── failures/<trial_id>.json      # reason for each failed trial
├── progress/<trial_id>.json      # crash-safe per-trial progress
├── wandb/<trial_id>/             # real W&B run directory (offline)
└── ray/<experiment_id>/          # Ray Tune experiment state
```

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Full end-to-end sweep + report (offline unless WANDB_API_KEY is set)
make sweep
make report
```

`make` is optional. The equivalent raw commands are:

```bash
python src/sweep.py --num-samples 20 --project my-sweep --entity my-team --epochs 10
python src/report.py --latest
```

- Without `WANDB_API_KEY` (or `~/.netrc`) the sweep runs in **offline** mode.
- With a key you do not need to pass anything: the mode is auto-detected.
- Force a mode with `--mode offline` / `--mode online`.

### Common overrides

```bash
# shorter local run
make sweep NUM_SAMPLES=4 EPOCHS=3 PROJECT=my-sweep

# explicit CLI, cluster head, custom config
python src/sweep.py --config config/sweep.yaml --num-samples 20 \
  --project my-sweep --entity my-team --epochs 10 \
  --ray-address auto --max-concurrent 8

# regenerate the report for a specific experiment
python src/report.py --experiment-dir results/<experiment_id>
```

---

## What a run logs to W&B

Each trial is one run in the configured project, grouped by experiment id:

| W&B field | Content |
| --- | --- |
| `config` | `learning_rate`, `weight_decay`, `trial_id`, `experiment_id`, per-trial `seed`, `data_seed`, `epochs`, git SHA/branch/dirty |
| history (per epoch) | `train_loss`, `val_loss`, `lr`, `weight_decay` |
| early-stop event | `asha_stop=1`, `stopped_at_epoch`, plus `asha_stopped=True` in the summary |
| failure | summary `status=failed`, `failure_reason` (`oom` / `diverged` / `error`), `error`, and `exit_code=1` on the run |
| winner | tag `best-trial`, summary `best_trial=True`, artifact `best-model-<experiment>` (`type=model`) |
| sweep summary run | counts, winner config, repro result, and a `wandb.Table` of all trials |
| ledger artifact | `sweep-ledger-<experiment>` (`type=dataset`): `trials.json` + `search_trace.json` |
| report artifact | `sweep-report-<experiment>` (`type=report`): `report.md` + ledger + trace |

Every run config also contains the git SHA, git branch, dirty flag, and Ray /
Python / Torch / W&B versions, so a result can always be traced to code.

---

## Why this W&B integration path

Ray ships `ray.tune.integration.wandb.WandbLoggerCallback`. It was evaluated
and rejected for this use case:

1. It sends reports to a separate actor. When a Tune trial actor is torn down,
   the final epoch can be lost before the actor flushes.
2. It has no concept of trial failure. A trial that raises `OOM` is finished
   as a successful run, which makes W&B's system-of-record claim false.
3. It cannot express an ASHA stop as a first-class W&B event.

`WandbRunLogger` is deliberately boring: the driver process opens one run per
trial, logs each `on_trial_result`, and finalizes in `on_trial_complete`
(normal or early-stopped) or `on_trial_error` (failed, `exit_code=1`). That
also makes offline behaviour deterministic:

- `WANDB__DISABLE_SERVICE=true` runs W&B's backend **in-process**, so files are
  written synchronously instead of by a subprocess Ray may kill.
- `WANDB_ALLOW_OFFLINE_ARTIFACTS=false` stops W&B from contacting the server
  while serialising tables and artifacts in offline mode.

Online, after the sweep, `wandb.sweep(..., prior_runs=[...])` registers a real
W&B Sweep and attaches every completed run to it. `--no-register-sweep`
disables that step.

### Syncing offline runs

```bash
wandb sync results/<experiment_id>/wandb
```

`report.md` and `summary.json` are complete without the network; the report
lists the local `.wandb` files as evidence.

---

## Search space

`config/sweep.yaml` holds both the W&B sweep spec and the Ray experiment:

```yaml
sweep:
  method: bayes                 # Optuna TPE through OptunaSearch
  metric: {name: val_loss, goal: minimize}
  parameters:
    learning_rate: {distribution: log_uniform_values, min: 1.0e-5, max: 1.0e-2}
    weight_decay:  {distribution: log_uniform_values, min: 1.0e-6, max: 1.0e-2}

experiment:
  epochs: 10
  seed: 1234                    # search + per-config seed derivation
  data_seed: 4321               # fixed dataset (teacher weights, samples, noise)
  asha: {grace_period: 2, reduction_factor: 2, brackets: 1}
```

To add a hyperparameter: add it under `sweep.parameters`, consume it in
`src/train.py`, and log it in `WandbRunLogger`. Nothing else changes. The
defaults are the only required dimensions; an empty/extra key is a config
error rather than a silent no-op.

---

## Reproducibility

- `experiment.seed` seeds the search (Optuna sampler) and the per-trial seed.
- Per-trial seed = `base_seed + blake2b(config)`; it depends on the config, not
  on the order ASHA happened to schedule trials. Replaying the trace therefore
  reproduces the same model.
- `experiment.data_seed` deterministically generates the teacher weights, the
  train/val samples and the noise. It is stored in every checkpoint and every
  W&B run config.
- Training is single-threaded CPU with `torch.use_deterministic_algorithms`.
- After the sweep, the winner is rerun with its exact seed and
  `epochs_run` through the same `train_once` function used by the trial. The
  absolute difference must be `<= --repro-tol` (default `1e-6`), otherwise the
  sweep fails. The result is in `summary.json` and `report.md`.

Two additional guarantees:

```bash
# replay every recorded config (fails on any mismatch)
python src/sweep.py --replay results/<experiment_id>/search_trace.json
```

---

## Failure handling

`src/train.py` classifies failures into `oom`, `diverged`, `error` or
`interrupted`, writes `failures/<trial_id>.json`, and re-raises so Ray knows
the trial failed. The driver logs the same reason to W&B and finishes the run
with `exit_code=1`. `FailureConfig(max_failures=0)` semantics are used
(`max_failures=0`), so a failing trial is not retried into a misleading
success.

The smoke test covers a simulated OOM and an ASHA-cut trial; see
`tests/test_wandb_callback.py`.

---

## Testing and static checks

```bash
make test        # 19 fast unit tests + real 2-trial smoke sweep
make lint        # ruff + black --check
make typecheck   # mypy
```

The smoke test is a genuine end-to-end run: local Ray, Optuna TPE, ASHA, two
offline W&B runs with non-empty `.wandb` files, a checkpoint artifact, the
reproducibility assertion and `report.md`.

CI (`.github/workflows/ci.yml`) runs the same commands on Python 3.10 with
offline W&B.

### Windows note

On machines with Smart App Control, some unsigned console launchers (including
`black.exe` and mypy's compiled `.pyd` modules) are blocked. Use
`python -m black`, `python -m mypy` (or a Linux CI runner) instead. The Python
APIs used by this repo are unaffected. Ray 2.44.1 is pinned partly because its
Windows wheels pass this policy; do not call `ray.shutdown()` on Windows
(releases Ray resources at process exit instead).

---

## Optional Ray cluster

`config/cluster.yaml` is an inert AWS template. Nothing in it runs unless you
explicitly execute `ray up`. Typical flow:

```bash
ray up config/cluster.yaml
python src/sweep.py --ray-address auto --num-samples 20 --epochs 10
```

If you provision a GPU node type, set `experiment.resources_per_trial.gpu: 1`
and keep `torch` CPU/GPU compatible. The sweep is designed to be CPU-first; no
cloud GPU provisioning is required.

---

## Acceptance-criteria map

| Criterion | Where it is implemented | Evidence |
| --- | --- | --- |
| Ray Tune + ASHA / HyperBand | `build_scheduler`, `tune.run` | `results/*/summary.json`, `trials.json` |
| W&B system of record, per-epoch metrics | `WandbRunLogger` | `.wandb` files, `trials.json` histories |
| Bayesian search (`method: bayes`) | `build_searcher` (`OptunaSearch` + TPE) | searcher test, `summary.json.method` |
| Best checkpoint artifact | `mark_best` | `best-model-<id>` artifact, `checkpoints/*.pt` |
| Fixed seeds + git SHA | `derive_trial_seed`, `git_provenance` | every W&B config, `summary.json.git` |
| Failure / OOM marked failed | `on_trial_error`, `classify_failure` | `tests/test_wandb_callback.py`, `failures/` |
| ASHA stop logged as W&B event | `on_trial_complete` | `asha_stop` in `.wandb`, report section |
| Reproducibility assertion | `_reproduce_best` | `summary.json.repro`, report |
| `make sweep` / `make report` | `Makefile` | end-to-end run |
| Typed, formatted, tested | mypy/black/ruff/pytest | CI |
| No hardcoded keys | `resolve_wandb_mode` | `WANDB_API_KEY` only |
