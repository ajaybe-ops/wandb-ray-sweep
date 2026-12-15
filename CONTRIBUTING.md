# Contributing

Thanks for taking a look. This repository is intentionally small: a deterministic
CPU task, a Ray Tune driver, a driver-side W&B logger, and a report generator.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Before opening a PR

```bash
make lint        # ruff + black --check
make typecheck   # mypy src
make test        # 20 unit tests + 2-trial Ray Tune smoke test
```

`make check` runs all three. CI runs the same commands on Ubuntu with Python
3.10 and offline W&B, so a green local `make check` is a good predictor.

## Extending the search space

1. Add the parameter under `sweep.parameters` in `config/sweep.yaml` using a
   W&B sweep distribution (`log_uniform_values`, `uniform`, `choice`, ...).
2. Read it in `src/train.py` (`trainable` / `TrainConfig`) and use it.
3. Log it in `WandbRunLogger` if it should appear in W&B history.
4. Include it in the seed derivation if changing it should change the model
   (the per-trial seed is a hash of the searched config).

Add a unit test in `tests/test_search_space.py` for any new parsing or
validation rule.

## Ground rules

- Never commit credentials. W&B is configured with `WANDB_API_KEY` only; offline
  mode is the default when no key is present.
- Keep the training loop deterministic: no unseeded randomness, no
  time-dependent behavior, and no changes that depend on trial order.
- Keep the W&B integration driver-side. Do not reintroduce Ray's
  `WandbLoggerCallback` (see the README for why).
- Run `make lint`, `make typecheck` and `make test` before pushing.

## Reporting issues

Please include the experiment id (`results/<id>/summary.json`), the command that
was run, and the relevant `.wandb` / `report.md` excerpt. Never paste API keys.
