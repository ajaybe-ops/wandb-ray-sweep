# =============================================================================
# wandb-ray-sweep
#
#   make install    install the pinned environment
#   make sweep      run the full sweep (20 trials, 10 epochs) and write a report
#   make report     regenerate report.md for the newest experiment
#   make test       unit tests + 2-trial Ray Tune smoke test
#   make lint       ruff + black --check
#   make typecheck  mypy
#   make smoke      only the end-to-end 2-trial smoke test
#
# Override anything from the command line, e.g.:
#   make sweep NUM_SAMPLES=8 EPOCHS=4 PROJECT=my-sweep ENTITY=my-team
# =============================================================================

PYTHON      ?= python
PYTEST      ?= $(PYTHON) -m pytest
BLACK       ?= $(PYTHON) -m black
RUFF        ?= ruff
MYPY        ?= $(PYTHON) -m mypy

PROJECT     ?= wandb-ray-sweep
ENTITY      ?=
NUM_SAMPLES ?= 20
EPOCHS      ?= 10
MODE        ?= auto
RESULTS_DIR ?= results
EXTRA       ?=

ENTITY_ARG  := $(if $(ENTITY),--entity $(ENTITY),)
EXTRA_ARGS  := $(if $(EXTRA),$(EXTRA),)

.PHONY: install sweep report test smoke lint format typecheck check clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

sweep:
	$(PYTHON) src/sweep.py \
		--num-samples $(NUM_SAMPLES) \
		--epochs $(EPOCHS) \
		--project $(PROJECT) \
		--mode $(MODE) \
		--results-dir $(RESULTS_DIR) \
		$(ENTITY_ARG) $(EXTRA_ARGS)

report:
	$(PYTHON) src/report.py --latest --results-dir $(RESULTS_DIR)

test:
	$(PYTEST) tests

smoke:
	$(PYTEST) tests/test_smoke.py -q -s

lint:
	$(RUFF) check src tests
	$(BLACK) --check src tests

format:
	$(BLACK) src tests
	$(RUFF) check --fix src tests

typecheck:
	$(MYPY) src

check: lint typecheck test

clean:
	$(PYTHON) -c "import pathlib, shutil; \
[shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; \
shutil.rmtree('.pytest_cache', ignore_errors=True); \
shutil.rmtree('.mypy_cache', ignore_errors=True); \
shutil.rmtree('.ruff_cache', ignore_errors=True)"
