"""Shared helpers: seeding, provenance, deterministic hashing, safe IO.

Everything in here is deliberately dependency-light (no Ray, no W&B) so it can
be unit-tested quickly and imported from both the driver and the trainable.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import random
import re
import socket
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Thread pinning -- MUST run before torch is imported
# ---------------------------------------------------------------------------
# Ray sets ``OMP_NUM_THREADS`` in every trial worker to the trial's CPU
# reservation.  MKL/oneDNN pick their reduction order from that value at import
# time, so a 2-thread worker and a 1-thread driver produce different float32
# results (training amplified it to ~5e-5 over 10 epochs).  Pinning the math
# libraries here, before ``import torch``, keeps every process consistent.
# Override with ``WANDB_RAY_NUM_THREADS`` if you know you want more threads.
DEFAULT_NUM_THREADS = 1
THREAD_ENV_VAR = "WANDB_RAY_NUM_THREADS"
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def requested_num_threads() -> int:
    """Read and validate ``WANDB_RAY_NUM_THREADS``."""
    raw = os.environ.get(THREAD_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_NUM_THREADS
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{THREAD_ENV_VAR} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise RuntimeError(f"{THREAD_ENV_VAR} must be >= 1, got {value}")
    return value


def thread_env_vars() -> dict[str, str]:
    """Env vars to inject into Ray workers via ``runtime_env``."""
    return {name: str(NUM_THREADS) for name in THREAD_ENV_VARS}


NUM_THREADS = requested_num_threads()

# Unconditional (not ``setdefault``): Ray may already have set OMP_NUM_THREADS
# to the trial's CPU reservation, and that is exactly what we must override.
os.environ.update(thread_env_vars())

import numpy as np  # noqa: E402  (import after thread pinning on purpose)
import torch  # noqa: E402
import yaml  # noqa: E402

LOGGER = logging.getLogger("wandb_ray_sweep")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "sweep.yaml"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

# W&B modes we support. "disabled" is intentionally not offered: the spec
# requires every trial to be a logged W&B run.
WANDB_MODES = ("online", "offline")


# ---------------------------------------------------------------------------
# Time / naming
# ---------------------------------------------------------------------------
def utc_now() -> str:
    """ISO-8601 UTC timestamp with second resolution."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def timestamp_slug() -> str:
    """Compact UTC timestamp suitable for experiment ids and directory names."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_experiment_id(name: str, salt: str | None = None) -> str:
    """Build a unique, filesystem-safe experiment id."""
    suffix = salt if salt is not None else os.urandom(2).hex()
    return sanitize_name(f"{name}-{timestamp_slug()}-{suffix}")


def sanitize_name(value: str) -> str:
    """Keep only characters that are safe in W&B names and Windows paths."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-._")
    return cleaned or "experiment"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def configure_logging(level: int | str = logging.INFO) -> None:
    """Configure the project logger once, to stderr."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger("wandb_ray_sweep")
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        root.addHandler(handler)
    root.propagate = False


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def _run_git(args: Sequence[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def git_provenance(cwd: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Return commit SHA, branch and dirty flag; never raises.

    An uncommitted worktree is not an error, but it *is* recorded so a run can
    never silently claim provenance it does not have.
    """
    sha = _run_git(["rev-parse", "HEAD"], cwd)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    status = _run_git(["status", "--porcelain"], cwd)
    return {
        "git_sha": sha or "unknown",
        "git_branch": branch or "unknown",
        "git_dirty": None if status is None else bool(status),
        "project_root": str(cwd),
    }


def env_info() -> dict[str, Any]:
    """Runtime versions and host information, logged with every run."""
    import ray
    import wandb

    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "ray": ray.__version__,
        "wandb": wandb.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_available": torch.cuda.is_available(),
        "torch_num_threads": torch.get_num_threads(),
        "threads_pinned": NUM_THREADS,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "utc": utc_now(),
    }


def dependency_versions() -> dict[str, str]:
    """A tiny, importable snapshot used by tests and reports."""
    import ray
    import wandb

    return {
        "python": sys.version.split()[0],
        "ray": ray.__version__,
        "wandb": wandb.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def seed_everything(seed: int, *, strict: bool = True) -> None:
    """Seed Python/NumPy/Torch and force deterministic CPU kernels.

    The synthetic task uses only dense CPU ops, so a pinned thread count plus
    deterministic algorithms gives bit-for-bit identical metrics for a given
    (config, seed) -- in the Ray worker *and* in the driver replay.  The thread
    count is pinned at import time by this module; the assignments below are
    defensive (they matter if ``torch`` was imported before this module).
    """
    seed = int(seed)
    os.environ.update(thread_env_vars())
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(NUM_THREADS)
    with contextlib.suppress(RuntimeError):
        # Ray workers may have already started inter-op work; thread count is
        # then fixed for the process and that is fine for our CPU-only model.
        torch.set_num_interop_threads(1)
    if strict:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def canonical_json(value: Any) -> str:
    """Canonical JSON string used for hashing (floats preserved exactly)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stable_hash(value: Any, *, digest_size: int = 8) -> int:
    """Stable across processes, machines and Python invocations."""
    digest = hashlib.blake2b(
        canonical_json(value).encode("utf-8"), digest_size=digest_size
    ).digest()
    return int.from_bytes(digest, "big", signed=False)


def derive_trial_seed(
    base_seed: int, search_params: Mapping[str, Any], modulus: int = 2**31 - 1
) -> int:
    """Map a hyperparameter config to a deterministic per-trial seed.

    Deriving the seed from the *config* (not from trial order) means the same
    configuration always produces the same number, independent of how ASHA
    happened to schedule it. This is the cornerstone of the replay guarantee.
    """
    return int((int(base_seed) + stable_hash(dict(search_params)) % modulus) % modulus)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write_json(path: Path | str, payload: Any) -> None:
    """Write JSON atomically (temp file in the same directory + os.replace)."""
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def atomic_write_text(path: Path | str, text: str) -> None:
    """Write UTF-8 text atomically (same directory temp file + os.replace)."""
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_json_if_exists(path: Path | str) -> Any | None:
    path = Path(path)
    if not path.exists():
        return None
    return read_json(path)


def append_jsonl(path: Path | str, payload: Any) -> None:
    """Append one JSON line. Used for scheduler events written by one process."""
    path = Path(path)
    ensure_dir(path.parent)
    line = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_yaml(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return payload


def dump_yaml(path: Path | str, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


# ---------------------------------------------------------------------------
# W&B mode resolution
# ---------------------------------------------------------------------------
def _has_netrc_key() -> bool:
    for name in (".netrc", "_netrc"):
        candidate = Path.home() / name
        try:
            if candidate.exists() and "api.wandb.ai" in candidate.read_text(
                encoding="utf-8", errors="ignore"
            ):
                return True
        except OSError:
            continue
    return False


def resolve_wandb_mode(explicit: str | None = None) -> str:
    """Decide online vs offline without ever prompting for a key.

    Priority: explicit CLI flag > WANDB_MODE env > presence of WANDB_API_KEY /
    ~/.netrc > offline. Offline is a first-class mode: runs are still created
    and synced later with `wandb sync`, they just are not uploaded yet.
    """
    if explicit:
        mode = explicit.lower()
        if mode not in WANDB_MODES:
            raise ValueError(f"WANDB mode must be one of {WANDB_MODES}, got {mode!r}")
        return mode
    env_mode = os.environ.get("WANDB_MODE", "").lower()
    if env_mode in WANDB_MODES:
        return env_mode
    if os.environ.get("WANDB_API_KEY") or _has_netrc_key():
        return "online"
    return "offline"


def configure_wandb_env(mode: str, wandb_dir: Path | str) -> None:
    """Set W&B env vars *before* Ray workers are spawned."""
    ensure_dir(wandb_dir)
    os.environ["WANDB_MODE"] = mode
    os.environ["WANDB_DIR"] = str(Path(wandb_dir).resolve())
    os.environ.setdefault("WANDB_SILENT", "true")
    os.environ.setdefault("WANDB_CONSOLE", "off")
    if mode == "offline":
        # W&B 0.18.x defaults to the wandb-core Go service, whose subprocess is
        # killed before it flushes when Ray tears down a trial actor.  The
        # in-process backend writes the .wandb file synchronously, which is
        # what makes offline runs and tests reliable (and avoids the blocked
        # wandb-core binary on Windows).
        os.environ["WANDB__DISABLE_SERVICE"] = "true"
        # Without this, serialising a `wandb.Table` calls the W&B server to ask
        # for its max CLI version even in offline mode.  That defeats offline
        # runs (and fails without credentials); disabling offline artifact
        # client IDs keeps table + artifact serialisation local.
        os.environ["WANDB_ALLOW_OFFLINE_ARTIFACTS"] = "false"


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts for markdown tables."""
    flat: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            flat.update(flatten(item, name))
        else:
            flat[name] = item
    return flat


def format_float(value: Any, digits: int = 6) -> str:
    """Human-friendly scientific notation for tables."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == 0:
        return "0"
    if abs(number) < 1e-3 or abs(number) >= 1e4:
        return f"{number:.{digits}e}"
    return f"{number:.{digits}f}"
