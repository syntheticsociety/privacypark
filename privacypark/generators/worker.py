"""Subprocess worker for generator execution."""
# ruff: noqa: E402 -- the libstdc++ preload has to run before any imports that might load it

from __future__ import annotations

from privacypark._libstdcxx import preload_env_libstdcxx


preload_env_libstdcxx()

import json
import logging
import os
import sys
import threading
import time

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from privacypark import utils
from privacypark.generators.columns import ensure_numpy_dtypes, ensure_parquet_dtypes
from privacypark.generators.profiling import WORKER_TIMINGS_NAME, WorkerTimings, max_rss_mb, phase
from privacypark.generators.registry import GeneratorRegistry
from privacypark.utils.random import seed_random


@dataclass(frozen=True)
class WorkerParams:
    """Everything the orchestrator hands to a generator worker process."""

    model: str
    input: str
    output: str
    seed: int | None = None
    strict: bool = False
    count: int | None = None
    model_params: dict[str, Any] = field(default_factory=dict)
    fit_params: dict[str, Any] = field(default_factory=dict)
    gen_params: dict[str, Any] = field(default_factory=dict)
    bounds: dict[str, dict[str, Any]] | None = None
    domain: dict[str, int] | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> WorkerParams:
        return cls(**json.loads(text))


WORKER_LOG_PREFIX = "privacypark-worker:"
#: Environment variable holding the orchestrator's pid
PARENT_PID_ENV = "PRIVACYPARK_PARENT_PID"


def _exit_with_parent(interval: float = 5.0) -> None:
    """
    Exit with the orchestrator, to avoid ghost workers after a SIGKILL.

    Because we run pixi between orchestrator and worker, we have to pass the orchestrator's pid to
    the worker. Check every few seconds that the orchestrator is still alive, and exit if not.
    """
    pid = int(os.environ.get(PARENT_PID_ENV, "0"))
    if pid <= 0:
        return

    def watch() -> None:
        while True:
            time.sleep(interval)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


class MarkedRecordFormatter(logging.Formatter):
    """Serialize a log record to a JSON line for the orchestrator to re-emit."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "name": record.name,
            "levelno": record.levelno,
            "levelname": record.levelname,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_text"] = self.formatException(record.exc_info)
        return f"{WORKER_LOG_PREFIX} {json.dumps(payload)}"


def _mark_warnings_on_stderr() -> None:
    """Output a worker's own logs to stderr for the orchestrator."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)
    handler.setFormatter(MarkedRecordFormatter())
    logging.getLogger("privacypark").addHandler(handler)


def main(params_path: Path) -> None:
    params = WorkerParams.from_json(params_path.read_text(encoding="utf-8"))
    _exit_with_parent()

    timings = WorkerTimings()
    timings_path = Path(params.output).with_name(WORKER_TIMINGS_NAME)
    timings.write(timings_path)  # the start time must survive a later SIGKILL (timeout, OOM)
    try:
        _generate(params, timings, timings_path)
    except BaseException as exc:
        timings.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        timings.max_rss_mb = max_rss_mb()
        timings.write(timings_path)


def _cap_torch_gpu_memory() -> None:
    """Limit torch to a given share of GPU memory."""
    fraction = os.environ.get("PRIVACYPARK_GPU_MEMORY_FRACTION")
    if not fraction:
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(fraction))


def _generate(params: WorkerParams, timings: WorkerTimings, timings_path: Path) -> None:
    provider_config, model_name = GeneratorRegistry.resolve_provider(params.model)
    actor_class = provider_config.actor
    _cap_torch_gpu_memory()

    # Set the random seed for reproducibility
    utils.random.RANDOM_SEED = params.seed
    utils.random.STRICT_DETERMINISM = params.strict
    seed_random(params.seed, strict=params.strict)

    input_df = pd.read_parquet(params.input)
    input_df = ensure_numpy_dtypes(input_df)
    actor = actor_class(
        model_name,
        model_params=params.model_params,
        fit_params=params.fit_params,
        gen_params=params.gen_params,
        seed=params.seed,
    )
    actor.phase_timings = timings.phases  # fit_and_generate records its fit/generate phases here
    actor.run_metadata = timings.metadata

    with phase(timings.phases, "import"):
        actor._load_models()  # noqa: SLF001 -- warmup the actor to measure fit/generate phases accurately
    timings.write(timings_path)

    if params.bounds is not None:
        actor.set_bounds(params.bounds)  # type: ignore[attr-defined]
    if params.domain is not None:
        actor.set_domain(params.domain)  # type: ignore[attr-defined]

    synth_df = actor.fit_and_generate(input_df, count=params.count, _random_seed=params.seed)
    ensure_parquet_dtypes(synth_df).to_parquet(params.output, index=False)


if __name__ == "__main__":
    _mark_warnings_on_stderr()
    main(Path(sys.argv[1]))
