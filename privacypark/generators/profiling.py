"""Calculate timings for a generation run, for all phases (startup, fit, generation, etc.)."""

from __future__ import annotations

import json
import resource
import time

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator


#: File the worker writes next to its output parquet, merged into the profile by the orchestrator
WORKER_TIMINGS_NAME = "timings.json"


@contextmanager
def phase(phases: dict[str, float], name: str) -> Iterator[None]:
    """Record a phase's wall-clock duration under ``name``, keeping what elapsed when it raises."""
    start = time.perf_counter()
    try:
        yield
    finally:
        phases[name] = round(time.perf_counter() - start, 3)


def max_rss_mb() -> float:
    """Peak resident memory of this process, in MiB."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def free_host_memory_mb() -> int | None:
    """Return available host memory in MiB, and None if /proc/meminfo is missing or unreadable (non-Linux hosts)."""
    try:
        with Path("/proc/meminfo").open(encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


@dataclass
class WorkerTimings:
    """The worker's own account of a run: what happened inside the pixi environment."""

    started_at: float = field(default_factory=time.time)  # wall clock, comparable across processes
    phases: dict[str, float] = field(default_factory=dict)
    max_rss_mb: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)  # actor-reported values, e.g. an effective delta

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> WorkerTimings | None:
        """Return the timings a worker left behind, or None when it was killed before writing any."""
        try:
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None


@dataclass
class RunProfile:
    """Record of timings for one generator run."""

    run_id: str
    generator: str
    model: str
    repetition: int
    sample: str
    status: str = "running"
    outcome: str | None = None  # success | timeout | killed | abort | error | cancelled
    attempt: int = 1
    seed: int | None = None
    pixi_env: str | None = None
    num_gpus: float = 0.0
    num_cpus: float = 0.0
    gpu_id: int | None = None
    cuda_visible_devices: str | None = None
    threads: int | None = None
    process_id: int | None = None
    return_code: int | None = None
    error: str | None = None
    max_rss_mb: float | None = None
    phases: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def merge_worker(self, timings: WorkerTimings, *, spawned_at: float | None) -> None:
        """Merge additional timings from the orchestrator."""
        if spawned_at is not None:
            self.phases["startup"] = round(timings.started_at - spawned_at, 3)
        self.phases.update(timings.phases)
        self.max_rss_mb = timings.max_rss_mb
        self.metadata.update(timings.metadata)

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
