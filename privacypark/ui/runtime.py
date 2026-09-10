"""Runtime data shown in the Textual UI."""

from __future__ import annotations

import time

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import RLock
from typing import TYPE_CHECKING, Literal, NamedTuple

from rich.text import Text

from privacypark.utils.resources import ResourceSnapshot


if TYPE_CHECKING:
    from privacypark.utils.resources import ResourceAllocation


ProcessStatus = Literal["queued", "launching", "running", "restarting", "succeeded", "failed"]
ACTIVE_STATUSES = {"launching", "running", "restarting"}


@dataclass(slots=True)
class ProcessRecord:
    """State for one generator process."""

    run_id: str
    generator_name: str
    repetition: int
    sample_name: str
    status: ProcessStatus = "queued"
    attempt: int = 1
    queued_at: float = field(default_factory=time.monotonic)
    resources_ready_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    process_id: int | None = None
    return_code: int | None = None
    error: str | None = None

    def runtime_seconds(self, now: float | None = None) -> float | None:
        start = self.started_at or self.resources_ready_at
        if start is None:
            return None
        finish = self.finished_at if self.finished_at is not None else (time.monotonic() if now is None else now)
        return max(0.0, finish - start)


@dataclass(slots=True, frozen=True)
class RuntimeSnapshot:
    """Data for one UI refresh."""

    now: float
    processes: tuple[ProcessRecord, ...]
    resources: ResourceSnapshot
    succeeded_total: int = 0
    failed_total: int = 0


def format_elapsed(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    if seconds < 60:
        return f"{seconds:4.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes:02d}:{sec:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def _status_style(status: ProcessStatus) -> str:
    return {
        "queued": "yellow",
        "launching": "cyan",
        "running": "green",
        "restarting": "magenta",
        "succeeded": "bright_green",
        "failed": "red",
    }[status]


def _status_label(record: ProcessRecord) -> str:
    label = record.status.upper()
    return label if record.attempt == 1 else f"{label} (attempt {record.attempt})"


class InactiveMonitor:
    """Accept lifecycle notifications without retaining state when UI is disabled."""

    def set_resource_source(self, get_resources: Callable[[], ResourceSnapshot]) -> None:
        pass

    def register_process(self, *, run_id: str, generator_name: str, repetition: int, sample_name: str) -> None:
        pass

    def mark_resources_ready(self, *, run_id: str) -> None:
        pass

    def mark_process_started(self, *, run_id: str, process_id: int | None) -> None:
        pass

    def mark_process_restarting(self, *, run_id: str, attempt: int) -> None:
        pass

    def mark_process_finished(self, *, run_id: str, return_code: int) -> None:
        pass

    def mark_process_failed(self, *, run_id: str, error: str, return_code: int | None = None) -> None:
        pass


INACTIVE_MONITOR = InactiveMonitor()


class RuntimeMonitor:
    """Store process state for the UI."""

    MAX_FINISHED = 200  # Finished records kept for display; older ones are pruned but stay in the totals

    def __init__(self) -> None:
        self._lock = RLock()
        self._processes: dict[str, ProcessRecord] = {}
        self._succeeded_total = 0
        self._failed_total = 0
        self._get_resources: Callable[[], ResourceSnapshot] = lambda: ResourceSnapshot((), (), (), ())

    def set_resource_source(self, get_resources: Callable[[], ResourceSnapshot]) -> None:
        with self._lock:
            self._get_resources = get_resources

    def register_process(
        self,
        *,
        run_id: str,
        generator_name: str,
        repetition: int,
        sample_name: str,
    ) -> None:
        with self._lock:
            self._processes[run_id] = ProcessRecord(
                run_id=run_id,
                generator_name=generator_name,
                repetition=repetition,
                sample_name=sample_name,
            )

    def mark_resources_ready(self, *, run_id: str) -> None:
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = "launching"
            record.resources_ready_at = time.monotonic()

    def mark_process_started(self, *, run_id: str, process_id: int | None) -> None:
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = "running"
            record.started_at = time.monotonic()
            record.process_id = process_id

    def mark_process_restarting(self, *, run_id: str, attempt: int) -> None:
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = "restarting"
            record.attempt = attempt
            record.resources_ready_at = time.monotonic()
            record.started_at = None
            record.process_id = None

    def mark_process_finished(self, *, run_id: str, return_code: int) -> None:
        self._finish_process(run_id=run_id, status="succeeded", return_code=return_code)

    def mark_process_failed(self, *, run_id: str, error: str, return_code: int | None = None) -> None:
        self._finish_process(run_id=run_id, status="failed", return_code=return_code, error=error)

    def _finish_process(
        self,
        *,
        run_id: str,
        status: ProcessStatus,
        return_code: int | None = None,
        error: str | None = None,
    ) -> None:
        finished_at = time.monotonic()
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = status
            record.return_code = return_code
            record.error = error
            record.finished_at = finished_at
            if status == "failed":
                self._failed_total += 1
            else:
                self._succeeded_total += 1
            self._prune_finished()

    def _prune_finished(self) -> None:
        excess = sum(record.finished_at is not None for record in self._processes.values()) - self.MAX_FINISHED
        if excess <= 0:
            return
        finished = sorted(
            (record for record in self._processes.values() if record.finished_at is not None),
            key=lambda record: record.finished_at or 0.0,
        )
        for record in finished[:excess]:
            del self._processes[record.run_id]

    def snapshot(self) -> RuntimeSnapshot:
        with self._lock:
            processes = tuple(replace(record) for record in self._processes.values())
            succeeded_total = self._succeeded_total
            failed_total = self._failed_total
            get_resources = self._get_resources
        resources = get_resources()
        return RuntimeSnapshot(
            now=time.monotonic(),
            processes=processes,
            resources=resources,
            succeeded_total=succeeded_total,
            failed_total=failed_total,
        )


Cell = str | Text
Row = tuple[str, list[Cell]]  # a key that identifies the row across refreshes, and its cells


class View(NamedTuple):
    summary: str
    rows: list[Row]


RUNTIME_COLUMNS = ("Status", "Generator", "Sample", "Repetition", "Process ID", "GPU", "CPUs", "Elapsed")
RESOURCE_COLUMNS = ("Resource", "Used", "Generator", "Sample", "Share", "Elapsed")
QUEUE_COLUMNS = ("Order", "Generator", "Sample", "Repetition", "GPUs", "CPUs", "Waiting")


def _resources_by_job(snapshot: RuntimeSnapshot) -> dict[str, ResourceAllocation]:
    return {resources.run_id: resources for resources in snapshot.resources.assigned}


def runtime_view(snapshot: RuntimeSnapshot) -> View:
    resources_by_job = _resources_by_job(snapshot)
    processes = sorted(
        snapshot.processes,
        key=lambda record: (
            record.status not in ACTIVE_STATUSES and record.status != "queued",
            -(record.started_at or record.resources_ready_at or record.queued_at),
            record.generator_name,
        ),
    )
    rows: list[Row] = []
    for record in processes[: RuntimeMonitor.MAX_FINISHED]:
        resources = resources_by_job.get(record.run_id)
        cpu_slots = () if resources is None else resources.cpu_slots
        gpu_id = None if resources is None else resources.gpu_id
        rows.append(
            (
                record.run_id,
                [
                    Text(_status_label(record), style=_status_style(record.status)),
                    record.generator_name,
                    record.sample_name,
                    str(record.repetition),
                    str(record.process_id) if record.process_id is not None else "-",
                    f"GPU{gpu_id}" if gpu_id is not None else "-",
                    ",".join(map(str, cpu_slots)) if cpu_slots else "-",
                    format_elapsed(record.runtime_seconds(snapshot.now)),
                ],
            )
        )
    active = sum(record.status in ACTIVE_STATUSES for record in snapshot.processes)
    waiting = sum(record.status == "queued" for record in snapshot.processes)
    total = active + waiting + snapshot.succeeded_total + snapshot.failed_total
    return View(f"active={active}  waiting={waiting}  failed={snapshot.failed_total}  total={total}", rows)


def _usage(used: float) -> str:
    return f"{used:.2f}/1.00"


def _idle_row(resource: str, used: float = 0.0) -> Row:
    return (resource, [resource, _usage(used), Text("idle", style="dim"), "-", "-", "--"])


def resource_view(snapshot: RuntimeSnapshot) -> View:
    resources = snapshot.resources
    processes = {record.run_id: record for record in snapshot.processes}
    resources_by_job = _resources_by_job(snapshot)

    def row(key: str, resource: str, used: float | None, run_id: str, share: float) -> Row:
        process = processes.get(run_id)
        assigned = resources_by_job.get(run_id)
        if process is not None:
            elapsed = process.runtime_seconds(snapshot.now)
        else:
            elapsed = None if assigned is None else snapshot.now - assigned.assigned_at
        return (
            key,
            [
                resource,
                "" if used is None else _usage(used),
                run_id if process is None else process.generator_name,
                "-" if process is None else process.sample_name,
                f"{share:.2f}",
                format_elapsed(elapsed),
            ],
        )

    rows: list[Row] = []
    for gpu_id, used in enumerate(resources.gpu_usage):
        resource = f"GPU {gpu_id}"
        assignments = [item for item in resources.assigned if item.gpu_id == gpu_id]
        if not assignments:
            rows.append(_idle_row(resource, used))
        for index, assigned in enumerate(assignments):
            first = index == 0
            key = f"{resource} {assigned.run_id}"
            rows.append(
                row(key, resource if first else "", used if first else None, assigned.run_id, assigned.gpu_count)
            )
    for slot, run_id in enumerate(resources.cpu_slots):
        resource = f"CPU {slot}"
        rows.append(_idle_row(resource) if run_id is None else row(resource, resource, 1.0, run_id, 1.0))
    free_cpu_slots = sum(run_id is None for run_id in resources.cpu_slots)
    reserved_cpu_in_use = sum(
        len(assignment.cpu_slots) for assignment in resources.assigned if assignment.gpu_id is not None
    )
    reserved_cpu_free = min(free_cpu_slots, max(0, resources.reserved_cpu_count - reserved_cpu_in_use))
    free_cpu = free_cpu_slots - reserved_cpu_free
    summary = f"active={len(resources.assigned)}  GPUs={len(resources.gpu_usage)}  CPU slots free={free_cpu}/{len(resources.cpu_slots)} (reserved={resources.reserved_cpu_count})"
    return View(summary, rows)


def queue_view(snapshot: RuntimeSnapshot) -> View:
    processes = {record.run_id: record for record in snapshot.processes}
    rows: list[Row] = []
    for position, request in enumerate(snapshot.resources.queue, start=1):
        process = processes.get(request.run_id)
        rows.append(
            (
                request.run_id,
                [
                    str(position),
                    process.generator_name if process is not None else request.run_id,
                    process.sample_name if process is not None else "-",
                    str(process.repetition) if process is not None else "-",
                    f"{request.gpu_count:.2f}",
                    str(request.cpu_count),
                    Text(format_elapsed(snapshot.now - request.queued_at), style="yellow"),
                ],
            )
        )
    return View(f"waiting={len(snapshot.resources.queue)}", rows)
