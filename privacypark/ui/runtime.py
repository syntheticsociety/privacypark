"""Runtime data shown in the Textual UI."""

from __future__ import annotations

import time

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import RLock
from typing import Literal

from rich.console import Group
from rich.table import Table
from rich.text import Text

from privacypark.utils.resources import ResourceAllocation, ResourceSnapshot


ProcessStatus = Literal["queued", "launching", "running", "succeeded", "failed"]


@dataclass(slots=True)
class ProcessRecord:
    """State for one generator process."""

    run_id: str
    generator_name: str
    repetition: int
    sample_name: str
    status: ProcessStatus = "queued"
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
        "succeeded": "bright_green",
        "failed": "red",
    }[status]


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


Row = list[Text]

RESOURCE_COLUMNS = ("Resource", "Used", "Generator", "Sample", "Share", "Elapsed")


def _table(columns: tuple[str, ...], *sections: list[Row]) -> Table:
    """Render one table under a single header, ruling off each section; empty ones are left out."""
    table = Table(*columns, expand=True, show_edge=False)
    for rows in filter(None, sections):
        if table.rows:
            table.add_section()
        for row in rows:
            table.add_row(*row)
    return table


def _resources_by_job(snapshot: RuntimeSnapshot) -> dict[str, ResourceAllocation]:
    return {resources.run_id: resources for resources in snapshot.resources.assigned}


def _process_rows(snapshot: RuntimeSnapshot, *, limit: int = 200) -> list[Row]:
    resources_by_job = _resources_by_job(snapshot)
    processes = sorted(
        snapshot.processes,
        key=lambda record: (
            record.status not in {"running", "launching", "queued"},
            -(record.started_at or record.resources_ready_at or record.queued_at),
            record.generator_name,
        ),
    )
    rows: list[Row] = []
    for record in processes[:limit]:
        resources = resources_by_job.get(record.run_id)
        cpu_slots = () if resources is None else resources.cpu_slots
        gpu_id = None if resources is None else resources.gpu_id
        rows.append(
            [
                Text(record.status.upper(), style=_status_style(record.status)),
                Text(record.generator_name),
                Text(record.sample_name),
                Text(str(record.repetition)),
                Text(str(record.process_id) if record.process_id is not None else "-"),
                Text(f"GPU{gpu_id}" if gpu_id is not None else "-"),
                Text(",".join(map(str, cpu_slots)) if cpu_slots else "-"),
                Text(format_elapsed(record.runtime_seconds(snapshot.now))),
            ]
        )
    return rows


def render_runtime(snapshot: RuntimeSnapshot) -> Group:
    active = sum(record.status in {"running", "launching"} for record in snapshot.processes)
    waiting = sum(record.status == "queued" for record in snapshot.processes)
    total = active + waiting + snapshot.succeeded_total + snapshot.failed_total
    summary = Text(f"active={active}  waiting={waiting}  failed={snapshot.failed_total}  total={total}", style="dim")
    return Group(
        summary,
        _table(
            ("Status", "Generator", "Sample", "Repetition", "Process ID", "GPU", "CPUs", "Elapsed"),
            _process_rows(snapshot),
        ),
    )


def _usage(used: float) -> Text:
    return Text(f"{used:.2f}/1.00")


def _free_row(resource: str, used: float = 0.0) -> Row:
    return [Text(resource), _usage(used), Text("free", style="dim"), Text("-"), Text("-"), Text("--")]


def _gpu_rows(snapshot: RuntimeSnapshot) -> list[Row]:
    resources = snapshot.resources
    processes = {record.run_id: record for record in snapshot.processes}
    rows: list[Row] = []
    for gpu_id, used in enumerate(resources.gpu_usage):
        resource = f"GPU {gpu_id}"
        assignments = [item for item in resources.assigned if item.gpu_id == gpu_id]
        if not assignments:
            rows.append(_free_row(resource, used))
        for index, assigned in enumerate(assignments):
            process = processes.get(assigned.run_id)
            elapsed = snapshot.now - assigned.assigned_at if process is None else process.runtime_seconds(snapshot.now)
            rows.append(
                [
                    Text(resource if index == 0 else ""),
                    _usage(used) if index == 0 else Text(""),
                    Text(process.generator_name if process is not None else assigned.run_id),
                    Text(process.sample_name if process is not None else "-"),
                    Text(f"{assigned.gpu_count:.2f}"),
                    Text(format_elapsed(elapsed)),
                ]
            )
    return rows


def _cpu_rows(snapshot: RuntimeSnapshot) -> list[Row]:
    processes = {record.run_id: record for record in snapshot.processes}
    resources_by_job = _resources_by_job(snapshot)
    rows: list[Row] = []
    for slot, run_id in enumerate(snapshot.resources.cpu_slots):
        resource = f"CPU {slot}"
        if run_id is None:
            rows.append(_free_row(resource))
            continue
        process = processes.get(run_id)
        assigned = resources_by_job.get(run_id)
        elapsed = None if assigned is None else snapshot.now - assigned.assigned_at
        rows.append(
            [
                Text(resource),
                _usage(1.0),
                Text(process.generator_name if process is not None else run_id),
                Text(process.sample_name if process is not None else "-"),
                Text("1.00"),
                Text(format_elapsed(process.runtime_seconds(snapshot.now) if process is not None else elapsed)),
            ]
        )
    return rows


def render_resources(snapshot: RuntimeSnapshot) -> Group:
    resources = snapshot.resources
    used_cpu = sum(run_id is not None for run_id in resources.cpu_slots)
    return Group(
        Text(
            f"active={len(resources.assigned)}  GPUs={len(resources.gpu_usage)}  "
            f"CPU slots in use={used_cpu}/{len(resources.cpu_slots)}",
            style="dim",
        ),
        _table(RESOURCE_COLUMNS, _gpu_rows(snapshot), _cpu_rows(snapshot)),
    )


def _queue_rows(snapshot: RuntimeSnapshot) -> list[Row]:
    processes = {record.run_id: record for record in snapshot.processes}
    rows: list[Row] = []
    for position, request in enumerate(snapshot.resources.queue, start=1):
        process = processes.get(request.run_id)
        rows.append(
            [
                Text(str(position)),
                Text(process.generator_name if process is not None else request.run_id),
                Text(process.sample_name if process is not None else "-"),
                Text(str(process.repetition) if process is not None else "-"),
                Text(f"{request.gpu_count:.2f}"),
                Text(str(request.cpu_count)),
                Text(format_elapsed(snapshot.now - request.queued_at), style="yellow"),
            ]
        )
    return rows


def render_queue(snapshot: RuntimeSnapshot) -> Group:
    return Group(
        Text(f"waiting={len(snapshot.resources.queue)}", style="dim"),
        _table(
            ("Order", "Generator", "Sample", "Repetition", "GPUs", "CPUs", "Waiting"),
            _queue_rows(snapshot),
        ),
    )
