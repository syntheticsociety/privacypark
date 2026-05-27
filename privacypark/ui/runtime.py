"""Structured runtime telemetry for the Textual UI."""

from __future__ import annotations

import logging
import time

from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import RLock
from typing import Literal

from rich.text import Text


ProcessStatus = Literal["queued", "launching", "running", "succeeded", "failed", "timed_out"]
LogSelection = tuple[str, str]


@dataclass(slots=True, frozen=True)
class ProcessLogEntry:
    """One structured log line emitted by a generator subprocess."""

    wall_time: float
    stream: str
    text: str


@dataclass(slots=True, frozen=True)
class AppLogEntry:
    """One structured application log line."""

    wall_time: float
    logger_name: str
    level: str
    message: str


@dataclass(slots=True)
class ProcessRecord:
    """Mutable runtime state for one generator subprocess."""

    run_id: str
    module_name: str
    group_name: str
    provider_model: str
    rep: int
    sample_name: str
    requested_gpus: float
    requested_cpus: int
    status: ProcessStatus = "queued"
    queued_at: float = field(default_factory=time.monotonic)
    resources_acquired_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    pid: int | None = None
    gpu_id: int | None = None
    cpu_slots: tuple[int, ...] = ()
    returncode: int | None = None
    error: str | None = None
    command: tuple[str, ...] = ()
    logs: list[ProcessLogEntry] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        return f"{self.sample_name} (rep {self.rep})"

    def runtime_seconds(self, now: float | None = None) -> float | None:
        start = self.started_at or self.resources_acquired_at
        if start is None:
            return None
        finish = self.finished_at if self.finished_at is not None else (time.monotonic() if now is None else now)
        return max(0.0, finish - start)


@dataclass(slots=True, frozen=True)
class ResourceAllocation:
    """Current resource assignment for one running subprocess."""

    run_id: str
    label: str
    requested_gpus: float
    cpu_slots: tuple[int, ...]
    acquired_at: float


@dataclass(slots=True, frozen=True)
class RuntimeSnapshot:
    """Immutable runtime snapshot consumed by the UI."""

    captured_at: float
    processes: tuple[ProcessRecord, ...]
    app_logs: tuple[AppLogEntry, ...]
    gpu_allocations: dict[int, tuple[ResourceAllocation, ...]]
    cpu_slots: tuple[str | None, ...]
    total_gpus: int
    total_cpu_slots: int


def format_elapsed(seconds: float | None) -> str:
    """Render a compact duration."""
    if seconds is None:
        return "--"
    if seconds < 60:
        return f"{seconds:4.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes:02d}:{sec:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def _format_wall_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).strftime("%H:%M:%S")


def _status_style(status: ProcessStatus) -> str:
    return {
        "queued": "yellow",
        "launching": "cyan",
        "running": "green",
        "succeeded": "bright_green",
        "failed": "red",
        "timed_out": "bold red",
    }[status]


def _clone_process(record: ProcessRecord) -> ProcessRecord:
    return ProcessRecord(
        run_id=record.run_id,
        module_name=record.module_name,
        group_name=record.group_name,
        provider_model=record.provider_model,
        rep=record.rep,
        sample_name=record.sample_name,
        requested_gpus=record.requested_gpus,
        requested_cpus=record.requested_cpus,
        status=record.status,
        queued_at=record.queued_at,
        resources_acquired_at=record.resources_acquired_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
        pid=record.pid,
        gpu_id=record.gpu_id,
        cpu_slots=tuple(record.cpu_slots),
        returncode=record.returncode,
        error=record.error,
        command=tuple(record.command),
        logs=list(record.logs),
    )


class RuntimeMonitor:
    """Thread-safe store for runtime state consumed by the Textual UI."""

    def __init__(self, *, max_process_logs: int = 2_000, max_app_logs: int = 2_000) -> None:
        self._lock = RLock()
        self._max_process_logs = max_process_logs
        self._processes: dict[str, ProcessRecord] = {}
        self._app_logs: deque[AppLogEntry] = deque(maxlen=max_app_logs)
        self._gpu_allocations: dict[int, list[ResourceAllocation]] = {}
        self._cpu_slots: list[str | None] = []
        self._total_gpus = 0
        self._total_cpu_slots = 0

    def configure_resources(self, *, total_gpus: int, total_cpu_slots: int) -> None:
        """Set the cluster capacity shown in the UI."""
        with self._lock:
            self._total_gpus = max(0, total_gpus)
            self._total_cpu_slots = max(0, total_cpu_slots)
            self._gpu_allocations = {gpu_id: [] for gpu_id in range(self._total_gpus)}
            self._cpu_slots = [None] * self._total_cpu_slots

    def register_process(
        self,
        *,
        run_id: str,
        module_name: str,
        group_name: str,
        provider_model: str,
        rep: int,
        sample_name: str,
        requested_gpus: float,
        requested_cpus: int,
        command: list[str] | tuple[str, ...],
    ) -> None:
        """Create or refresh a process record before it starts."""
        with self._lock:
            self._processes[run_id] = ProcessRecord(
                run_id=run_id,
                module_name=module_name,
                group_name=group_name,
                provider_model=provider_model,
                rep=rep,
                sample_name=sample_name,
                requested_gpus=requested_gpus,
                requested_cpus=requested_cpus,
                command=tuple(command),
            )

    def mark_resources_acquired(self, *, run_id: str, gpu_id: int | None, cpu_slots: tuple[int, ...]) -> None:
        """Mark that a process now owns CPU/GPU resources."""
        acquired_at = time.monotonic()
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = "launching"
            record.resources_acquired_at = acquired_at
            record.gpu_id = gpu_id
            record.cpu_slots = cpu_slots
            if gpu_id is not None:
                allocation = ResourceAllocation(
                    run_id=run_id,
                    label=record.display_name,
                    requested_gpus=record.requested_gpus,
                    cpu_slots=cpu_slots,
                    acquired_at=acquired_at,
                )
                self._gpu_allocations.setdefault(gpu_id, []).append(allocation)
            for slot in cpu_slots:
                if 0 <= slot < len(self._cpu_slots):
                    self._cpu_slots[slot] = run_id

    def mark_process_started(self, *, run_id: str, pid: int | None) -> None:
        """Mark a process as running."""
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = "running"
            record.started_at = time.monotonic()
            record.pid = pid

    def append_process_log(self, *, run_id: str, stream: str, line: str) -> None:
        """Add one streamed subprocess log line."""
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.logs.append(ProcessLogEntry(wall_time=time.time(), stream=stream, text=line.rstrip()))
            if len(record.logs) > self._max_process_logs:
                del record.logs[: len(record.logs) - self._max_process_logs]

    def append_app_log(self, *, logger_name: str, level: str, message: str) -> None:
        """Add one application log entry."""
        with self._lock:
            self._app_logs.append(
                AppLogEntry(
                    wall_time=time.time(),
                    logger_name=logger_name,
                    level=level,
                    message=message.rstrip(),
                )
            )

    def mark_process_finished(self, *, run_id: str, returncode: int) -> None:
        """Mark a process as completed successfully."""
        self._mark_process_terminal(run_id=run_id, status="succeeded", returncode=returncode)

    def mark_process_failed(self, *, run_id: str, error: str, returncode: int | None = None) -> None:
        """Mark a process as failed."""
        self._mark_process_terminal(run_id=run_id, status="failed", returncode=returncode, error=error)

    def mark_process_timed_out(self, *, run_id: str, error: str) -> None:
        """Mark a process as timed out."""
        self._mark_process_terminal(run_id=run_id, status="timed_out", error=error)

    def _mark_process_terminal(
        self,
        *,
        run_id: str,
        status: ProcessStatus,
        returncode: int | None = None,
        error: str | None = None,
    ) -> None:
        finished_at = time.monotonic()
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            record.status = status
            record.returncode = returncode
            record.error = error
            record.finished_at = finished_at

    def release_resources(self, *, run_id: str) -> None:
        """Clear the resource assignment for a process."""
        with self._lock:
            record = self._processes.get(run_id)
            if record is None:
                return
            if record.gpu_id is not None:
                allocations = self._gpu_allocations.setdefault(record.gpu_id, [])
                self._gpu_allocations[record.gpu_id] = [
                    allocation for allocation in allocations if allocation.run_id != run_id
                ]
            for slot, owner in enumerate(self._cpu_slots):
                if owner == run_id:
                    self._cpu_slots[slot] = None

    def snapshot(self) -> RuntimeSnapshot:
        """Capture the current runtime state."""
        with self._lock:
            return RuntimeSnapshot(
                captured_at=time.monotonic(),
                processes=tuple(_clone_process(record) for record in self._processes.values()),
                app_logs=tuple(self._app_logs),
                gpu_allocations={
                    gpu_id: tuple(allocation for allocation in allocations)
                    for gpu_id, allocations in self._gpu_allocations.items()
                },
                cpu_slots=tuple(self._cpu_slots),
                total_gpus=self._total_gpus,
                total_cpu_slots=self._total_cpu_slots,
            )


class MonitorLogHandler(logging.Handler):
    """Logging handler that mirrors application logs into a RuntimeMonitor."""

    def __init__(self, monitor: RuntimeMonitor) -> None:
        super().__init__()
        self._monitor = monitor

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("privacypark.process"):
            return
        message = self.format(record)
        self._monitor.append_app_log(logger_name=record.name, level=record.levelname, message=message)


# Column headers for the three monitor-backed DataTables.
RUNTIME_COLUMNS = ("Status", "Model", "Sample", "Rep", "PID", "GPU", "CPUs", "Runtime")
GPU_COLUMNS = ("GPU", "Committed", "Model", "Sample", "Req GPU", "Runtime")
CPU_COLUMNS = ("Slot", "Model", "Sample", "Runtime")
QUEUE_COLUMNS = ("Model", "Sample", "Rep", "Req GPU", "Req CPU", "Waiting")

Row = list[Text]


def render_runtime_summary(snapshot: RuntimeSnapshot) -> Text:
    """One-line summary of process states for the Runtime tab."""
    active = sum(record.status in {"running", "launching"} for record in snapshot.processes)
    queued = sum(record.status == "queued" for record in snapshot.processes)
    failed = sum(record.status in {"failed", "timed_out"} for record in snapshot.processes)
    return Text(f"active={active}  queued={queued}  failed={failed}  tracked={len(snapshot.processes)}", style="dim")


def runtime_rows(snapshot: RuntimeSnapshot, *, limit: int = 200) -> list[Row]:
    """Build rows for the tracked-process table."""
    processes = sorted(
        snapshot.processes,
        key=lambda record: (
            record.status not in {"running", "launching", "queued"},
            -(record.started_at or record.resources_acquired_at or record.queued_at),
            record.group_name,
        ),
    )
    rows: list[Row] = []
    for record in processes[:limit]:
        cpu_text = ",".join(str(slot) for slot in record.cpu_slots) if record.cpu_slots else "-"
        rows.append(
            [
                Text(record.status.upper(), style=_status_style(record.status)),
                Text(record.group_name),
                Text(record.sample_name),
                Text(str(record.rep)),
                Text(str(record.pid) if record.pid is not None else "-"),
                Text(f"GPU{record.gpu_id}" if record.gpu_id is not None else "-"),
                Text(cpu_text),
                Text(format_elapsed(record.runtime_seconds(snapshot.captured_at))),
            ]
        )
    return rows


def render_resource_summary(snapshot: RuntimeSnapshot) -> Text:
    """One-line summary of cluster capacity for the Resources tab."""
    used_cpu = sum(owner is not None for owner in snapshot.cpu_slots)
    active = sum(record.status in {"launching", "running"} for record in snapshot.processes)
    return Text(
        f"active={active}  GPUs={snapshot.total_gpus}  CPU slots in use={used_cpu}/{snapshot.total_cpu_slots}",
        style="dim",
    )


def gpu_rows(snapshot: RuntimeSnapshot) -> list[Row]:
    """Build rows for the per-GPU allocation table (one row per allocation)."""
    by_run_id = {record.run_id: record for record in snapshot.processes}
    rows: list[Row] = []
    for gpu_id in range(snapshot.total_gpus):
        allocations = list(snapshot.gpu_allocations.get(gpu_id, ()))
        committed = f"{sum(allocation.requested_gpus for allocation in allocations):.2f}/1.00"
        if not allocations:
            rows.append(
                [Text(str(gpu_id)), Text(committed), Text("idle", style="dim"), Text("-"), Text("-"), Text("-")]
            )
            continue
        for index, allocation in enumerate(allocations):
            record = by_run_id.get(allocation.run_id)
            runtime = format_elapsed(
                (snapshot.captured_at - allocation.acquired_at)
                if record is None
                else record.runtime_seconds(snapshot.captured_at)
            )
            rows.append(
                [
                    Text(str(gpu_id) if index == 0 else ""),
                    Text(committed if index == 0 else ""),
                    Text(record.group_name if record is not None else allocation.label),
                    Text(record.sample_name if record is not None else "-"),
                    Text(f"{allocation.requested_gpus:.2f}"),
                    Text(runtime),
                ]
            )
    return rows


def cpu_rows(snapshot: RuntimeSnapshot) -> list[Row]:
    """Build rows for the per-CPU-slot table."""
    by_run_id = {record.run_id: record for record in snapshot.processes}
    rows: list[Row] = []
    for slot, owner in enumerate(snapshot.cpu_slots):
        if owner is None:
            rows.append([Text(str(slot)), Text("idle", style="dim"), Text("-"), Text("-")])
            continue
        record = by_run_id.get(owner)
        if record is None:
            rows.append([Text(str(slot)), Text("unknown", style="red"), Text("-"), Text("-")])
            continue
        rows.append(
            [
                Text(str(slot)),
                Text(record.group_name),
                Text(record.sample_name),
                Text(format_elapsed(record.runtime_seconds(snapshot.captured_at))),
            ]
        )
    return rows


def render_queue_summary(snapshot: RuntimeSnapshot) -> Text:
    """One-line summary for the Queue tab."""
    queued = sum(record.status == "queued" for record in snapshot.processes)
    return Text(f"queued={queued}", style="dim")


def queue_rows(snapshot: RuntimeSnapshot) -> list[Row]:
    """Build rows for queued tasks, including the resources each one needs."""
    waiting = sorted(
        (record for record in snapshot.processes if record.status == "queued"),
        key=lambda record: record.queued_at,
    )
    return [
        [
            Text(record.group_name),
            Text(record.sample_name),
            Text(str(record.rep)),
            Text(f"{record.requested_gpus:.2f}"),
            Text(str(record.requested_cpus)),
            Text(format_elapsed(snapshot.captured_at - record.queued_at), style="yellow"),
        ]
        for record in waiting
    ]


def render_log_view(snapshot: RuntimeSnapshot, selection: LogSelection) -> Text:  # noqa: C901, PLR0911
    """Render one log selection."""
    selection_type, selection_id = selection
    text = Text()

    if selection_type == "application":
        text.append("Application Logs\n", style="bold")
        if not snapshot.app_logs:
            text.append("No application logs yet.", style="dim")
            return text
        for entry in snapshot.app_logs:
            text.append(_format_wall_time(entry.wall_time), style="dim")
            text.append(f" {entry.level:<8} ", style="bold")
            text.append(f"{entry.logger_name}: ", style="cyan")
            text.append(f"{entry.message}\n")
        return text

    if selection_type == "model":
        matching = [record for record in snapshot.processes if record.group_name == selection_id]
        title = selection_id
        logs = sorted(
            ((entry, record) for record in matching for entry in record.logs), key=lambda pair: pair[0].wall_time
        )
        text.append(f"Model Logs: {title}\n", style="bold")
        if not logs:
            text.append("No logs captured for this model yet.", style="dim")
            return text
        for entry, record in logs:
            text.append(_format_wall_time(entry.wall_time), style="dim")
            text.append(f" {record.display_name:<24} ", style="cyan")
            text.append(f"{entry.stream:<6} ", style="bold")
            text.append(f"{entry.text}\n")
        return text

    if selection_type == "process":
        record = next((item for item in snapshot.processes if item.run_id == selection_id), None)
        if record is None:
            text.append("Selected process no longer exists.", style="red")
            return text
        text.append(f"Process Logs: {record.group_name} — {record.display_name}\n", style="bold")
        text.append(
            f"status={record.status}  pid={record.pid or '-'}  model={record.provider_model}  "
            f"runtime={format_elapsed(record.runtime_seconds(snapshot.captured_at))}\n\n",
            style="dim",
        )
        if not record.logs:
            text.append("No process logs captured yet.", style="dim")
            return text
        for entry in record.logs:
            text.append(_format_wall_time(entry.wall_time), style="dim")
            text.append(f" {entry.stream:<6} ", style="bold")
            text.append(f"{entry.text}\n")
        return text

    text.append("Unsupported log selection.", style="red")
    return text
