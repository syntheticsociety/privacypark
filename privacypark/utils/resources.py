"""Limit concurrent GPU and CPU use."""

from __future__ import annotations

import asyncio
import bisect
import logging
import math
import os
import time

from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, NamedTuple


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from privacypark.ui.runtime import RuntimeMonitor


log = logging.getLogger(__name__)

_EPSILON = 1e-9


def _slot_count(num_cpus: float) -> int:
    """Whole CPU slots for a request (a fractional request rounds to at least one slot)."""
    return 0 if num_cpus <= 0 else max(1, round(num_cpus))


def visible_cuda_devices() -> tuple[str, ...] | None:
    """Return the devices ``CUDA_VISIBLE_DEVICES`` exposes, or None."""
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured is None:
        return None
    devices = tuple(map(str.strip, configured.split(",")))
    usable = next((index for index, device in enumerate(devices) if device in ("", "-1")), len(devices))
    return devices[:usable]


def _do_nothing(*_args: object, **_kwargs: object) -> None:
    pass


class InactiveMonitor:
    """Monitor used when the UI is disabled."""

    set_resource_source = staticmethod(_do_nothing)
    register_process = staticmethod(_do_nothing)
    mark_resources_ready = staticmethod(_do_nothing)
    mark_process_started = staticmethod(_do_nothing)
    mark_process_restarting = staticmethod(_do_nothing)
    mark_process_finished = staticmethod(_do_nothing)
    mark_process_failed = staticmethod(_do_nothing)


INACTIVE_MONITOR = InactiveMonitor()


class ResourceAllocation(NamedTuple):
    run_id: str
    gpu_id: int | None
    gpu_count: float
    cpu_slots: tuple[int, ...]
    assigned_at: float


class ResourceRequest(NamedTuple):
    run_id: str
    gpu_count: float
    cpu_count: int
    queued_at: float


class ResourceSnapshot(NamedTuple):
    gpu_usage: tuple[float, ...]
    cpu_slots: tuple[str | None, ...]
    assigned: tuple[ResourceAllocation, ...]
    queue: tuple[ResourceRequest, ...]


@dataclass(slots=True)
class _GPU:
    used: float = 0.0

    @property
    def available(self) -> float:
        return 1.0 - self.used

    def can_fit(self, requested: float) -> bool:
        return self.used <= _EPSILON if requested >= 1.0 else self.available >= requested - _EPSILON


class ResourcePool:
    def __init__(
        self,
        num_gpus: float = 0,
        num_cpus: float = 1,
        *,
        monitor: RuntimeMonitor | None = None,
    ) -> None:
        gpu_count = max(0, int(num_gpus))
        configured_devices = visible_cuda_devices()
        if configured_devices is None:
            self._visible_devices = tuple(str(gpu_id) for gpu_id in range(gpu_count))
        else:
            self._visible_devices = configured_devices
        if gpu_count > len(self._visible_devices):
            raise ValueError(
                f"settings.num_gpus is {gpu_count}, but CUDA_VISIBLE_DEVICES lists only "
                f"{len(self._visible_devices)} device(s)."
            )
        self._gpus = [_GPU() for _ in range(gpu_count)]
        self._condition = asyncio.Condition()
        self._lock = RLock()
        self._cpu_count = max(0, math.floor(float(num_cpus)))
        self._cpu_slots: list[str | None] = [None] * self._cpu_count
        self._gpu_queue: list[ResourceRequest] = []
        self._cpu_queue: deque[ResourceRequest] = deque()
        self._planned_gpu_tasks: dict[str, tuple[float, int]] = {}  # run_id -> (GPU share, CPU slots)
        self._reserve = 0
        self._assigned: dict[str, ResourceAllocation] = {}
        self._warned_no_gpus = False
        self.monitor = monitor if monitor is not None else INACTIVE_MONITOR
        self.monitor.set_resource_source(self.snapshot)
        log.info("Resources: %d GPU(s), %d CPU slot(s)", len(self._gpus), self._cpu_count)

    @property
    def has_gpus(self) -> bool:
        """Whether any GPU is available to hand out."""
        return bool(self._gpus)

    def cuda_visible_device(self, gpu_id: int) -> str:
        return self._visible_devices[gpu_id]

    def snapshot(self) -> ResourceSnapshot:
        with self._lock:
            return ResourceSnapshot(
                gpu_usage=tuple(gpu.used for gpu in self._gpus),
                cpu_slots=tuple(self._cpu_slots),
                assigned=tuple(self._assigned.values()),
                queue=tuple(self._gpu_queue) + tuple(self._cpu_queue),
            )

    def plan(self, tasks: Iterable[tuple[str, float, float]]) -> None:
        """
        Plan the GPU and CPU resources that will be needed by upcoming runs.

        Assign priority to GPU requests, and reserve a few CPU slots for them.
        """
        tasks = list(tasks)
        with self._lock:
            self._planned_gpu_tasks = {
                run_id: (gpus, _slot_count(cpus)) for run_id, gpus, cpus in tasks if self._gpus and gpus > 0
            }
            widest_cpu_task = max((_slot_count(cpus) for _, gpus, cpus in tasks if gpus <= 0), default=0)
            gpu_cpu_widths = sorted((cpus for _, cpus in self._planned_gpu_tasks.values()), reverse=True)
            needed = sum(gpu_cpu_widths[: len(self._gpus)])
            self._reserve = min(needed, max(0, self._cpu_count - widest_cpu_task))
        log.info("Keeping %d CPU slot(s) free for %d planned GPU task(s)", self._reserve, len(self._planned_gpu_tasks))

    async def task_done(self, run_id: str) -> None:
        """Drop a task from the plan (safe for runs that never took resources, e.g. checkpointed)."""
        async with self._condition:
            with self._lock:
                self._planned_gpu_tasks.pop(run_id, None)
                self._schedule()

    def _find_gpu(self, requested: float) -> int | None:
        selected, smallest_gap = None, float("inf")
        for gpu_id, gpu in enumerate(self._gpus):
            if gpu.can_fit(requested) and gpu.available < smallest_gap:
                selected, smallest_gap = gpu_id, gpu.available
        return selected

    def _find_cpu_slots(self, count: int, *, keep_free: int = 0) -> tuple[int, ...] | None:
        if count <= 0:
            return ()
        available = [index for index, run_id in enumerate(self._cpu_slots) if run_id is None]
        if len(available) < count + keep_free:
            return None
        return tuple(available[:count])

    def _assign(self, request: ResourceRequest, gpu_id: int | None, slots: tuple[int, ...]) -> None:
        if gpu_id is not None:
            self._gpus[gpu_id].used += request.gpu_count
        for slot in slots:
            self._cpu_slots[slot] = request.run_id
        self._planned_gpu_tasks.pop(request.run_id, None)
        self._assigned[request.run_id] = ResourceAllocation(
            request.run_id, gpu_id, request.gpu_count, slots, time.monotonic()
        )

    def _schedule(self) -> None:
        """Start every request that fits resources: GPU queue first, then CPU queue."""
        cpu_slots_wanted_by_gpu_head = 0
        while self._gpu_queue:
            head = self._gpu_queue[0]
            largest_planned = max((share for share, _ in self._planned_gpu_tasks.values()), default=0.0)
            if head.gpu_count < largest_planned - _EPSILON:
                break
            gpu_id = self._find_gpu(head.gpu_count)
            if gpu_id is None:
                break
            slots = self._find_cpu_slots(head.cpu_count)
            if slots is None:
                cpu_slots_wanted_by_gpu_head = head.cpu_count
                break
            self._assign(self._gpu_queue.pop(0), gpu_id, slots)
        planned_cpu_widths = sorted((cpus for _, cpus in self._planned_gpu_tasks.values()), reverse=True)
        reserved = min(self._reserve, sum(planned_cpu_widths[: len(self._gpus)]))
        keep_free = max(reserved, cpu_slots_wanted_by_gpu_head)
        while self._cpu_queue:
            slots = self._find_cpu_slots(self._cpu_queue[0].cpu_count, keep_free=keep_free)
            if slots is None:
                break
            self._assign(self._cpu_queue.popleft(), None, slots)
        self._condition.notify_all()

    async def _acquire(self, *, run_id: str, gpu_count: float, cpu_count: int) -> int | None:
        request = ResourceRequest(run_id, gpu_count, cpu_count, time.monotonic())
        queue = self._gpu_queue if gpu_count > 0 else self._cpu_queue
        async with self._condition:
            with self._lock:
                if gpu_count > 0:
                    bisect.insort(self._gpu_queue, request, key=lambda queued: -queued.gpu_count)
                else:
                    self._cpu_queue.append(request)
                self._schedule()
            try:
                while run_id not in self._assigned:
                    await self._condition.wait()
            except BaseException:
                with self._lock:
                    if request in queue:
                        queue.remove(request)
                    if run_id in self._assigned:
                        self._free(run_id)
                    self._schedule()
                raise
            return self._assigned[run_id].gpu_id

    def _free(self, run_id: str) -> None:
        assigned = self._assigned.pop(run_id)
        if assigned.gpu_id is not None:
            remaining = self._gpus[assigned.gpu_id].used - assigned.gpu_count
            self._gpus[assigned.gpu_id].used = 0.0 if remaining <= _EPSILON else remaining
        for slot in assigned.cpu_slots:
            self._cpu_slots[slot] = None

    async def _release(self, run_id: str) -> None:
        async with self._condition:
            with self._lock:
                self._free(run_id)
                self._schedule()

    @asynccontextmanager
    async def acquire(self, *, run_id: str, num_gpus: float = 0.0, num_cpus: float = 1.0) -> AsyncIterator[int | None]:
        """Yield the assigned GPU number, or ``None`` for CPU-only jobs."""
        gpu_count = float(num_gpus)
        cpu_count = _slot_count(num_cpus)
        requests_gpu = gpu_count > 0.0

        if requests_gpu and not self._gpus:
            if not self._warned_no_gpus:
                self._warned_no_gpus = True
                log.warning(
                    "Job '%s' requested %.2f GPU(s) but the machine has none; "
                    "generators will run on CPU instead. Set 'num_gpus' in workflow settings to use GPUs.",
                    run_id,
                    gpu_count,
                )
            gpu_count = 0.0
            requests_gpu = False
        if requests_gpu and gpu_count > 1.0 + _EPSILON:
            raise RuntimeError(
                f"Generator requires {num_gpus} GPU(s) but no single GPU can satisfy that; requests must fit one device."
            )
        if cpu_count > self._cpu_count:
            raise RuntimeError(f"Generator requires {cpu_count} CPU slot(s) but only {self._cpu_count} are available.")

        gpu_id = await self._acquire(run_id=run_id, gpu_count=gpu_count, cpu_count=cpu_count)
        try:
            self.monitor.mark_resources_ready(run_id=run_id)
            yield gpu_id
        finally:
            await self._release(run_id)
