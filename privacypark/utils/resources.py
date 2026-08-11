"""Limit concurrent GPU and CPU use."""

from __future__ import annotations

import asyncio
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
    from collections.abc import AsyncIterator

    from privacypark.ui.runtime import RuntimeMonitor


log = logging.getLogger(__name__)

_EPSILON = 1e-9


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
        self._queue: deque[ResourceRequest] = deque()
        self._assigned: dict[str, ResourceAllocation] = {}
        self._unnamed_count = 0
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
                queue=tuple(self._queue),
            )

    def _find_gpu(self, requested: float) -> int | None:
        selected, smallest_gap = None, float("inf")
        for gpu_id, gpu in enumerate(self._gpus):
            if gpu.can_fit(requested) and gpu.available < smallest_gap:
                selected, smallest_gap = gpu_id, gpu.available
        return selected

    def _find_cpu_slots(self, count: int) -> tuple[int, ...] | None:
        if count <= 0:
            return ()
        available = [index for index, run_id in enumerate(self._cpu_slots) if run_id is None]
        if len(available) < count:
            return None
        return tuple(available[:count])

    async def _acquire(
        self,
        *,
        request_id: str,
        gpu_count: float,
        cpu_count: int,
        deadline: float | None,
    ) -> int | None:
        loop = asyncio.get_running_loop()
        requests_gpu = gpu_count > 0.0
        request = ResourceRequest(request_id, gpu_count, cpu_count, time.monotonic())
        async with self._condition:
            with self._lock:
                self._queue.append(request)
            try:
                while True:
                    with self._lock:
                        first_in_line = bool(self._queue) and self._queue[0] is request
                        gpu_id = self._find_gpu(gpu_count) if first_in_line and requests_gpu else None
                        slots = self._find_cpu_slots(cpu_count) if first_in_line else None
                        resources_available = (
                            first_in_line and (not requests_gpu or gpu_id is not None) and slots is not None
                        )
                        if resources_available:
                            assert slots is not None
                            self._queue.popleft()
                            if gpu_id is not None:
                                self._gpus[gpu_id].used += gpu_count
                            for slot in slots:
                                self._cpu_slots[slot] = request_id
                            self._assigned[request_id] = ResourceAllocation(
                                request_id, gpu_id, gpu_count, slots, time.monotonic()
                            )
                            self._condition.notify_all()
                            return gpu_id
                    timeout = None if deadline is None else deadline - loop.time()
                    if timeout is not None and timeout <= 0:
                        raise TimeoutError("Timed out waiting for resources")
                    if timeout is None:
                        await self._condition.wait()
                    else:
                        await asyncio.wait_for(self._condition.wait(), timeout=timeout)
            finally:
                with self._lock:
                    if request in self._queue:
                        self._queue.remove(request)
                        self._condition.notify_all()

    async def _release(self, request_id: str) -> None:
        async with self._condition:
            with self._lock:
                assigned = self._assigned.pop(request_id)
                if assigned.gpu_id is not None:
                    remaining = self._gpus[assigned.gpu_id].used - assigned.gpu_count
                    self._gpus[assigned.gpu_id].used = 0.0 if remaining <= _EPSILON else remaining
                for slot in assigned.cpu_slots:
                    self._cpu_slots[slot] = None
            self._condition.notify_all()

    @asynccontextmanager
    async def acquire(
        self,
        *,
        num_gpus: float = 0.0,
        num_cpus: float = 1.0,
        timeout: float | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[int | None]:
        """Yield the assigned GPU number, or ``None`` for CPU-only jobs."""
        gpu_count = float(num_gpus)
        cpu_count = 0 if num_cpus <= 0 else max(1, round(num_cpus))
        requests_gpu = gpu_count > 0.0
        if run_id is None:
            self._unnamed_count += 1
        request_id = run_id or f"unnamed-{self._unnamed_count}"

        if requests_gpu and not self._gpus:
            if not self._warned_no_gpus:
                self._warned_no_gpus = True
                log.warning(
                    "Job '%s' requested %.2f GPU(s) but the machine has none; "
                    "generators will run on CPU instead. Set 'num_gpus' in workflow settings to use GPUs.",
                    request_id,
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

        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout

        gpu_id = await self._acquire(
            request_id=request_id,
            gpu_count=gpu_count,
            cpu_count=cpu_count,
            deadline=deadline,
        )
        try:
            if run_id is not None:
                self.monitor.mark_resources_ready(run_id=run_id)
            yield gpu_id
        finally:
            await self._release(request_id)
