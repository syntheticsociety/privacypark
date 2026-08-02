"""Async resource scheduling with best-fit GPU packing."""

from __future__ import annotations

import asyncio
import logging
import math
import os

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from privacypark.ui.runtime import RuntimeMonitor


log = logging.getLogger(__name__)

_EPSILON = 1e-9


def _ignore_monitor_event(**_kwargs: object) -> None:
    pass


class NullRuntimeMonitor:
    """Empty runtime monitor used when the Textual UI is disabled."""

    configure_resources = staticmethod(_ignore_monitor_event)
    register_process = staticmethod(_ignore_monitor_event)
    mark_resources_acquired = staticmethod(_ignore_monitor_event)
    mark_process_started = staticmethod(_ignore_monitor_event)
    append_process_log = staticmethod(_ignore_monitor_event)
    mark_process_finished = staticmethod(_ignore_monitor_event)
    mark_process_failed = staticmethod(_ignore_monitor_event)
    release_resources = staticmethod(_ignore_monitor_event)


NULL_RUNTIME_MONITOR = NullRuntimeMonitor()


@dataclass
class _GPU:
    id: int
    committed: float = 0.0
    capacity: float = 1.0
    # Owner of a pending whole-GPU request that is draining this device; blocks new fractional commits.
    reserved_by: str | None = None

    @property
    def avail(self) -> float:
        return self.capacity - self.committed

    @property
    def free(self) -> bool:
        return self.committed <= _EPSILON

    def can_fit(self, need: float) -> bool:
        # Whole-GPU jobs require an empty device; fractional jobs just need room (within tolerance).
        return self.free if need >= 1.0 else self.avail >= need - _EPSILON

    def commit(self, need: float) -> None:
        self.committed += need

    def release(self, need: float) -> None:
        self.committed = max(0.0, self.committed - need)
        if self.committed <= _EPSILON:
            self.committed = 0.0


class ResourcePool:
    """Fractional GPU packing + explicit CPU slot assignments."""

    def __init__(
        self,
        num_gpus: float = 0,
        num_cpus: float = 1,
        *,
        cpu_threshold: float = 0.0,
        monitor: RuntimeMonitor | None = None,
    ) -> None:
        gpu_count = max(0, int(num_gpus))
        configured_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if configured_devices is None:
            self._visible_devices = tuple(str(gpu_id) for gpu_id in range(gpu_count))
        else:
            devices = tuple(map(str.strip, configured_devices.split(",")))
            end = next((index for index, device in enumerate(devices) if device in ("", "-1")), len(devices))
            self._visible_devices = devices[:end]
        if gpu_count > len(self._visible_devices):
            raise ValueError(
                f"settings.num_gpus is {gpu_count}, but CUDA_VISIBLE_DEVICES lists only "
                f"{len(self._visible_devices)} device(s)."
            )
        self._gpus = [_GPU(id=i) for i in range(gpu_count)]
        self._cpu_threshold = cpu_threshold
        self._cond = asyncio.Condition()
        self._cpu_capacity = max(0, math.floor(float(num_cpus)))
        self._cpu_slots: list[str | None] = [None] * self._cpu_capacity
        self._anonymous_counter = 0
        self._warned_no_gpus = False
        self.monitor = monitor if monitor is not None else NULL_RUNTIME_MONITOR
        self.monitor.configure_resources(total_gpus=len(self._gpus), total_cpu_slots=self._cpu_capacity)
        log.info(
            "ResourcePool: %d GPU(s), %d CPU slot(s), cpu_threshold=%.2f",
            len(self._gpus),
            self._cpu_capacity,
            cpu_threshold,
        )

    def cuda_visible_device(self, gpu_id: int) -> str:
        """Return the configured device for a GPU in this pool."""
        return self._visible_devices[gpu_id]

    def _best_fit(self, need: float, owner: str) -> int | None:
        """Pack onto the fullest GPU that still fits ``need``, skipping devices reserved for another job."""
        best, best_avail = None, float("inf")
        for gpu in self._gpus:
            if gpu.reserved_by not in (None, owner):
                continue
            if gpu.can_fit(need) and gpu.avail < best_avail:
                best, best_avail = gpu.id, gpu.avail
        return best

    def _reserve_gpu(self, owner: str) -> None:
        if any(gpu.reserved_by == owner for gpu in self._gpus):
            return
        candidates = [gpu for gpu in self._gpus if gpu.reserved_by is None]
        # Always keep one device unreserved (when the pool has more than one) so fractional
        # jobs can pack; otherwise multiple whole-GPU waiters reserve every device and
        # 0.1-GPU jobs starve even though plenty of capacity remains.
        max_reservations = max(1, len(self._gpus) - 1)
        if len(self._gpus) - len(candidates) >= max_reservations:
            return
        if candidates:
            # Reserve the device closest to empty so it frees up fastest.
            min(candidates, key=lambda gpu: gpu.committed).reserved_by = owner

    def _clear_reservation(self, owner: str) -> bool:
        cleared = False
        for gpu in self._gpus:
            if gpu.reserved_by == owner:
                gpu.reserved_by = None
                cleared = True
        return cleared

    @staticmethod
    def _remaining(loop: asyncio.AbstractEventLoop, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for resources")
        return remaining

    def _find_cpu_slots(self, count: int) -> tuple[int, ...] | None:
        if count <= 0:
            return ()
        available = [index for index, owner in enumerate(self._cpu_slots) if owner is None]
        if len(available) < count:
            return None
        return tuple(available[:count])

    async def _acquire(
        self,
        *,
        owner: str,
        gpu_need: float,
        needs_gpu: bool,
        cpu_count: int,
        deadline: float | None,
    ) -> tuple[int | None, tuple[int, ...]]:
        """Atomically commit a GPU (if needed) and CPU slots, or wait until both are available."""
        loop = asyncio.get_running_loop()
        async with self._cond:
            try:
                while True:
                    gpu_id = self._best_fit(gpu_need, owner) if needs_gpu else None
                    slots = self._find_cpu_slots(cpu_count)
                    if (not needs_gpu or gpu_id is not None) and slots is not None:
                        if gpu_id is not None:
                            self._gpus[gpu_id].commit(gpu_need)
                            self._clear_reservation(owner)
                        for slot in slots:
                            self._cpu_slots[slot] = owner
                        return gpu_id, slots
                    # Whole-GPU requests would otherwise starve behind fractional churn: reserve a device to drain.
                    if needs_gpu and gpu_need >= 1.0:
                        self._reserve_gpu(owner)
                    timeout = self._remaining(loop, deadline)
                    if timeout is None:
                        await self._cond.wait()
                    else:
                        await asyncio.wait_for(self._cond.wait(), timeout=timeout)
            finally:
                # If we bailed out (timeout/cancellation) still holding a reservation, free it for others.
                if self._clear_reservation(owner):
                    self._cond.notify_all()

    async def _release(self, *, owner: str, gpu_id: int | None, gpu_need: float) -> None:
        async with self._cond:
            if gpu_id is not None:
                self._gpus[gpu_id].release(gpu_need)
            for slot, current_owner in enumerate(self._cpu_slots):
                if current_owner == owner:
                    self._cpu_slots[slot] = None
            self._cond.notify_all()

    def _next_owner(self) -> str:
        self._anonymous_counter += 1
        return f"anonymous-{self._anonymous_counter}"

    @asynccontextmanager
    async def acquire(
        self,
        *,
        num_gpus: float = 0.0,
        num_cpus: float = 1.0,
        timeout: float | None = None,
        job_id: str | None = None,
        gpu_optional: bool = True,
    ) -> AsyncIterator[int | None]:
        """Yield the physical GPU id assigned to the caller, or ``None`` for CPU-only."""
        gpu_need = float(num_gpus)
        cpu_slots_needed = 0 if num_cpus <= 0 else max(1, round(num_cpus))
        needs_gpu = gpu_need > self._cpu_threshold
        owner = job_id or self._next_owner()

        if needs_gpu and not self._gpus:
            if not gpu_optional:
                raise RuntimeError(
                    f"Generator requires {num_gpus} GPU(s) but the machine has none. Set 'num_gpus' in workflow settings."
                )
            if not self._warned_no_gpus:
                self._warned_no_gpus = True
                log.warning(
                    "Job '%s' requested %.2f GPU(s) but the machine has none; "
                    "generators will run on CPU instead. Set 'num_gpus' in workflow settings to use GPUs.",
                    owner,
                    gpu_need,
                )
            gpu_need = 0.0
            needs_gpu = False
        if needs_gpu and gpu_need > max(gpu.capacity for gpu in self._gpus) + _EPSILON:
            raise RuntimeError(
                f"Generator requires {num_gpus} GPU(s) but no single GPU can satisfy that; requests must fit one device."
            )
        if cpu_slots_needed > self._cpu_capacity:
            raise RuntimeError(
                f"Generator requires {cpu_slots_needed} CPU slot(s) but the pool has only {self._cpu_capacity}."
            )

        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout

        gpu_id, acquired_slots = await self._acquire(
            owner=owner,
            gpu_need=gpu_need,
            needs_gpu=needs_gpu,
            cpu_count=cpu_slots_needed,
            deadline=deadline,
        )
        try:
            if job_id is not None:
                self.monitor.mark_resources_acquired(run_id=job_id, gpu_id=gpu_id, cpu_slots=acquired_slots)
            yield gpu_id
        finally:
            await self._release(owner=owner, gpu_id=gpu_id, gpu_need=gpu_need)
            if job_id is not None:
                self.monitor.release_resources(run_id=job_id)
