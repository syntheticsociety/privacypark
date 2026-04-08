"""Async resource scheduling with best-fit GPU packing."""

from __future__ import annotations

import asyncio
import logging
import math

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from privacypark.ui.runtime import RuntimeMonitor


log = logging.getLogger(__name__)


@dataclass
class _GPU:
    id: int
    committed: float = 0.0
    capacity: float = 1.0

    @property
    def avail(self) -> float:
        return self.capacity - self.committed

    @property
    def free(self) -> bool:
        return self.committed <= 0.0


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
        self._gpus = [_GPU(id=i) for i in range(max(0, int(num_gpus)))]
        self._cpu_threshold = cpu_threshold
        self._cond = asyncio.Condition()
        self._cpu_capacity = max(0, math.floor(float(num_cpus)))
        self._cpu_slots: list[str | None] = [None] * self._cpu_capacity
        self._anonymous_counter = 0
        self.monitor = monitor
        if self.monitor is not None:
            self.monitor.configure_resources(total_gpus=len(self._gpus), total_cpu_slots=self._cpu_capacity)
        log.info(
            "ResourcePool: %d GPU(s), %d CPU slot(s), cpu_threshold=%.2f",
            len(self._gpus),
            self._cpu_capacity,
            cpu_threshold,
        )

    def _best_fit(self, need: float) -> int | None:
        best, best_avail = None, float("inf")
        for gpu in self._gpus:
            if need >= 1.0 and not gpu.free:
                continue
            if gpu.avail >= need and gpu.avail < best_avail:
                best, best_avail = gpu.id, gpu.avail
        return best

    @staticmethod
    def _remaining(loop: asyncio.AbstractEventLoop, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for resources")  # noqa: TRY003
        return remaining

    def _find_cpu_slots(self, count: int) -> tuple[int, ...] | None:
        if count <= 0:
            return ()
        available = [index for index, owner in enumerate(self._cpu_slots) if owner is None]
        if len(available) < count:
            return None
        return tuple(available[:count])

    async def _acquire_gpu(self, need: float, deadline: float | None) -> int:
        loop = asyncio.get_running_loop()
        async with self._cond:
            while (gpu_id := self._best_fit(need)) is None:
                timeout = self._remaining(loop, deadline)
                if timeout is None:
                    await self._cond.wait()
                else:
                    await asyncio.wait_for(self._cond.wait(), timeout=timeout)
            self._gpus[gpu_id].committed += need
            return gpu_id

    async def _acquire_cpu_slots(self, owner: str, count: int, deadline: float | None) -> tuple[int, ...]:
        loop = asyncio.get_running_loop()
        if count <= 0:
            return ()
        async with self._cond:
            while (slots := self._find_cpu_slots(count)) is None:
                timeout = self._remaining(loop, deadline)
                if timeout is None:
                    await self._cond.wait()
                else:
                    await asyncio.wait_for(self._cond.wait(), timeout=timeout)
            for slot in slots:
                self._cpu_slots[slot] = owner
            return slots

    async def _release_gpu(self, gpu_id: int, need: float) -> None:
        async with self._cond:
            self._gpus[gpu_id].committed = max(0.0, self._gpus[gpu_id].committed - need)
            self._cond.notify_all()

    async def _release_cpu_slots(self, owner: str) -> None:
        async with self._cond:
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
        timeout: float | None = None,  # noqa: ASYNC109
        job_id: str | None = None,
    ) -> AsyncIterator[int | None]:
        """Yield the physical GPU id assigned to the caller, or ``None`` for CPU-only."""
        gpu_need = float(num_gpus)
        cpu_slots_needed = 0 if num_cpus <= 0 else max(1, round(num_cpus))
        needs_gpu = gpu_need > self._cpu_threshold
        owner = job_id or self._next_owner()

        if needs_gpu and not self._gpus:
            raise RuntimeError(  # noqa: TRY003
                f"Generator requires {num_gpus} GPU(s) but the pool has none. Set 'num_gpus' in workflow settings."
            )

        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout

        gpu_id: int | None = None
        acquired_slots: tuple[int, ...] = ()
        try:
            if needs_gpu:
                gpu_id = await self._acquire_gpu(gpu_need, deadline)
            acquired_slots = await self._acquire_cpu_slots(owner, cpu_slots_needed, deadline)
            if self.monitor is not None and job_id is not None:
                self.monitor.mark_resources_acquired(run_id=job_id, gpu_id=gpu_id, cpu_slots=acquired_slots)
            yield gpu_id
        finally:
            await self._release_cpu_slots(owner)
            if gpu_id is not None:
                await self._release_gpu(gpu_id, gpu_need)
            if self.monitor is not None and job_id is not None:
                self.monitor.release_resources(run_id=job_id)
