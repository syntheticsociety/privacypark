"""CPU and GPU sharing, priority and release."""

import asyncio
import logging

from contextlib import asynccontextmanager

import pytest

from privacypark.ui.runtime import RuntimeMonitor
from privacypark.utils.resources import ResourcePool


@pytest.fixture(autouse=True)
def _clear_cuda_mask(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


@asynccontextmanager
async def _jobs(pool):
    tasks = []

    def start(run_id, *, gpus=0, cpus=1, hold=None, order=None):
        started = asyncio.Event()

        async def run():
            async with pool.acquire(num_gpus=gpus, num_cpus=cpus, run_id=run_id):
                if order is not None:
                    order.append(run_id)
                started.set()
                if hold is not None:
                    await hold.wait()

        tasks.append(asyncio.create_task(run()))
        return started

    try:
        async with asyncio.timeout(3):
            yield start
            await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _queued(pool, *run_ids):
    # Wait until requests are queued.
    async with asyncio.timeout(2):
        while [request.run_id for request in pool.snapshot().queue] != list(run_ids):  # noqa: ASYNC110 - no queue event API
            await asyncio.sleep(0)


def test_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4, 5")
    pool = ResourcePool(num_gpus=2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")
    assert pool.cuda_visible_device(0) == "4"
    assert pool.cuda_visible_device(1) == "5"


def test_gpu_availability() -> None:
    assert ResourcePool(num_gpus=2).has_gpus
    assert not ResourcePool(num_gpus=0).has_gpus


def test_invalid_gpu_count(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    with pytest.raises(ValueError, match=r"settings\.num_gpus is 3.*only 2"):
        ResourcePool(num_gpus=3)


async def test_gpu_packing() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    async with (
        asyncio.timeout(3),
        pool.acquire(num_gpus=0.1, run_id="a") as a,
        pool.acquire(num_gpus=0.1, run_id="b") as b,
        pool.acquire(num_gpus=1, run_id="large") as large,
    ):
        assert a == b
        assert large != a


async def test_monitor_resources() -> None:
    monitor = RuntimeMonitor()
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    monitor.set_resource_source(pool.snapshot)
    monitor.register_process(run_id="run", generator_name="model", repetition=0, sample_name="sample")
    async with pool.acquire(num_gpus=0.25, run_id="run"):
        snapshot = monitor.snapshot()
        assert snapshot.resources.gpu_usage == (0.25,)
        assert snapshot.resources.cpu_slots == ("run", None)
        assert snapshot.resources.assigned[0].run_id == "run"
    assert monitor.snapshot().resources.cpu_slots == (None, None)


async def test_gpu_release() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=8)
    async with asyncio.timeout(3):
        async with (
            pool.acquire(num_gpus=0.1, run_id="a"),
            pool.acquire(num_gpus=0.1, run_id="b"),
            pool.acquire(num_gpus=0.1, run_id="c"),
        ):
            pass
        async with pool.acquire(num_gpus=1, run_id="large") as gpu:
            assert gpu == 0


async def test_gpu_waiter() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    async with _jobs(pool) as start, pool.acquire(num_gpus=1, run_id="first"):
        async with pool.acquire(num_gpus=1, run_id="second") as second:
            hold = asyncio.Event()
            started = start("waiting", gpus=1, hold=hold)
            await _queued(pool, "waiting")
            assert not started.is_set()
        await started.wait()
        assigned = next(item for item in pool.snapshot().assigned if item.run_id == "waiting")
        assert assigned.gpu_id == second
        hold.set()


async def test_gpu_waits_for_cpu() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    async with _jobs(pool) as start:
        async with pool.acquire(num_cpus=2, run_id="cpu"):
            started = start("gpu", gpus=1)
            await _queued(pool, "gpu")
            assert not started.is_set()
            assert pool.snapshot().gpu_usage == (0.0,)
        await started.wait()


async def test_gpu_queue_order() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=3)
    order = []
    release = asyncio.Event()
    async with _jobs(pool) as start:
        async with pool.acquire(num_gpus=0.6, run_id="active"):
            large = start("large", gpus=1, hold=release, order=order)
            small = start("small", gpus=0.1, order=order)
            await _queued(pool, "large", "small")
            assert order == []
        await large.wait()
        assert not small.is_set()
        release.set()
        await small.wait()
        assert order == ["large", "small"]


async def test_cpu_bypasses_gpu() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=4)
    async with _jobs(pool) as start:
        async with pool.acquire(num_gpus=0.6, run_id="active"):
            gpu = start("gpu", gpus=1)
            await _queued(pool, "gpu")
            await start("cpu").wait()
            assert not gpu.is_set()
        await gpu.wait()


async def test_planned_priority() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=4)
    pool.plan([("big", 1, 1), ("small", 0.5, 1)])
    order = []
    async with _jobs(pool) as start:
        small = start("small", gpus=0.5, order=order)
        await _queued(pool, "small")
        assert order == []
        await start("big", gpus=1, order=order).wait()
        await small.wait()
        assert order == ["big", "small"]


async def test_checkpointed_task() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=4)
    pool.plan([("checkpointed", 1, 1), ("small", 0.5, 1)])
    async with _jobs(pool) as start:
        small = start("small", gpus=0.5)
        await _queued(pool, "small")
        assert not small.is_set()
        await pool.task_done("checkpointed")
        await small.wait()


@pytest.mark.parametrize(("gpus", "gpu_cpus", "reserved"), [(2, 1, 2), (1, 4, 4)])
async def test_cpu_reserve(gpus, gpu_cpus, reserved) -> None:
    pool = ResourcePool(num_gpus=gpus, num_cpus=8)
    pool.plan([(f"gpu-{index}", 1, gpu_cpus) for index in range(gpus)] + [("cpu", 0, 1)])
    async with _jobs(pool) as start:
        async with pool.acquire(num_cpus=8 - reserved, run_id="cpu"):
            waiting = start("waiting")
            await _queued(pool, "waiting")
            assert not waiting.is_set()
            async with pool.acquire(num_gpus=1, num_cpus=gpu_cpus, run_id="gpu-0"):
                assert not waiting.is_set()
        await waiting.wait()


async def test_wide_cpu_job() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=4)
    pool.plan([("gpu-a", 0.25, 1), ("gpu-b", 0.25, 1), ("wide", 0, 3)])
    async with asyncio.timeout(3), pool.acquire(num_cpus=3, run_id="wide") as gpu:
        assert gpu is None
        async with pool.acquire(num_gpus=0.25, run_id="gpu-a") as device:
            assert device is not None


async def test_gpu_cpu_priority() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    order = []
    release = {name: asyncio.Event() for name in ("a", "b", "late", "gpu")}
    async with _jobs(pool) as start:
        await start("a", hold=release["a"], order=order).wait()
        await start("b", hold=release["b"], order=order).wait()
        late = start("late", hold=release["late"], order=order)
        gpu = start("gpu", gpus=0.5, hold=release["gpu"], order=order)
        await _queued(pool, "gpu", "late")
        assert order == ["a", "b"]
        release["a"].set()
        await gpu.wait()
        assert order == ["a", "b", "gpu"]
        assert not late.is_set()
        for event in release.values():
            event.set()


async def test_reserve_release() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    pool.plan([("gpu", 1, 1), ("a", 0, 1), ("b", 0, 1)])
    async with _jobs(pool) as start, pool.acquire(run_id="a"):
        second = start("b")
        await _queued(pool, "b")
        assert not second.is_set()
        await pool.task_done("gpu")
        await second.wait()


async def test_cpu_plan_without_gpus() -> None:
    pool = ResourcePool(num_gpus=0, num_cpus=2)
    pool.plan([("gpu", 1, 1), ("cpu", 0, 2)])
    async with asyncio.timeout(3), pool.acquire(num_cpus=2, run_id="cpu") as gpu:
        assert gpu is None


async def test_cpu_fallback(caplog) -> None:
    pool = ResourcePool(num_gpus=0, num_cpus=4)
    with caplog.at_level(logging.WARNING, logger="privacypark.utils.resources"):
        for run_id, share in [("a", 1), ("b", 0.5)]:
            async with pool.acquire(num_gpus=share, run_id=run_id) as gpu:
                assert gpu is None
    assert sum("machine has none" in record.getMessage() for record in caplog.records) == 1


@pytest.mark.parametrize(("gpus", "cpus", "message"), [(2, 1, "single GPU"), (0.1, 4, "CPU slot")])
async def test_oversized_request(gpus, cpus, message) -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=2)
    with pytest.raises(RuntimeError, match=message):
        async with pool.acquire(num_gpus=gpus, num_cpus=cpus, run_id="large"):
            pass
