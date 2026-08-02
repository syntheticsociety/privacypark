"""Tests for ResourcePool GPU selection and queue behavior."""

import asyncio
import logging

import pytest

from privacypark.utils.resources import ResourcePool


@pytest.fixture(autouse=True)
def _clear_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_pool_maps_logical_ids_to_parent_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4, 5")
    pool = ResourcePool(num_gpus=2)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")

    assert pool.cuda_visible_device(0) == "4"
    assert pool.cuda_visible_device(1) == "5"


def test_pool_rejects_more_gpus_than_parent_exposes(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

    with pytest.raises(ValueError, match=r"settings\.num_gpus is 3.*only 2"):
        ResourcePool(num_gpus=3)


@pytest.mark.asyncio
async def test_fractional_jobs_pack_onto_one_gpu() -> None:
    """Best-fit packs small jobs together so other GPUs stay free for large jobs."""
    pool = ResourcePool(num_gpus=2, num_cpus=8)

    async with (
        pool.acquire(num_gpus=0.1) as gpu_a,
        pool.acquire(num_gpus=0.1) as gpu_b,
    ):
        assert gpu_a == 0
        assert gpu_b == 0


@pytest.mark.asyncio
async def test_packing_keeps_a_gpu_free_for_whole_gpu_job() -> None:
    """Two small jobs on GPU 0 must leave GPU 1 free for a queued whole-GPU job."""
    pool = ResourcePool(num_gpus=2, num_cpus=8)

    async with (
        pool.acquire(num_gpus=0.1),
        pool.acquire(num_gpus=0.1),
        # A 1.0 job must run immediately on the untouched GPU, not block.
        pool.acquire(num_gpus=1.0, timeout=0.5) as gpu,
    ):
        assert gpu == 1


@pytest.mark.asyncio
async def test_float_residue_does_not_block_whole_gpu_job() -> None:
    """Repeated fractional commits must not leave residue that makes an empty GPU look occupied."""
    pool = ResourcePool(num_gpus=1, num_cpus=8)

    async with (
        pool.acquire(num_gpus=0.1),
        pool.acquire(num_gpus=0.1),
        pool.acquire(num_gpus=0.1),
    ):
        pass

    # After release, 0.1 + 0.1 + 0.1 - 0.1 - 0.1 - 0.1 != 0.0 in float; the GPU must still read free.
    assert pool._gpus[0].free
    async with pool.acquire(num_gpus=1.0, timeout=0.5) as gpu:
        assert gpu == 0


@pytest.mark.asyncio
async def test_queued_job_runs_on_freed_gpu() -> None:
    """With both full GPUs busy, a queued whole-GPU job starts as soon as one frees."""
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    started = asyncio.Event()
    assigned: list[int | None] = []

    async def waiter() -> None:
        async with pool.acquire(num_gpus=1.0) as gpu:
            started.set()
            assigned.append(gpu)

    async with pool.acquire(num_gpus=1.0) as held_a:
        async with pool.acquire(num_gpus=1.0) as held_b:
            task = asyncio.create_task(waiter())
            # Both GPUs are committed: the waiter must block.
            await asyncio.sleep(0.05)
            assert not started.is_set()
        # held_b released here -> waiter should grab the freed GPU.
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await task
        assert assigned == [held_b]
        assert held_a != held_b


@pytest.mark.asyncio
async def test_gpu_not_reserved_while_blocked_on_cpu() -> None:
    """A whole-GPU job blocked on CPU must not strand the idle GPU (atomic acquisition)."""
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    started = asyncio.Event()
    release_cpu = asyncio.Event()

    async def cpu_only_job() -> None:
        async with pool.acquire(num_gpus=0.0, num_cpus=1):
            await release_cpu.wait()

    async def gpu_job() -> None:
        async with pool.acquire(num_gpus=1.0, num_cpus=1):
            started.set()
            await release_cpu.wait()

    # Saturate both CPU slots with CPU-only work (e.g. dpart/builtin generators).
    cpu_tasks = [asyncio.create_task(cpu_only_job()) for _ in range(2)]
    await asyncio.sleep(0.02)

    gpu_task = asyncio.create_task(gpu_job())
    await asyncio.sleep(0.05)

    # The GPU job is blocked waiting for a CPU slot and must NOT have committed the GPU.
    assert not started.is_set()
    assert pool._gpus[0].committed == 0.0

    # Free the CPU slots; the GPU job can now grab GPU + CPU together.
    release_cpu.set()
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.gather(gpu_task, *cpu_tasks)


@pytest.mark.asyncio
async def test_fractional_jobs_not_starved_by_multiple_whole_gpu_waiters() -> None:
    """Multiple queued whole-GPU jobs must not reserve every device and strand fractional jobs."""
    pool = ResourcePool(num_gpus=2, num_cpus=8)

    # Force each GPU to be partially committed so both whole-GPU waiters hit the reservation path.
    async with pool.acquire(num_gpus=0.6, job_id="frac-a"), pool.acquire(num_gpus=0.6, job_id="frac-b"):
        whole_a = asyncio.create_task(_hold(pool, num_gpus=1.0, job_id="whole-a"))
        whole_b = asyncio.create_task(_hold(pool, num_gpus=1.0, job_id="whole-b"))
        await asyncio.sleep(0.05)

        # A new fractional job must still fit on a non-reserved GPU rather than block forever.
        async with pool.acquire(num_gpus=0.1, timeout=0.5, job_id="frac-c") as gpu:
            assert gpu is not None

        whole_a.cancel()
        whole_b.cancel()
        await asyncio.gather(whole_a, whole_b, return_exceptions=True)


async def _hold(pool: ResourcePool, **kwargs: object) -> None:
    async with pool.acquire(**kwargs):  # type: ignore[arg-type]
        await asyncio.sleep(60)


@pytest.mark.asyncio
async def test_gpu_request_without_gpus_falls_back_to_cpu(caplog) -> None:
    """With an empty GPU pool, GPU requests degrade to CPU-only jobs with a single warning."""
    pool = ResourcePool(num_gpus=0, num_cpus=4)
    with caplog.at_level(logging.WARNING, logger="privacypark.utils.resources"):
        async with pool.acquire(num_gpus=1.0) as gpu:
            assert gpu is None
        async with pool.acquire(num_gpus=0.5) as gpu:
            assert gpu is None
    warnings = [r for r in caplog.records if "machine has none" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_request_larger_than_any_gpu_raises() -> None:
    """A request that no single GPU can host must fail fast rather than wait forever."""
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    with pytest.raises(RuntimeError, match="single GPU"):
        async with pool.acquire(num_gpus=2.0):
            pass


@pytest.mark.asyncio
async def test_cpu_request_larger_than_pool_raises() -> None:
    """A CPU request exceeding the pool must fail fast rather than wait forever."""
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    with pytest.raises(RuntimeError, match="CPU slot"):
        async with pool.acquire(num_gpus=0.1, num_cpus=4):
            pass
