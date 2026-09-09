import asyncio
import logging

import pytest

from privacypark.ui.runtime import RuntimeMonitor
from privacypark.utils.resources import ResourcePool


@pytest.fixture(autouse=True)
def _clear_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_pool_keeps_original_visible_device_names(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4, 5")
    pool = ResourcePool(num_gpus=2)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")

    assert pool.cuda_visible_device(0) == "4"
    assert pool.cuda_visible_device(1) == "5"


def test_pool_reports_whether_it_has_gpus(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    assert ResourcePool(num_gpus=2).has_gpus
    assert not ResourcePool(num_gpus=0).has_gpus


def test_pool_rejects_more_gpus_than_visible_devices(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")

    with pytest.raises(ValueError, match=r"settings\.num_gpus is 3.*only 2"):
        ResourcePool(num_gpus=3)


@pytest.mark.asyncio
async def test_small_jobs_share_one_gpu() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)

    async with (
        pool.acquire(num_gpus=0.1, run_id="a") as gpu_a,
        pool.acquire(num_gpus=0.1, run_id="b") as gpu_b,
    ):
        assert gpu_a == 0
        assert gpu_b == 0


@pytest.mark.asyncio
async def test_monitor_reads_resource_pool_state() -> None:
    monitor = RuntimeMonitor()
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    monitor.set_resource_source(pool.snapshot)
    monitor.register_process(run_id="run", generator_name="model", repetition=0, sample_name="sample")

    async with pool.acquire(num_gpus=0.25, num_cpus=1, run_id="run"):
        snapshot = monitor.snapshot()
        assert snapshot.resources.gpu_usage == (0.25,)
        assert snapshot.resources.cpu_slots == ("run", None)
        assert snapshot.resources.assigned[0].run_id == "run"

    assert monitor.snapshot().resources.cpu_slots == (None, None)


@pytest.mark.asyncio
async def test_small_jobs_leave_second_gpu_free() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)

    async with (
        pool.acquire(num_gpus=0.1, run_id="a"),
        pool.acquire(num_gpus=0.1, run_id="b"),
        pool.acquire(num_gpus=1.0, run_id="large") as gpu,
    ):
        assert gpu == 1


@pytest.mark.asyncio
async def test_released_gpu_is_fully_free() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=8)

    async with (
        pool.acquire(num_gpus=0.1, run_id="a"),
        pool.acquire(num_gpus=0.1, run_id="b"),
        pool.acquire(num_gpus=0.1, run_id="c"),
    ):
        pass

    assert pool._gpus[0].used == 0.0
    async with pool.acquire(num_gpus=1.0, run_id="large") as gpu:
        assert gpu == 0


@pytest.mark.asyncio
async def test_waiting_job_starts_when_gpu_is_free() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    started = asyncio.Event()
    selected_gpus: list[int | None] = []

    async def waiting_job() -> None:
        async with pool.acquire(num_gpus=1.0, run_id="waiting") as gpu:
            started.set()
            selected_gpus.append(gpu)

    async with pool.acquire(num_gpus=1.0, run_id="first") as first_gpu:
        async with pool.acquire(num_gpus=1.0, run_id="second") as second_gpu:
            task = asyncio.create_task(waiting_job())
            await asyncio.sleep(0.05)
            assert not started.is_set()
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await task
        assert selected_gpus == [second_gpu]
        assert first_gpu != second_gpu


@pytest.mark.asyncio
async def test_gpu_not_used_while_waiting_for_cpu() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    started = asyncio.Event()
    release_cpu = asyncio.Event()

    async def cpu_only_job(index: int) -> None:
        async with pool.acquire(num_gpus=0.0, num_cpus=1, run_id=f"cpu{index}"):
            await release_cpu.wait()

    async def gpu_job() -> None:
        async with pool.acquire(num_gpus=1.0, num_cpus=1, run_id="gpu"):
            started.set()
            await release_cpu.wait()

    cpu_tasks = [asyncio.create_task(cpu_only_job(index)) for index in range(2)]
    await asyncio.sleep(0.02)

    gpu_task = asyncio.create_task(gpu_job())
    await asyncio.sleep(0.05)

    assert not started.is_set()
    assert pool._gpus[0].used == 0.0

    release_cpu.set()
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.gather(gpu_task, *cpu_tasks)


@pytest.mark.asyncio
async def test_waiting_jobs_start_in_queue_order() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=3)
    large_started = asyncio.Event()
    small_started = asyncio.Event()
    release_large = asyncio.Event()

    async def large_job() -> None:
        async with pool.acquire(num_gpus=1.0, run_id="large"):
            large_started.set()
            await release_large.wait()

    async def small_job() -> None:
        async with pool.acquire(num_gpus=0.1, run_id="small"):
            small_started.set()

    async with pool.acquire(num_gpus=0.6, run_id="active"):
        large = asyncio.create_task(large_job())
        small = asyncio.create_task(small_job())
        await asyncio.sleep(0.05)

        assert [request.run_id for request in pool.snapshot().queue] == ["large", "small"]
        assert not small_started.is_set()

    await asyncio.wait_for(large_started.wait(), timeout=1.0)
    assert not small_started.is_set()
    release_large.set()
    await asyncio.wait_for(small_started.wait(), timeout=1.0)
    await asyncio.gather(large, small)


@pytest.mark.asyncio
async def test_cpu_only_work_flows_past_a_blocked_gpu_head() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=4)
    cpu_ran = asyncio.Event()

    async def gpu_job() -> None:
        async with pool.acquire(num_gpus=1.0, run_id="gpu-waiting"):
            pass

    async def cpu_job() -> None:
        async with pool.acquire(num_cpus=1, run_id="cpu"):
            cpu_ran.set()

    async with pool.acquire(num_gpus=0.6, run_id="gpu-active"):
        blocked = asyncio.create_task(gpu_job())
        await asyncio.sleep(0.02)  # the full-GPU request is now queued and cannot fit

        passing = asyncio.create_task(cpu_job())
        await asyncio.wait_for(cpu_ran.wait(), timeout=1.0)
        await passing
    await blocked


@pytest.mark.asyncio
async def test_a_planned_larger_share_goes_first() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=4)
    pool.plan([("big", 1.0, 1), ("small", 0.5, 1)])
    order = []

    async def job(run_id: str, share: float) -> None:
        async with pool.acquire(num_gpus=share, run_id=run_id):
            order.append(run_id)

    small = asyncio.create_task(job("small", 0.5))
    await asyncio.sleep(0.02)
    assert order == []  # the GPU is free, but the planned full-share task goes first

    big = asyncio.create_task(job("big", 1.0))
    await asyncio.gather(big, small)
    assert order == ["big", "small"]


@pytest.mark.asyncio
async def test_a_finished_planned_task_stops_blocking_smaller_shares() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=4)
    pool.plan([("checkpointed", 1.0, 1), ("small", 0.5, 1)])
    started = asyncio.Event()

    async def small_job() -> None:
        async with pool.acquire(num_gpus=0.5, run_id="small"):
            started.set()

    job = asyncio.create_task(small_job())
    await asyncio.sleep(0.02)
    assert not started.is_set()

    await pool.task_done("checkpointed")  # its run reused a checkpoint and never acquired
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await job


@pytest.mark.asyncio
async def test_reserved_slots_for_gpu_tasks() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    pool.plan([(f"gpu-{index}", 0.01, 1) for index in range(30)] + [("cpu", 0.0, 1)])
    started = asyncio.Event()

    async def cpu_job(index: int) -> None:
        async with pool.acquire(num_cpus=1, run_id=f"cpu-{index}"):
            if index == 6:
                started.set()
            await asyncio.sleep(0.05)

    jobs = [asyncio.create_task(cpu_job(index)) for index in range(7)]
    await asyncio.sleep(0.02)

    assert sum(slot is not None for slot in pool.snapshot().cpu_slots) == 6
    assert not started.is_set()
    await asyncio.gather(*jobs)


def test_reserved_slots_account_for_gpu_tasks_cpu_width() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=8)

    pool.plan([("gpu", 1.0, 4), ("cpu", 0.0, 1)])

    assert pool._reserve == 4


@pytest.mark.asyncio
async def test_the_reserve_shrinks_so_the_widest_cpu_job_still_fits() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=4)
    pool.plan([("gpu-a", 0.25, 1), ("gpu-b", 0.25, 1), ("wide", 0.0, 3)])

    assert pool._reserve == 1
    async with pool.acquire(num_cpus=3, run_id="wide") as gpu:
        assert gpu is None


@pytest.mark.asyncio
async def test_gpu_cpu_requests_priority() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    order = []
    release = {run_id: asyncio.Event() for run_id in ("cpu-0", "cpu-1", "cpu-late", "gpu")}

    async def job(run_id: str, share: float) -> None:
        async with pool.acquire(num_gpus=share, num_cpus=1, run_id=run_id):
            order.append(run_id)
            await release[run_id].wait()

    jobs = [asyncio.create_task(job("cpu-0", 0.0)), asyncio.create_task(job("cpu-1", 0.0))]
    await asyncio.sleep(0.02)
    jobs += [asyncio.create_task(job("cpu-late", 0.0)), asyncio.create_task(job("gpu", 0.5))]
    await asyncio.sleep(0.02)
    assert order == ["cpu-0", "cpu-1"]

    release["cpu-0"].set()
    await asyncio.sleep(0.02)
    assert order == ["cpu-0", "cpu-1", "gpu"]

    for event in release.values():
        event.set()
    await asyncio.gather(*jobs)


@pytest.mark.asyncio
async def test_reserved_slots_open_up_once_the_gpu_list_is_done() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    pool.plan([("gpu", 1.0, 1), ("cpu-a", 0.0, 1), ("cpu-b", 0.0, 1)])
    second_started = asyncio.Event()

    async def second_job() -> None:
        async with pool.acquire(num_cpus=1, run_id="cpu-b"):
            second_started.set()

    async with pool.acquire(num_cpus=1, run_id="cpu-a"):
        job = asyncio.create_task(second_job())
        await asyncio.sleep(0.02)
        assert not second_started.is_set()  # the last slot is held for the planned GPU task

        await pool.task_done("gpu")
        await asyncio.wait_for(second_started.wait(), timeout=1.0)
        await job


@pytest.mark.asyncio
async def test_planning_gpu_tasks_without_gpus_reserves_nothing() -> None:
    pool = ResourcePool(num_gpus=0, num_cpus=2)
    pool.plan([("gpu", 1.0, 1), ("cpu", 0.0, 2)])

    async with pool.acquire(num_cpus=2, run_id="cpu") as gpu:
        assert gpu is None


@pytest.mark.asyncio
async def test_gpu_request_without_gpus_falls_back_to_cpu(caplog) -> None:
    pool = ResourcePool(num_gpus=0, num_cpus=4)
    with caplog.at_level(logging.WARNING, logger="privacypark.utils.resources"):
        async with pool.acquire(num_gpus=1.0, run_id="a") as gpu:
            assert gpu is None
        async with pool.acquire(num_gpus=0.5, run_id="b") as gpu:
            assert gpu is None
    warnings = [r for r in caplog.records if "machine has none" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_request_larger_than_any_gpu_raises() -> None:
    pool = ResourcePool(num_gpus=2, num_cpus=8)
    with pytest.raises(RuntimeError, match="single GPU"):
        async with pool.acquire(num_gpus=2.0, run_id="large"):
            pass


@pytest.mark.asyncio
async def test_cpu_request_larger_than_pool_raises() -> None:
    pool = ResourcePool(num_gpus=1, num_cpus=2)
    with pytest.raises(RuntimeError, match="CPU slot"):
        async with pool.acquire(num_gpus=0.1, num_cpus=4, run_id="greedy"):
            pass
