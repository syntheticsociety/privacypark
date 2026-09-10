"""The runtime tabs show what each process, resource and queued request is doing."""

import asyncio

import pytest

from privacypark.ui.runtime import (
    ProcessRecord,
    RuntimeMonitor,
    RuntimeSnapshot,
    View,
    queue_view,
    resource_view,
    runtime_view,
)
from privacypark.ui.textual import TextualUI
from privacypark.utils.resources import ResourceAllocation, ResourceRequest, ResourceSnapshot


NOW = 1000.0


def _snapshot(now: float = NOW) -> RuntimeSnapshot:
    """One running process on GPU 0 and CPU slot 0, with a second one waiting."""
    running = ProcessRecord(
        run_id="run-1",
        generator_name="head",
        repetition=2,
        sample_name="alpha",
        status="running",
        started_at=NOW - 65,
    )
    queued = ProcessRecord(
        run_id="run-2", generator_name="mst", repetition=0, sample_name="beta", status="queued", queued_at=NOW - 100
    )
    resources = ResourceSnapshot(
        gpu_usage=(0.5,),
        cpu_slots=("run-1", None),
        assigned=(ResourceAllocation("run-1", 0, 0.5, (0,), NOW - 65),),
        queue=(ResourceRequest("run-2", 1.0, 2, NOW - 30),),
    )
    return RuntimeSnapshot(now=now, processes=(running, queued), resources=resources)


def _keys(view: View) -> list[str]:
    return [key for key, _ in view.rows]


def _cells(view: View) -> list[list[str]]:
    return [[str(cell) for cell in cells] for _, cells in view.rows]


def test_restarting_process() -> None:
    monitor = RuntimeMonitor()
    monitor.register_process(run_id="run-1", generator_name="head", repetition=0, sample_name="alpha")
    monitor.mark_process_started(run_id="run-1", process_id=10)

    monitor.mark_process_restarting(run_id="run-1", attempt=2)

    view = runtime_view(monitor.snapshot())
    assert view.summary.startswith("active=1  waiting=0")
    assert _cells(view)[0][:1] == ["RESTARTING (attempt 2)"]
    assert _cells(view)[0][4] == "-"


def test_runtime_counts_and_describes_each_process() -> None:
    view = runtime_view(_snapshot())

    assert view.summary == "active=1  waiting=1  failed=0  total=2"
    assert _keys(view) == ["run-1", "run-2"]
    assert _cells(view)[0] == ["RUNNING", "head", "alpha", "2", "-", "GPU0", "0", "01:05"]


def test_runtime_shows_at_most_finished_records_monitor_keeps() -> None:
    records = tuple(
        ProcessRecord(run_id=f"run-{index}", generator_name="head", repetition=index, sample_name="alpha")
        for index in range(RuntimeMonitor.MAX_FINISHED + 1)
    )
    snapshot = RuntimeSnapshot(now=NOW, processes=records, resources=ResourceSnapshot((), (), (), ()))

    assert len(runtime_view(snapshot).rows) == RuntimeMonitor.MAX_FINISHED


def test_resources_show_usage_and_idle_slots() -> None:
    view = resource_view(_snapshot())

    assert view.summary == "active=1  GPUs=1  CPU slots free=1/2 (reserved=0)"
    assert _cells(view) == [
        ["GPU 0", "0.50/1.00", "head", "alpha", "0.50", "01:05"],
        ["CPU 0", "1.00/1.00", "head", "alpha", "1.00", "01:05"],
        ["CPU 1", "0.00/1.00", "idle", "-", "-", "--"],
    ]


def test_resources_leave_out_gpu_rows_when_no_gpu() -> None:
    snapshot = _snapshot()
    no_gpus = snapshot.resources._replace(gpu_usage=(), assigned=())

    view = resource_view(RuntimeSnapshot(now=NOW, processes=snapshot.processes, resources=no_gpus))

    assert _keys(view) == ["CPU 0", "CPU 1"]


def test_resources_count_only_unreserved_cpu_slots_as_free() -> None:
    gpu_assignment = ResourceAllocation("gpu", 0, 1.0, (0, 1), NOW - 10)
    cpu_assignment = ResourceAllocation("cpu", None, 0.0, (2,), NOW - 10)
    resources = ResourceSnapshot(
        gpu_usage=(1.0,),
        cpu_slots=("gpu", "gpu", "cpu", None, None),
        assigned=(gpu_assignment, cpu_assignment),
        queue=(),
        reserved_cpu_count=3,
    )

    view = resource_view(RuntimeSnapshot(now=NOW, processes=(), resources=resources))

    assert view.summary == "active=2  GPUs=1  CPU slots free=1/5 (reserved=3)"


def test_resources_keep_cpu_only_slots_out_of_reserved_usage() -> None:
    cpu_assignment = ResourceAllocation("cpu", None, 0.0, (0,), NOW - 10)
    resources = ResourceSnapshot(
        gpu_usage=(),
        cpu_slots=("cpu", None, None, None),
        assigned=(cpu_assignment,),
        queue=(),
        reserved_cpu_count=2,
    )

    view = resource_view(RuntimeSnapshot(now=NOW, processes=(), resources=resources))

    assert view.summary == "active=1  GPUs=0  CPU slots free=1/4 (reserved=2)"


def test_queue_shows_waiting_for_process() -> None:
    view = queue_view(_snapshot())

    assert view.summary == "waiting=1"
    assert _keys(view) == ["run-2"]
    assert _cells(view)[0] == ["1", "mst", "beta", "0", "1.00", "2", "30.0s"]


@pytest.mark.asyncio
async def test_table_updates_cells_in_place_and_rebuilds_on_change() -> None:
    async def callback() -> None:
        await asyncio.sleep(60)  # the UI closes itself once the work is done, so keep it busy

    ui = TextualUI(callback, monitor=RuntimeMonitor())
    async with ui.run_test() as pilot:
        view = ui.runtime_view
        view.show(_snapshot())
        await pilot.pause()
        view.show(_snapshot(now=NOW + 1))
        await pilot.pause()
        assert str(view._table.get_row("run-1")[-1]) == "01:06"
        assert view._table.row_count == 2

        snapshot = _snapshot()
        view.show(RuntimeSnapshot(now=NOW, processes=snapshot.processes[:1], resources=snapshot.resources))
        await pilot.pause()
        assert view._table.row_count == 1
    await ui.wait_for_callback()
