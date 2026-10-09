"""Runtime rows, resource counts and tab refreshes."""

import pytest

from textual.widgets import DataTable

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

from .helpers import idle, run_ui, select_tab


NOW = 1000.0


def _snapshot() -> RuntimeSnapshot:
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
    return RuntimeSnapshot(now=NOW, processes=(running, queued), resources=resources)


def _keys(view: View) -> list[str]:
    return [key for key, _ in view.rows]


def _cells(view: View) -> list[list[str]]:
    return [[str(cell) for cell in cells] for _, cells in view.rows]


def test_restart() -> None:
    monitor = RuntimeMonitor()
    monitor.register_process(run_id="run-1", generator_name="head", repetition=0, sample_name="alpha")
    monitor.mark_process_started(run_id="run-1", process_id=10)

    monitor.mark_process_restarting(run_id="run-1", attempt=2)

    view = runtime_view(monitor.snapshot())
    assert view.summary.startswith("active=1  waiting=0")
    assert _cells(view)[0][0] == "RESTARTING (attempt 2)"
    assert _cells(view)[0][4] == "-"


def test_runtime_rows() -> None:
    view = runtime_view(_snapshot())

    assert view.summary == "active=1  waiting=1  failed=0  total=2"
    assert _keys(view) == ["run-1", "run-2"]
    assert _cells(view)[0] == ["RUNNING", "head", "alpha", "2", "-", "GPU0", "0", "01:05"]


def test_retention(monkeypatch) -> None:
    monkeypatch.setattr(RuntimeMonitor, "MAX_FINISHED", 3)
    monitor = RuntimeMonitor()
    for name in ("active", "queued", "done-0", "done-1", "done-2", "done-3", "done-4"):
        monitor.register_process(run_id=name, generator_name="head", repetition=0, sample_name="alpha")
    monitor.mark_process_started(run_id="active", process_id=10)
    for index in range(5):
        if index % 2:
            monitor.mark_process_failed(run_id=f"done-{index}", error="failed")
        else:
            monitor.mark_process_finished(run_id=f"done-{index}", return_code=0)
    snapshot = monitor.snapshot()
    assert {record.run_id for record in snapshot.processes} == {"active", "queued", "done-2", "done-3", "done-4"}
    assert (snapshot.succeeded_total, snapshot.failed_total) == (3, 2)
    view = runtime_view(snapshot)
    assert view.summary == "active=1  waiting=1  failed=2  total=7"
    assert set(_keys(view)[:2]) == {"active", "queued"}
    assert len(view.rows) == 3


def test_resource_rows() -> None:
    view = resource_view(_snapshot())

    assert view.summary == "active=1  GPUs=1  CPU slots free=1/2 (reserved=0)"
    assert _cells(view) == [
        ["GPU 0", "0.50/1.00", "head", "alpha", "0.50", "01:05"],
        ["CPU 0", "1.00/1.00", "head", "alpha", "1.00", "01:05"],
        ["CPU 1", "0.00/1.00", "idle", "-", "-", "--"],
    ]


def test_cpu_rows() -> None:
    snapshot = _snapshot()
    no_gpus = snapshot.resources._replace(gpu_usage=(), assigned=())

    view = resource_view(RuntimeSnapshot(now=NOW, processes=snapshot.processes, resources=no_gpus))

    assert _keys(view) == ["CPU 0", "CPU 1"]


@pytest.mark.parametrize(
    ("gpu_cpus", "reserved", "slots", "free"),
    [(2, 3, 5, 1), (0, 2, 4, 1), (0, 5, 4, 0), (2, 1, 5, 2)],
    ids=["gpu", "cpu-only", "fully-reserved", "reserve-used"],
)
def test_reserved_cpus(gpu_cpus, reserved, slots, free) -> None:
    cpu = ResourceAllocation("cpu", None, 0, (gpu_cpus,), NOW - 10)
    assigned = (ResourceAllocation("gpu", 0, 1, tuple(range(gpu_cpus)), NOW - 10), cpu) if gpu_cpus else (cpu,)
    resources = ResourceSnapshot(
        gpu_usage=(1.0,) if gpu_cpus else (),
        cpu_slots=("gpu",) * gpu_cpus + ("cpu",) + (None,) * (slots - gpu_cpus - 1),
        assigned=assigned,
        queue=(),
        reserved_cpu_count=reserved,
    )
    view = resource_view(RuntimeSnapshot(now=NOW, processes=(), resources=resources))
    assert f"CPU slots free={free}/{slots} (reserved={reserved})" in view.summary


def test_queue_rows() -> None:
    view = queue_view(_snapshot())

    assert view.summary == "waiting=1"
    assert _keys(view) == ["run-2"]
    assert _cells(view)[0] == ["1", "mst", "beta", "0", "1.00", "2", "30.0s"]


async def test_tabs() -> None:
    monitor = RuntimeMonitor()
    for name, model in [("run-1", "head"), ("run-2", "mst")]:
        monitor.register_process(run_id=name, generator_name=model, repetition=0, sample_name="alpha")
    monitor.mark_process_started(run_id="run-1", process_id=10)
    resources = _snapshot().resources
    monitor.set_resource_source(lambda: resources)
    ui = TextualUI(idle, monitor=monitor)
    async with run_ui(ui) as pilot:
        await select_tab(ui, pilot, "runtime")
        runtime = ui.query_one("#runtime-view DataTable", DataTable)
        assert runtime.row_count == 2
        assert str(runtime.get_row("run-1")[0]) == "RUNNING"

        await select_tab(ui, pilot, "resources")
        table = ui.query_one("#resource-view DataTable", DataTable)
        assert table.row_count == 3
        assert str(table.get_row("GPU 0 run-1")[4]) == "0.50"

        await select_tab(ui, pilot, "queue")
        queue = ui.query_one("#queue-view DataTable", DataTable)
        assert queue.row_count == 1
        assert str(queue.get_row("run-2")[1]) == "mst"

        monitor.mark_process_restarting(run_id="run-1", attempt=2)
        resources = resources._replace(queue=())
        await select_tab(ui, pilot, "runtime")
        assert runtime.row_count == 2
        assert str(runtime.get_row("run-1")[0]) == "RESTARTING (attempt 2)"
        await select_tab(ui, pilot, "queue")
        assert queue.row_count == 0
