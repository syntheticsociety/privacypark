"""The runtime tabs show what each process, resource and queued request is doing."""

import io

from rich.console import Console

from privacypark.ui.runtime import (
    ProcessRecord,
    RuntimeSnapshot,
    render_queue,
    render_resources,
    render_runtime,
)
from privacypark.utils.resources import ResourceAllocation, ResourceRequest, ResourceSnapshot


NOW = 1000.0


def _shown(view) -> str:
    """Render a view the way the UI would, and return its text."""
    console = Console(width=200, file=io.StringIO())
    console.print(view)
    return console.file.getvalue()


def _snapshot() -> RuntimeSnapshot:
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
        run_id="run-2", generator_name="mst", repetition=0, sample_name="beta", status="queued"
    )
    resources = ResourceSnapshot(
        gpu_usage=(0.5,),
        cpu_slots=("run-1", None),
        assigned=(ResourceAllocation("run-1", 0, 0.5, (0,), NOW - 65),),
        queue=(ResourceRequest("run-2", 1.0, 2, NOW - 30),),
    )
    return RuntimeSnapshot(now=NOW, processes=(running, queued), resources=resources)


def test_runtime_counts_and_describes_each_process() -> None:
    shown = _shown(render_runtime(_snapshot()))

    assert "active=1  waiting=1  failed=0  total=2" in shown
    assert "RUNNING" in shown
    assert "head" in shown
    assert "alpha" in shown
    assert "01:05" in shown  # 65 seconds since it started


def test_resources_show_what_is_taken_and_what_is_free() -> None:
    shown = _shown(render_resources(_snapshot()))

    assert "active=1  GPUs=1  CPU slots in use=1/2" in shown
    assert "0.50/1.00" in shown
    assert "GPU 0" in shown
    assert "CPU 0" in shown
    assert "free" in shown  # the second CPU slot


def test_resources_line_up_gpus_and_cpu_slots_under_one_header() -> None:
    shown = _shown(render_resources(_snapshot())).splitlines()
    edges = ({index for index, char in enumerate(line) if char in "│┃"} for line in shown)
    header, *rows = [line for line in edges if line]

    assert len(rows) == 3  # GPU 0, and both CPU slots
    assert all(row == header for row in rows)


def test_resources_leave_out_the_gpu_table_when_there_is_no_gpu() -> None:
    snapshot = _snapshot()
    no_gpus = snapshot.resources._replace(gpu_usage=(), assigned=())

    shown = _shown(render_resources(RuntimeSnapshot(now=NOW, processes=snapshot.processes, resources=no_gpus)))

    assert "GPU 0" not in shown
    assert "CPU 0" in shown


def test_queue_shows_the_wait_of_a_process_that_has_not_started() -> None:
    shown = _shown(render_queue(_snapshot()))

    assert "waiting=1" in shown
    assert "mst" in shown
    assert "beta" in shown
    assert "30.0s" in shown
