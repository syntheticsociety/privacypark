"""The UI stops its work before closing."""

import asyncio
import logging
import signal
import threading

from unittest.mock import Mock

import pytest

from textual.widgets import TabbedContent

from privacypark.core.exceptions import BaseExceptionGroup
from privacypark.core.workflow import _UILogHandler, run_modules
from privacypark.generators.flow import terminate_process
from privacypark.modules.base.module import AbstractModule
from privacypark.ui.runtime import RuntimeMonitor
from privacypark.ui.textual import TextualUI

from tests.fixtures import workflow_config  # noqa: F401


@pytest.mark.asyncio
async def test_terminate_process_kills_running_child() -> None:
    process = await asyncio.create_subprocess_exec(
        "sleep", "30", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    assert process.returncode is None

    await terminate_process(process)

    assert process.returncode is not None


@pytest.mark.asyncio
async def test_terminate_process_leaves_finished_process_unchanged() -> None:
    process = await asyncio.create_subprocess_exec(
        "true", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    await process.wait()
    return_code = process.returncode

    await terminate_process(process)

    assert process.returncode == return_code


@pytest.mark.asyncio
async def test_shutdown_stops_callback_thread() -> None:
    started = threading.Event()
    cancelled = threading.Event()

    async def callback() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    ui = TextualUI(callback)
    ui.start_callback()
    assert started.wait(timeout=5)

    await ui.wait_for_callback()

    assert ui.callback_thread is not None
    assert not ui.callback_thread.is_alive()
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_cancelled_run_is_recorded_as_a_failure() -> None:
    """Test what happens when a run failed by being cancelled, as the process must exit non-zero."""

    async def callback() -> None:
        raise BaseExceptionGroup("1/1 generator(s) failed", [asyncio.CancelledError()])

    ui = TextualUI(callback)
    ui.start_callback()
    await ui.wait_for_callback()

    assert isinstance(ui.callback_error, BaseExceptionGroup)
    assert isinstance(ui.callback_error.exceptions[0], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_callback_state_is_set_before_thread_starts(mocker) -> None:
    async def callback() -> None:
        pass

    ui = TextualUI(callback)
    start = threading.Thread.start

    def checked_start(thread) -> None:
        assert ui.callback_loop is not None
        assert ui.callback_task is not None
        start(thread)

    patched_start = mocker.patch.object(threading.Thread, "start", checked_start)
    ui.start_callback()
    mocker.stop(patched_start)
    await ui.wait_for_callback()


@pytest.mark.asyncio
async def test_activity_captures_logs_and_prints() -> None:
    async def callback() -> None:
        await asyncio.sleep(60)  # the UI closes itself once the work is done, so keep it busy

    ui = TextualUI(callback, monitor=RuntimeMonitor())

    async with ui.run_test() as pilot:
        ui.query_one(TabbedContent).active = "tab-activity"
        await pilot.pause()

        logger = logging.getLogger("privacypark.test")
        handler = logging.StreamHandler()
        logger.addHandler(handler)
        logger.propagate = False
        logger.warning("logged")
        logger.removeHandler(handler)
        logger.propagate = True
        print("printed")
        await pilot.pause()

        activity = "\n".join(line.text for line in ui.activity_view.lines)
        assert "logged" in activity
        assert "printed" in activity
        assert ui.activity_view.size.height > 0

    await ui.wait_for_callback()


@pytest.mark.asyncio
async def test_ui_log_handler_writes_into_activity_view() -> None:
    async def callback() -> None:
        await asyncio.sleep(60)

    ui = TextualUI(callback, monitor=RuntimeMonitor())
    logger = logging.getLogger("privacypark.test.handler")
    handler = _UILogHandler()  # created before the UI redirects stderr, as setup_logging does
    logger.addHandler(handler)
    logger.propagate = False

    async with ui.run_test() as pilot:
        ui.query_one(TabbedContent).active = "tab-activity"
        await pilot.pause()
        logger.warning("captured")
        await pilot.pause()

        assert "captured" in "\n".join(line.text for line in ui.activity_view.lines)

    logger.removeHandler(handler)
    await ui.wait_for_callback()


class _ReportingModule(AbstractModule):
    started = threading.Event()

    async def run(self) -> None:
        self.started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await self.update_status("failed")


@pytest.mark.asyncio
async def test_closing_the_interface_does_not_report_a_failure(mocker, workflow_config, caplog) -> None:
    _ReportingModule.started.clear()
    module = Mock(run=lambda cfg, ui: _ReportingModule("test.module", cfg, ui).run())
    module.__name__ = "privacypark.modules.test"
    mocker.patch("importlib.import_module", return_value=module)
    ui = TextualUI(lambda: run_modules(workflow_config, ui))

    with caplog.at_level(logging.DEBUG):
        async with ui.run_test():
            # Off-thread: the module only starts once the UI loop has shown its first update
            assert await asyncio.to_thread(_ReportingModule.started.wait, 5)
            ui.exit()
        await ui.wait_for_callback()

    assert ui.callback_error is None  # a run someone stopped is not a failed run
    assert "Module test.module was cancelled" in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


async def _no_work() -> None:
    """A callback that finishes at once."""


def _monitored_process(monitor: RuntimeMonitor, run_id: str, process_id: int) -> None:
    monitor.register_process(run_id=run_id, generator_name="g", repetition=0, sample_name="s")
    monitor.mark_process_started(run_id=run_id, process_id=process_id)


@pytest.mark.asyncio
async def test_forced_exit_kills_only_the_running_worker_process_groups() -> None:
    monitor = RuntimeMonitor()
    running = await asyncio.create_subprocess_exec("sleep", "30", start_new_session=True)
    finished = await asyncio.create_subprocess_exec("sleep", "30", start_new_session=True)
    _monitored_process(monitor, "running", running.pid)
    _monitored_process(monitor, "finished", finished.pid)
    monitor.mark_process_finished(run_id="finished", return_code=0)
    ui = TextualUI(_no_work, monitor=monitor)

    ui._kill_worker_process_groups()

    assert await running.wait() == -signal.SIGKILL
    assert finished.returncode is None  # marked finished, so never killed: its pid may already be reused
    finished.kill()
    await finished.wait()


def test_killing_worker_process_groups_survives_a_stale_pid() -> None:
    monitor = RuntimeMonitor()
    _monitored_process(monitor, "gone", 2**22 - 1)  # no such process

    TextualUI(_no_work, monitor=monitor)._kill_worker_process_groups()


def test_heartbeat_logs_worker_and_resource_counts(caplog) -> None:
    from privacypark.utils.resources import ResourceSnapshot

    monitor = RuntimeMonitor()
    _monitored_process(monitor, "run", 123)
    monitor.set_resource_source(lambda: ResourceSnapshot(gpu_usage=(), cpu_slots=("run", None), assigned=(), queue=()))
    ui = TextualUI(_no_work, monitor=monitor)

    with caplog.at_level(logging.INFO):
        ui._log_heartbeat()

    assert "1 active worker(s), 1 free CPU slot(s)" in caplog.text
    assert "free host memory" in caplog.text


@pytest.mark.parametrize(("at_the_keyboard", "closes"), [(False, True), (True, False)])
def test_unattended_run_closes_the_interface(mocker, at_the_keyboard: bool, closes: bool) -> None:
    """With no terminal nobody can press 'q', so the finished run must not sit there waiting."""
    mocker.patch("privacypark.ui.textual.sys.stdin", Mock(isatty=Mock(return_value=at_the_keyboard)))
    ui = TextualUI(_no_work)
    ui.running_loop = Mock(is_closed=Mock(return_value=False))

    ui._exit_when_unattended()

    assert ui.running_loop.call_soon_threadsafe.called is closes


@pytest.mark.asyncio
async def test_waiting_for_the_callback_twice_is_harmless() -> None:
    ui = TextualUI(_no_work)
    ui.start_callback()

    await ui.wait_for_callback()
    await ui.wait_for_callback()

    assert not ui.callback_thread.is_alive()


def test_cleanup_cancels_tasks_left_running() -> None:
    loop = asyncio.new_event_loop()
    task = loop.create_task(asyncio.sleep(60))

    TextualUI(_no_work)._cleanup_event_loop(loop)

    assert task.cancelled()
    assert loop.is_closed()
