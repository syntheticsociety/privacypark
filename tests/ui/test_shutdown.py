"""The UI stops its work before closing."""

import asyncio
import logging
import threading

import pytest

from textual.widgets import TabbedContent

from privacypark.core.exceptions import BaseExceptionGroup
from privacypark.generators.flow import terminate_process
from privacypark.ui.runtime import RuntimeMonitor
from privacypark.ui.textual import TextualUI


@pytest.mark.asyncio
async def test_terminate_process_kills_running_child() -> None:
    process = await asyncio.create_subprocess_exec(
        "sleep", "30", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    assert process.returncode is None

    await terminate_process(process, grace=5.0)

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
    ui.call_callback_once()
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
    ui.call_callback_once()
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
    ui.call_callback_once()
    mocker.stop(patched_start)
    await ui.wait_for_callback()


@pytest.mark.asyncio
async def test_activity_captures_logs_and_prints() -> None:
    async def callback() -> None:
        pass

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
