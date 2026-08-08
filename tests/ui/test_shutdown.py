"""The UI stops its work before closing."""

import asyncio
import logging
import threading

from unittest.mock import Mock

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

    await ui.wait_for_callback()


async def _no_work() -> None:
    """A callback that finishes at once."""


@pytest.mark.parametrize(("at_the_keyboard", "closes"), [(False, True), (True, False)])
def test_unattended_run_closes_the_interface(mocker, at_the_keyboard: bool, closes: bool) -> None:
    """With no terminal nobody can press 'q', so the finished run must not sit there waiting."""
    mocker.patch("privacypark.ui.textual.sys.stdin", Mock(isatty=Mock(return_value=at_the_keyboard)))
    ui = TextualUI(_no_work)
    ui.running_loop = Mock(is_closed=Mock(return_value=False))

    ui._exit_when_unattended()

    assert ui.running_loop.call_soon_threadsafe.called is closes


def test_headless_run_counts_as_unattended(mocker) -> None:
    mocker.patch("privacypark.ui.textual.sys.stdin", Mock(isatty=Mock(return_value=False)))
    mocker.patch.object(TextualUI, "is_headless", property(lambda self: True))

    assert not TextualUI(_no_work)._is_interactive()


@pytest.mark.asyncio
async def test_waiting_for_the_callback_twice_is_harmless() -> None:
    ui = TextualUI(_no_work)
    ui.call_callback_once()

    await ui.wait_for_callback()
    await ui.wait_for_callback()

    assert not ui.callback_thread.is_alive()


def test_cleanup_cancels_tasks_left_running() -> None:
    loop = asyncio.new_event_loop()
    task = loop.create_task(asyncio.sleep(60))

    TextualUI(_no_work)._cleanup_event_loop(loop)

    assert task.cancelled()
    assert loop.is_closed()
