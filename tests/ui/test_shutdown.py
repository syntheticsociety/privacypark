"""Quitting the UI stops the worker loop instead of orphaning subprocesses."""

import asyncio
import threading

import pytest

from privacypark.generators.flow import terminate_process
from privacypark.ui.textual import TextualUI


@pytest.mark.asyncio
async def test_terminate_process_kills_running_child() -> None:
    """A live child is terminated and reaped, leaving a non-None return code."""
    process = await asyncio.create_subprocess_exec(
        "sleep", "30", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    assert process.returncode is None

    await terminate_process(process, grace=5.0)

    assert process.returncode is not None


@pytest.mark.asyncio
async def test_terminate_process_is_noop_for_finished_child() -> None:
    """Terminating an already-exited child leaves its return code untouched and does not raise."""
    process = await asyncio.create_subprocess_exec(
        "true", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    await process.wait()
    returncode = process.returncode

    await terminate_process(process)

    assert process.returncode == returncode


def test_shutdown_cancels_worker_thread() -> None:
    """Shutdown cancels the worker-loop task and joins the daemon thread that hosts the modules."""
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

    ui._shutdown_callback_thread(timeout=5)

    assert ui.callback_thread is not None
    assert not ui.callback_thread.is_alive()
    assert cancelled.is_set()
