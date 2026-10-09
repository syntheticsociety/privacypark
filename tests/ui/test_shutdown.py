"""Quit keys, callback cleanup and process termination."""

import asyncio
import logging
import signal
import sys
import threading

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from textual.widgets import RichLog

from privacypark.core.exceptions import BaseExceptionGroup
from privacypark.core.workflow import _UILogHandler, run_modules
from privacypark.generators.flow import terminate_process
from privacypark.modules.base.module import AbstractModule
from privacypark.ui.runtime import RuntimeMonitor
from privacypark.ui.textual import TextualUI
from privacypark.utils.resources import ResourceSnapshot

from .helpers import idle, join_callback, run_ui, select_tab
from tests.fixtures import workflow_config  # noqa: F401


@asynccontextmanager
async def _child(*command):
    process = await asyncio.create_subprocess_exec(
        *command, start_new_session=True, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
        await asyncio.wait_for(process.wait(), 5)


async def test_terminate_child() -> None:
    async with _child("sleep", "30") as process:
        await asyncio.wait_for(terminate_process(process), 5)
        assert process.returncode == -signal.SIGTERM


async def test_finished_child() -> None:
    async with _child("true") as process:
        assert await asyncio.wait_for(process.wait(), 5) == 0
        await terminate_process(process)
        assert process.returncode == 0


async def test_grouped_cancellation() -> None:
    async def callback() -> None:
        raise BaseExceptionGroup("generator failed", [asyncio.CancelledError()])

    ui = TextualUI(callback)
    try:
        ui.start_callback()
        await join_callback(ui)
        assert isinstance(ui.callback_error, BaseExceptionGroup)
        assert isinstance(ui.callback_error.exceptions[0], asyncio.CancelledError)
    finally:
        await ui.wait_for_callback()


async def test_startup_state(mocker) -> None:
    async def callback() -> None:
        pass

    ui = TextualUI(callback)
    start = threading.Thread.start

    def checked_start(thread) -> None:
        assert ui.callback_loop is not None
        assert ui.callback_task is not None
        start(thread)

    patched = mocker.patch.object(threading.Thread, "start", checked_start)
    try:
        ui.start_callback()
    finally:
        mocker.stop(patched)
        await ui.wait_for_callback()


async def test_activity() -> None:
    ui = TextualUI(idle)
    logger = logging.getLogger("privacypark.test.activity")
    propagate = logger.propagate
    custom = _UILogHandler()  # Created before stderr capture.
    handlers = [custom]
    logger.propagate = False
    try:
        async with run_ui(ui) as pilot:
            await select_tab(ui, pilot, "activity")
            handlers.append(logging.StreamHandler())
            for message, handler in zip(("custom", "standard"), handlers, strict=True):
                logger.addHandler(handler)
                logger.warning(message)
                logger.removeHandler(handler)
            print("printed")
            await pilot.pause()
            activity = ui.query_one("#activity-view", RichLog)
            text = "\n".join(line.text for line in activity.lines)
            assert all(message in text for message in ("custom", "standard", "printed"))
            assert activity.size.height > 0
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
        logger.propagate = propagate


class _ReportingModule(AbstractModule):
    started: threading.Event
    cancelled: threading.Event

    async def run(self) -> None:
        self.started.set()
        try:
            await idle()
        finally:
            await self.update_status("failed")
            self.cancelled.set()


@pytest.mark.parametrize("key", ["q", "ctrl+c"])
async def test_quit(monkeypatch, workflow_config, caplog, key: str) -> None:
    started, cancelled = threading.Event(), threading.Event()

    async def run(cfg, ui) -> None:
        module = _ReportingModule("test.module", cfg, ui)
        module.started, module.cancelled = started, cancelled
        await module.run()

    monkeypatch.setitem(sys.modules, "privacypark.test.module", SimpleNamespace(__name__="test.module", run=run))
    ui = TextualUI(lambda: run_modules(workflow_config, ui))
    with caplog.at_level(logging.DEBUG):
        async with run_ui(ui) as pilot:
            assert await asyncio.to_thread(started.wait, 5)
            await pilot.press(key)
        await ui.wait_for_callback()
    assert cancelled.is_set()
    assert not ui.callback_thread.is_alive()
    assert ui.callback_error is None
    assert "Module test.module was cancelled" in caplog.text
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


def _monitor_process(monitor, name: str, pid: int) -> None:
    monitor.register_process(run_id=name, generator_name="g", repetition=0, sample_name="s")
    monitor.mark_process_started(run_id=name, process_id=pid)


async def test_forced_exit() -> None:
    monitor = RuntimeMonitor()
    async with _child("sleep", "30") as running, _child("sleep", "30") as finished:
        _monitor_process(monitor, "running", running.pid)
        _monitor_process(monitor, "finished", finished.pid)
        monitor.mark_process_finished(run_id="finished", return_code=0)
        TextualUI(idle, monitor=monitor)._kill_worker_process_groups()
        assert await asyncio.wait_for(running.wait(), 5) == -signal.SIGKILL
        assert finished.returncode is None


def test_stale_pid(mocker) -> None:
    monitor = RuntimeMonitor()
    _monitor_process(monitor, "gone", 123)
    kill = mocker.patch("privacypark.ui.textual.os.killpg", side_effect=ProcessLookupError)
    TextualUI(idle, monitor=monitor)._kill_worker_process_groups()
    kill.assert_called_once_with(123, signal.SIGKILL)


def test_heartbeat(caplog) -> None:
    monitor = RuntimeMonitor()
    _monitor_process(monitor, "run", 123)
    monitor.set_resource_source(lambda: ResourceSnapshot((), ("run", None), (), ()))
    with caplog.at_level(logging.INFO):
        TextualUI(idle, monitor=monitor)._log_heartbeat()
    assert "1 active worker(s), 1 free CPU slot(s)" in caplog.text
    assert "free host memory" in caplog.text


async def test_interactive_completion(monkeypatch) -> None:
    monkeypatch.setattr("privacypark.ui.textual.sys.stdin", SimpleNamespace(isatty=lambda: True))
    ready = threading.Event()
    finish = None

    async def callback() -> None:
        nonlocal finish
        finish = asyncio.Future()
        ready.set()
        await finish

    ui = TextualUI(callback)
    async with run_ui(ui) as pilot:
        assert await asyncio.to_thread(ready.wait, 5)
        ui.callback_loop.call_soon_threadsafe(finish.set_result, None)
        await join_callback(ui)
        await pilot.pause()
        assert ui.is_running
        assert ui.callback_error is None
        await pilot.press("q")


async def test_pending_tasks() -> None:
    cancelled = threading.Event()

    async def child() -> None:
        try:
            await idle()
        finally:
            cancelled.set()

    async def callback() -> None:
        task = asyncio.create_task(child())
        await asyncio.sleep(0)
        assert not task.done()

    ui = TextualUI(callback)
    try:
        ui.start_callback()
        loop = ui.callback_loop
        await join_callback(ui)
        assert cancelled.is_set()
        assert loop.is_closed()
    finally:
        await ui.wait_for_callback()
