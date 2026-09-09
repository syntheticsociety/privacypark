"""Textual UI implementation for PrivacyPark."""

import asyncio
import contextlib
import logging
import os
import re
import signal
import sys
import threading

from collections.abc import Callable, Coroutine
from typing import Any, ClassVar

from rich.text import Text
from textual.app import App
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.events import Print
from textual.widgets import DataTable, Footer, Header, RichLog, Static, TabbedContent, TabPane, Tree

from privacypark.core.exceptions import is_expected_failure
from privacypark.generators.profiling import free_host_memory_mb
from privacypark.modules.base.progress import TaskProgress
from privacypark.ui.dispatch import dispatch
from privacypark.ui.runtime import (
    ACTIVE_STATUSES,
    QUEUE_COLUMNS,
    RESOURCE_COLUMNS,
    RUNTIME_COLUMNS,
    Cell,
    RuntimeSnapshot,
    View,
    queue_view,
    resource_view,
    runtime_view,
)


log = logging.getLogger(__name__)


class ModuleProgress(Static):
    """Show module and task progress."""

    STATUS_STYLES: ClassVar[dict[str, str]] = {"complete": "bold green", "failed": "bold red"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._module_tree = Tree("Modules")
        self.modules = {}

    def compose(self):
        yield self._module_tree

    def on_mount(self) -> None:
        self._module_tree.root.expand_all()

    def get_module(self, module_name: str) -> dict:
        if module_name not in self.modules:
            node = self._module_tree.root.add(f"[bold]{module_name}[/bold]", expand=True)
            self.modules[module_name] = {"node": node, "tasks": {}}
        return self.modules[module_name]

    def get_task(self, task_name: str, module_name: str):
        module = self.get_module(module_name)
        if task_name not in module["tasks"]:
            task_node = module["node"].add_leaf(task_name)
            module["tasks"][task_name] = task_node
        return module["tasks"][task_name]

    async def update_task(self, module: str, task: str, progress: TaskProgress) -> None:
        task_node = self.get_task(task, module)
        status = progress.format_status()
        color = "green" if progress.is_complete and not progress.has_failures else "red" if progress.is_complete else ""
        task_node.label = f"[{color}]{task}[/{color}] [{status}]" if color else f"{task} [{status}]"
        task_node.refresh()

    async def update_status(self, module: str, status: str) -> None:
        module_node = self.get_module(module)["node"]
        style = self.STATUS_STYLES.get(status, "bold")
        module_node.label = f"[{style}]{module}[/{style}]"
        module_node.refresh()


class ActivityView(RichLog):
    """Show logs and printed output."""

    def on_mount(self) -> None:
        self.begin_capture_print()

    def on_print(self, event: Print) -> None:
        text = re.sub(r"\x1b\[[0-9;]*m", "", event.text)
        self.write(text)


class SnapshotTable(Vertical):
    """Show a summary line and a table of rows."""

    DEFAULT_CSS = "SnapshotTable > DataTable { height: 1fr; }"

    def __init__(self, columns: tuple[str, ...], view: Callable[[RuntimeSnapshot], View], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._view = view
        self._summary = Static()
        self._table = DataTable(cursor_type="none")
        self._columns = self._table.add_columns(*columns)
        self._rows: dict[str, list[Cell]] = {}

    def compose(self):
        yield self._summary
        yield self._table

    def show(self, snapshot: RuntimeSnapshot) -> None:
        summary, rows = self._view(snapshot)
        self._summary.update(Text(summary, style="dim"))
        if [key for key, _ in rows] != list(self._rows):
            self._table.clear()
            for key, cells in rows:
                self._table.add_row(*cells, key=key)
        else:
            for key, cells in rows:
                for column, cell, shown in zip(self._columns, cells, self._rows[key], strict=True):
                    if cell != shown:
                        self._table.update_cell(key, column, cell, update_width=True)
        self._rows = dict(rows)


class TextualUI(App):
    """Terminal interface."""

    CSS = """
    TabbedContent {
        height: 1fr;
    }
    TabPane {
        height: 1fr;
    }
    #activity-view {
        height: 1fr;
    }
    """

    TITLE = "🦕 PrivacyPark 🦖"
    JOIN_TIMEOUT = 15.0
    HEARTBEAT_SECONDS = 60.0
    UPDATE_TIMEOUT = 5.0
    MAX_ACTIVITY_LINES = 2_000
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, callback, *, monitor=None, **kwargs):
        super().__init__(**kwargs)
        self.theme = "nord"
        self.callback = callback
        self.callback_thread = None
        self.callback_loop: asyncio.AbstractEventLoop | None = None
        self.callback_task: asyncio.Task | None = None
        self.running_loop = None
        self.monitor = monitor
        self.callback_error: BaseException | None = None
        self.closing = threading.Event()

    def _cleanup_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        pending_tasks = asyncio.all_tasks(loop)
        if pending_tasks:
            report = log.debug if self.closing.is_set() else log.warning
            report("Cancelling %d pending tasks before shutting down", len(pending_tasks))
            for task in pending_tasks:
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                loop.run_until_complete(asyncio.gather(*pending_tasks, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()

    def _is_interactive(self) -> bool:
        """Whether someone is at the keyboard to read the final screen and quit."""
        try:
            return sys.stdin is not None and sys.stdin.isatty()
        except ValueError:  # closed stream
            return False

    def _exit_when_unattended(self) -> None:
        """Close the UI once the work is done if nobody can press 'q'."""
        if self._is_interactive():
            return
        loop = self.running_loop
        if loop is not None and not loop.is_closed():
            log.info("Workflow finished and no terminal is attached; closing the interface")
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self.exit)

    def start_callback(self) -> None:
        loop = asyncio.new_event_loop()
        task = loop.create_task(self.callback())
        self.callback_loop = loop
        self.callback_task = task

        def run_callback() -> None:
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(task)
            except asyncio.CancelledError:
                log.info("Callback was cancelled")
            except BaseException as exc:  # BaseException to also record a cancelled run
                if is_expected_failure(exc):
                    log.error("Callback failed: %s", exc)  # noqa: TRY400 - no need to repeat again
                else:
                    log.exception("Callback failed")
                self.callback_error = exc
            finally:
                self._cleanup_event_loop(loop)
                self._exit_when_unattended()

        self.callback_thread = threading.Thread(target=run_callback)
        self.callback_thread.start()

    def _kill_worker_process_groups(self) -> None:
        """Kill every worker process group still alive, so that a forced exit does leave orphan workers behind."""
        if self.monitor is None:
            return
        for record in self.monitor.snapshot().processes:
            if record.process_id is None or record.finished_at is not None:
                continue
            log.warning("Killing worker process group %d (%s)", record.process_id, record.run_id)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(record.process_id, signal.SIGKILL)

    def _cancel_callback(self) -> None:
        self.closing.set()
        loop = self.callback_loop
        task = self.callback_task
        if loop is not None and task is not None and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)

    async def wait_for_callback(self) -> None:
        self._cancel_callback()
        thread = self.callback_thread
        if thread is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, self.JOIN_TIMEOUT)
            if thread.is_alive():
                log.warning("Still terminating workers... (forcing exit in %.0f s)", self.JOIN_TIMEOUT)
                await asyncio.to_thread(thread.join, self.JOIN_TIMEOUT)
                if thread.is_alive():
                    log.error("Workers did not terminate; forcing process exit")
                    self._kill_worker_process_groups()
                    logging.shutdown()
                    os._exit(1)
        self.callback_loop = None
        self.callback_task = None

    def compose(self):
        yield Header()

        self.module_progress = ModuleProgress(id="module-progress")
        self.activity_view = ActivityView(
            id="activity-view", wrap=True, auto_scroll=True, markup=False, max_lines=self.MAX_ACTIVITY_LINES
        )

        self.runtime_view = SnapshotTable(RUNTIME_COLUMNS, runtime_view, id="runtime-view")
        self.resource_view = SnapshotTable(RESOURCE_COLUMNS, resource_view, id="resource-view")
        self.queue_view = SnapshotTable(QUEUE_COLUMNS, queue_view, id="queue-view")

        self.tabs = TabbedContent()
        with self.tabs:
            with TabPane("Progress", id="tab-progress"):
                yield self.module_progress
            with TabPane("Runtime", id="tab-runtime"):
                yield self.runtime_view
            with TabPane("Resources", id="tab-resources"):
                yield self.resource_view
            with TabPane("Queue", id="tab-queue"):
                yield self.queue_view
            with TabPane("Activity", id="tab-activity"):
                yield self.activity_view

        yield Footer()

        self.running_loop = asyncio.get_event_loop()
        self.start_callback()

    def on_mount(self) -> None:
        if self.monitor is None:
            return
        self.set_interval(1.0, self._refresh_runtime)
        self._refresh_runtime()
        self.set_interval(self.HEARTBEAT_SECONDS, self._log_heartbeat)

    def _log_heartbeat(self) -> None:
        """Log a status line every HEARTBEAT_SECONDS. This helps debugging: if the run dies silently,
        we can now see the last line in the log with its final known state."""
        snapshot = self.monitor.snapshot()
        active = sum(record.status in ACTIVE_STATUSES for record in snapshot.processes)
        free_slots = sum(slot is None for slot in snapshot.resources.cpu_slots)
        memory = free_host_memory_mb()
        log.info(
            "Heartbeat: %d active worker(s), %d free CPU slot(s), %s free host memory",
            active,
            free_slots,
            "unknown" if memory is None else f"{memory} MiB",
        )

    def _refresh_runtime(self) -> None:
        if self.monitor is None:
            return
        views = {"tab-runtime": self.runtime_view, "tab-resources": self.resource_view, "tab-queue": self.queue_view}
        view = views.get(self.tabs.active)
        if view is not None:
            view.show(self.monitor.snapshot())

    def on_tabbed_content_tab_activated(self, _event: TabbedContent.TabActivated) -> None:
        self._refresh_runtime()

    def on_unmount(self) -> None:
        self.running_loop = None
        self._cancel_callback()

    async def dispatch_update(self, update: Coroutine[Any, Any, None]) -> bool:
        loop = self.running_loop
        if loop is None or self.closing.is_set():
            update.close()
            return False
        return await dispatch(loop, update, timeout=self.UPDATE_TIMEOUT)

    async def update_status(self, module: str, status: str) -> None:
        await self.module_progress.update_status(module, status)

    async def update_task(self, module: str, task: str, progress: TaskProgress) -> None:
        await self.module_progress.update_task(module, task, progress)
