"""Textual UI implementation for PrivacyPark."""

import asyncio
import contextlib
import logging
import re
import threading

from typing import ClassVar

from textual.app import App
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.events import Print
from textual.widgets import DataTable, Footer, Header, RichLog, Static, TabbedContent, TabPane, Tree

from privacypark.modules.base.progress import TaskProgress
from privacypark.ui.runtime import (
    CPU_COLUMNS,
    GPU_COLUMNS,
    QUEUE_COLUMNS,
    RUNTIME_COLUMNS,
    MonitorLogHandler,
    cpu_rows,
    gpu_rows,
    queue_rows,
    render_log_view,
    render_queue_summary,
    render_resource_summary,
    render_runtime_summary,
    runtime_rows,
)


# Configure logging
log = logging.getLogger(__name__)


class ModuleProgress(Static):
    """Right panel widget that displays all modules and their progress."""

    STATUS_STYLES: ClassVar[dict[str, str]] = {"inprogress": "bold", "complete": "bold green", "failed": "bold red"}
    tree: Tree = Tree("Modules")  # pyrefly: ignore[bad-override]  # shadows Static.tree property by design

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.modules = {}

    def compose(self):
        yield self.tree

    def on_mount(self) -> None:
        self.tree.root.expand_all()

    def get_module(self, module_name: str) -> dict:
        if module_name not in self.modules:
            node = self.tree.root.add(f"[bold]{module_name}[/bold]", expand=True)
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


class PrintLog(RichLog):
    def on_mount(self) -> None:
        self.begin_capture_print()

    def on_print(self, event: Print) -> None:
        clean_text = re.sub(r"\x1b\[[0-9;]*m", "", event.text)
        self.write(clean_text)


class TextualUI(App):
    """Textual application UI with one right panel (module_progress)."""

    CSS = """
    #main-container {
        width: 100%;
        height: 100%;
    }

    .section-header {
        text-align: center;
        background: $accent;
        color: $text;
        padding: 0;
        text-style: bold;
    }

    .section-block {
        height: 50%;
        width: 100%;
    }

    .summary {
        color: $text-muted;
        padding: 0 1;
    }

    .table-label {
        text-style: bold;
        padding: 1 1 0 1;
    }

    DataTable {
        height: auto;
        max-height: 100%;
        margin-bottom: 1;
    }
    """

    TITLE = "🦕 PrivacyPark 🦖"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, callback, *, monitor=None, **kwargs):
        super().__init__(**kwargs)
        self.theme = "nord"
        self.callback_called = False
        self.callback = callback
        self.callback_thread = None
        self.callback_loop: asyncio.AbstractEventLoop | None = None
        self.callback_task: asyncio.Task | None = None
        self.running_loop = None
        self.monitor = monitor
        self.callback_error: BaseException | None = None
        self._monitor_log_handler = None
        self._task_update_lock = threading.Lock()

    def _cleanup_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Clean up and close an event loop properly."""
        pending_tasks = asyncio.all_tasks(loop)
        if pending_tasks:
            log.warning("Cancelling %d pending tasks before shutting down", len(pending_tasks))
            for task in pending_tasks:
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                loop.run_until_complete(asyncio.gather(*pending_tasks, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()

    def call_callback_once(self):
        if self.callback_called:
            return
        self.callback_called = True

        def run_callback() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.callback_loop = loop
            task = loop.create_task(self.callback())
            self.callback_task = task
            try:
                loop.run_until_complete(task)
            except asyncio.CancelledError:
                log.info("Callback was cancelled")
            except Exception as exc:
                log.exception("Error in callback")
                self.callback_error = exc
            finally:
                self.callback_loop = None
                self.callback_task = None
                self._cleanup_event_loop(loop)

        self.callback_thread = threading.Thread(target=run_callback, daemon=True)
        self.callback_thread.start()

    def _shutdown_callback_thread(self, timeout: float = 10.0) -> None:
        """Cancel the worker-loop task and wait for the daemon thread to unwind."""
        loop = self.callback_loop
        task = self.callback_task
        if loop is not None and task is not None and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)
        thread = self.callback_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                log.warning("Worker thread still alive after %.0fs; subprocesses may not be fully terminated", timeout)

    def compose(self):
        """Define the widget composition."""
        yield Header()

        self.module_progress = ModuleProgress(id="module-progress")
        self.output_log = PrintLog(markup=True, id="output-log")
        self.app_log_view = Static(id="app-log-view")

        self.runtime_summary = Static(classes="summary", id="runtime-summary")
        self.runtime_table = DataTable(id="runtime-table", zebra_stripes=True, cursor_type="row")
        self.resource_summary = Static(classes="summary", id="resource-summary")
        self.gpu_table = DataTable(id="gpu-table", zebra_stripes=True, cursor_type="row")
        self.cpu_table = DataTable(id="cpu-table", zebra_stripes=True, cursor_type="row")
        self.queue_summary = Static(classes="summary", id="queue-summary")
        self.queue_table = DataTable(id="queue-table", zebra_stripes=True, cursor_type="row")

        with TabbedContent():
            with TabPane("Progress", id="tab-progress"):
                yield self.module_progress
            with TabPane("Runtime", id="tab-runtime"), VerticalScroll():
                yield self.runtime_summary
                yield self.runtime_table
            with TabPane("Resources", id="tab-resources"), VerticalScroll():
                yield self.resource_summary
                yield Static("GPUs", classes="table-label")
                yield self.gpu_table
                yield Static("CPU slots", classes="table-label")
                yield self.cpu_table
            with TabPane("Queue", id="tab-queue"), VerticalScroll():
                yield self.queue_summary
                yield self.queue_table
            with TabPane("Activity", id="tab-activity"), VerticalScroll():
                yield self.app_log_view
            with TabPane("Logs", id="tab-logs"):
                yield self.output_log

        yield Footer()

        self.running_loop = asyncio.get_event_loop()
        self.call_callback_once()

    def on_mount(self) -> None:
        """Start runtime telemetry rendering once the monitor is available."""
        self.runtime_table.add_columns(*RUNTIME_COLUMNS)
        self.gpu_table.add_columns(*GPU_COLUMNS)
        self.cpu_table.add_columns(*CPU_COLUMNS)
        self.queue_table.add_columns(*QUEUE_COLUMNS)
        if self.monitor is None:
            return
        self._monitor_log_handler = MonitorLogHandler(self.monitor)
        self._monitor_log_handler.setFormatter(logging.Formatter("%(message)s"))
        logging.getLogger("privacypark").addHandler(self._monitor_log_handler)
        self.set_interval(1.0, self._refresh_runtime)
        self._refresh_runtime()

    def _refresh_runtime(self) -> None:
        """Render the latest runtime snapshot into the monitor-backed tabs."""
        if self.monitor is None:
            return
        snapshot = self.monitor.snapshot()

        self.runtime_summary.update(render_runtime_summary(snapshot))
        self._fill_table(self.runtime_table, runtime_rows(snapshot))

        self.resource_summary.update(render_resource_summary(snapshot))
        self._fill_table(self.gpu_table, gpu_rows(snapshot))
        self._fill_table(self.cpu_table, cpu_rows(snapshot))

        self.queue_summary.update(render_queue_summary(snapshot))
        self._fill_table(self.queue_table, queue_rows(snapshot))

        self.app_log_view.update(render_log_view(snapshot, ("application", "")))

    @staticmethod
    def _fill_table(table: DataTable, rows: list) -> None:
        """Replace a table's rows, preserving its columns."""
        table.clear()
        if rows:
            table.add_rows(rows)

    def on_unmount(self) -> None:
        """Handle application shutdown gracefully."""
        if self._monitor_log_handler is not None:
            logging.getLogger("privacypark").removeHandler(self._monitor_log_handler)
            self._monitor_log_handler = None

        # Cooperatively stop the worker loop so in-flight generator subprocesses are terminated
        # rather than orphaned when the daemon thread is killed at process exit.
        self._shutdown_callback_thread()

        # Cancel any pending tasks in the main event loop
        if self.running_loop and not self.running_loop.is_closed():
            pending_tasks = asyncio.all_tasks(self.running_loop)
            for task in pending_tasks:
                if not task.done() and task != asyncio.current_task():
                    task.cancel()

    async def update_status(self, module: str, status: str) -> None:
        await self.module_progress.update_status(module, status)

    async def update_task(self, module: str, task: str, progress: TaskProgress) -> None:
        await self.module_progress.update_task(module, task, progress)
