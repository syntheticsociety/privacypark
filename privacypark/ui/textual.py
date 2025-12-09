"""Textual UI implementation for PrivacyPark."""

import asyncio
import contextlib
import logging
import re
import threading

from ray.util.state import get_log, list_actors
from ray.util.state.exception import RayStateApiException
from textual.app import App
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Print
from textual.widgets import DataTable, Footer, Header, RichLog, Static, TabbedContent, Tree

from privacypark.modules.base.progress import TaskProgress
from privacypark.modules.base.ray_utils import get_task_summary


# Configure logging
log = logging.getLogger(__name__)


class ModuleProgress(Static):
    """Right panel widget that displays all modules and their progress."""

    STATUS_STYLES = {"inprogress": "bold", "complete": "bold green", "failed": "bold red"}
    tree: Tree = Tree("Modules")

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
        task_node.label = (
            f"[{color}]{task}[/{color}] [{status}]" if color else f"{task} [{status}]"
        )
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


class RayClusterView(Static):
    """Widget to display Ray cluster information and actor logs."""

    def compose(self):
        with Horizontal():
            with Vertical(id="ray-left-panel"):
                with Vertical(id="task-summary-block", classes="section-block"):
                    yield Static("Task Summary", classes="section-header")
                    self.task_summary = DataTable(id="task-summary-table")
                    yield self.task_summary

                with Vertical(id="actors-block", classes="section-block"):
                    yield Static("Actors", classes="section-header")
                    self.actors_table = DataTable(id="actors-table")
                    yield self.actors_table

            with Vertical(id="ray-right-panel"):
                yield Static("Actor Logs", classes="section-header")
                self.actor_logs = RichLog(id="actor-logs", markup=True)
                yield self.actor_logs

    def on_mount(self) -> None:
        self.set_interval(5, self.update_data)

    def _init_table(self, table: DataTable, *columns: str) -> None:
        """Initialize table with columns if not already set up."""
        if not table.columns:
            table.add_columns(*columns)

    def _show_error(self, widget: RichLog, title: str, error: Exception) -> None:
        """Display an error message in a RichLog widget."""
        widget.clear()
        widget.write(f"[bold red]{title}[/bold red]\n\n{error}")

    def update_data(self) -> None:
        """Update all Ray data."""
        self.update_task_summary()
        self.update_actors_list()

    def update_task_summary(self) -> None:
        """Update the task summary table with data from Ray."""
        self.task_summary.clear()
        self._init_table(self.task_summary, "Function", "Type", "State", "Count")

        summary = get_task_summary()

        for task in summary.tasks:
            self.task_summary.add_row(task.func_or_class_name, task.type, task.state, str(task.count))

        header = self.query_one("#ray-left-panel .section-header", Static)
        header.update(f"Task Summary ({summary.running} running, {summary.pending} pending, {summary.total} total)")

    def update_actors_list(self) -> None:
        """Update the actors table with data from Ray."""
        self.actors_table.clear()
        self._init_table(self.actors_table, "ID", "Class", "State", "Name", "PID", "Node")
        if not self.actors_table.cursor_type:
            self.actors_table.cursor_type = "row"

        try:
            actors = list_actors()
        except (RayStateApiException, ConnectionError) as e:
            self.actors_table.add_row("Error", str(e), "", "", "", "")
        else:
            for actor in actors:
                if actor.state != "DEAD":
                    self.actors_table.add_row(
                        f"{str(actor.actor_id)[:8]}...",
                        actor.class_name,
                        actor.state,
                        actor.name or "-",
                        str(actor.pid),
                        f"{str(actor.node_id)[:8]}...",
                    )

    async def on_data_table_row_selected(self, event) -> None:
        """Handle actor selection to show logs."""
        if event.data_table.id != "actors-table":
            return

        try:
            if (row_idx := event.cursor_row) >= 0 and row_idx < self.actors_table.row_count:
                actors = list_actors()
                if row_idx < len(actors):
                    await self.show_actor_logs(actors[row_idx].actor_id)
        except Exception as e:
            self._show_error(self.actor_logs, "Error selecting actor:", e)

    async def show_actor_logs(self, actor_id: str) -> None:
        """Show logs for the selected actor."""
        self.actor_logs.clear()
        try:
            recent_logs = list(get_log(actor_id=actor_id, tail=100))
        except RayStateApiException as e:
            self._show_error(self.actor_logs, f"Error fetching logs for actor {actor_id}:", e)
            return

        self.actor_logs.write(f"[bold]Logs for actor {actor_id}:[/bold]\n\n")
        if recent_logs:
            self.actor_logs.write("\n".join(recent_logs))
        else:
            self.actor_logs.write("[italic]No logs available for this actor[/italic]")


class TextualUI(App):
    """Textual application UI with one right panel (module_progress)."""

    CSS = """
    #main-container {
        width: 100%;
        height: 100%;
    }

    #ray-left-panel {
        width: 60%;
        height: 100%;
        margin-right: 1;
    }

    #ray-right-panel {
        width: 40%;
        height: 100%;
        margin-left: 1;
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

    #task-summary-table, #actors-table {
        width: 100%;
        height: 1fr;
        padding-bottom: 1;
    }

    #actor-logs {
        height: 100%;
        overflow-y: scroll;
    }
    """

    TITLE = "🦕 PrivacyPark 🦖"
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, callback, **kwargs):
        super().__init__(**kwargs)
        self.theme = "nord"
        self.callback_called = False
        self.callback = callback
        self.callback_thread = None
        self.running_loop = None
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
            try:
                loop.run_until_complete(self.callback())
            except asyncio.CancelledError:
                log.info("Callback was cancelled")
            except Exception:
                log.exception("Error in callback")
            finally:
                self._cleanup_event_loop(loop)

        self.callback_thread = threading.Thread(target=run_callback, daemon=True)
        self.callback_thread.start()

    def compose(self):
        """Define the widget composition."""
        yield Header()

        with TabbedContent("Progress", "Logs", "Ray Cluster"):
            self.module_progress = ModuleProgress(id="module-progress")
            yield self.module_progress
            self.output_log = PrintLog(markup=True, id="output-log")
            yield self.output_log
            self.ray_cluster_view = RayClusterView(id="ray-cluster-view")
            yield self.ray_cluster_view

        yield Footer()

        self.running_loop = asyncio.get_event_loop()
        self.call_callback_once()

    def on_unmount(self) -> None:
        """Handle application shutdown gracefully."""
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
