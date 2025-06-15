"""Textual UI implementation for PrivacyPark."""

import asyncio
import contextlib
import logging
import re
import threading

from ray.util.state import get_log, list_actors, summarize_tasks
from ray.util.state.exception import RayStateApiException
from textual.app import App
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Print
from textual.widgets import DataTable, Footer, Header, RichLog, Static, TabbedContent, Tree


# Configure logging
log = logging.getLogger(__name__)


def get_task_summary():
    # namedtuple for running/pending tasks
    from typing import NamedTuple

    NT = NamedTuple("Task", func_or_class_name=str, type=str, state=str, count=int)  # noqa: UP014

    try:
        summary_data = summarize_tasks()
    except (RayStateApiException, ConnectionError) as e:
        return [NT("Error fetching task data", str(e), "", "")], 0, 0, 0
    else:
        cluster = summary_data.get("cluster", {})

        running_pending_tasks = [
            NT(details.get("func_or_class_name", "Unknown"), details.get("type", "Unknown"), state, count)
            for details in cluster.get("summary", {}).values()
            for state, count in details.get("state_counts", {}).items()
            if state != "FINISHED"
        ]
        nb_running_tasks = sum(count for _, _, state, count in running_pending_tasks if state == "RUNNING")
        nb_pending_tasks = sum(
            count for _, _, state, count in running_pending_tasks if state == "PENDING_NODE_ASSIGNMENT"
        )
        total_all_tasks = cluster.get("total_tasks", 0) + cluster.get("total_actor_tasks", 0)

        return running_pending_tasks, nb_running_tasks, nb_pending_tasks, total_all_tasks


class ModuleProgress(Static):
    """Right panel widget that displays all modules and their progress."""

    tree: Tree = Tree("Modules")

    def compose(self):
        self.modules = {}
        yield self.tree

    def on_mount(self) -> None:
        self.tree.root.expand_all()

    def get_module(self, module_name: str):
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

    async def update_task(self, module: str, task: str, progress: int, total: int) -> None:
        task_node = self.get_task(task, module)
        task_node.label = (
            f"[green]{task} ({progress}/{total})[/green]" if progress >= total else f"{task} ({progress}/{total})"
        )
        task_node.refresh()

    async def update_status(self, module: str, status: str) -> None:
        module_node = self.get_module(module)["node"]
        style = {"inprogress": "bold", "complete": "bold green", "failed": "bold red"}.get(status, "bold")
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

    def update_data(self) -> None:
        """Update all Ray data."""
        self.update_task_summary()
        self.update_actors_list()

    def update_task_summary(self) -> None:
        """Update the task summary table with data from Ray."""
        self.task_summary.clear()

        if not self.task_summary.columns:
            self.task_summary.add_columns("Function", "Type", "State", "Count")

        running_pending_tasks, nb_running_tasks, nb_pending_tasks, total_all_tasks = get_task_summary()

        for func, task_type, state, count in running_pending_tasks:
            self.task_summary.add_row(func, task_type, state, str(count))

        header = self.query_one("#ray-left-panel .section-header", Static)
        header.update(f"Task Summary ({nb_running_tasks} running, {nb_pending_tasks} pending, {total_all_tasks} total)")

    def update_actors_list(self) -> None:
        """Update the actors table with data from Ray."""
        self.actors_table.clear()

        if not self.actors_table.columns:
            self.actors_table.add_columns("ID", "Class", "State", "Name", "PID", "Node")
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
            self.actor_logs.clear()
            self.actor_logs.write(f"[bold red]Error selecting actor:[/bold red]\n\n{e}")

    async def show_actor_logs(self, actor_id: str) -> None:
        """Show logs for the selected actor."""
        self.actor_logs.clear()
        try:
            recent_logs = list(get_log(actor_id=actor_id, tail=100))
        except RayStateApiException as e:
            self.actor_logs.write(f"[bold red]Error fetching logs for actor {actor_id}:[/bold red]\n\n{e}")
        else:
            self.actor_logs.write(f"[bold]Logs for actor {actor_id}:[/bold]\n\n")
            if len(recent_logs) > 0:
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

    def call_callback_once(self):
        if not self.callback_called:
            self.callback_called = True

            def run_callback() -> None:
                try:
                    # Create a new event loop for the callback thread
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)

                    try:
                        # Run the callback in the new event loop
                        loop.run_until_complete(self.callback())
                    except asyncio.CancelledError:
                        log.info("Callback was cancelled")
                    except Exception:
                        log.exception("Error in callback")
                    finally:
                        # Properly clean up pending tasks before closing the loop
                        pending_tasks = asyncio.all_tasks(loop)
                        if pending_tasks:
                            log.warning(f"Cancelling {len(pending_tasks)} pending tasks before shutting down")
                            for task in pending_tasks:
                                task.cancel()

                            # Give tasks a chance to handle cancellation
                            with contextlib.suppress(asyncio.CancelledError):
                                loop.run_until_complete(asyncio.gather(*pending_tasks, return_exceptions=True))

                        # Close the loop properly
                        loop.run_until_complete(loop.shutdown_asyncgens())
                        loop.close()
                except Exception:
                    log.exception("Fatal error in callback thread")

            # Create and start the callback thread
            self.callback_thread = threading.Thread(target=run_callback)
            self.callback_thread.daemon = True  # Make thread exit when main program exits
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

    async def update_task(self, module: str, task: str, progress: int, total: int) -> None:
        await self.module_progress.update_task(module, task, progress, total)
