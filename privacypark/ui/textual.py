"""Textual UI implementation for PrivacyPark."""

import asyncio
import contextlib
import logging
import re
import threading

from textual.app import App
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Print
from textual.widgets import DataTable, Footer, Header, RichLog, Static, TabbedContent, Tree

from privacypark.modules.base.progress import TaskProgress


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

        with TabbedContent("Progress", "Logs"):
            self.module_progress = ModuleProgress(id="module-progress")
            yield self.module_progress
            self.output_log = PrintLog(markup=True, id="output-log")
            yield self.output_log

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
