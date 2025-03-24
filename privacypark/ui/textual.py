"""Textual UI implementation for PrivacyPark."""

import asyncio
import logging
import re
import threading

from textual.app import App
from textual.binding import Binding
from textual.events import Print
from textual.widgets import Footer, Header, RichLog, Static, TabbedContent, Tree


# Configure logging
log = logging.getLogger(__name__)


class ModuleProgress(Static):
    """Right panel widget that displays all modules and their progress."""

    tree = Tree("Modules")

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


class TextualUI(App):
    """Textual application UI with one right panel (module_progress)."""

    CSS = """
    #main-container {
        width: 100%;
        height: 100%;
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

    def call_callback_once(self):
        if not self.callback_called:
            self.callback_called = True
            # Run the callback in a new thread to avoid blocking the UI
            thread = threading.Thread(
                target=lambda: asyncio.run_coroutine_threadsafe(self.callback(), self.running_loop)
            )
            thread.daemon = True  # Make thread exit when main program exits
            thread.start()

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

    async def update_status(self, module: str, status: str) -> None:
        await self.module_progress.update_status(module, status)

    async def update_task(self, module: str, task: str, progress: int, total: int) -> None:
        await self.module_progress.update_task(module, task, progress, total)
