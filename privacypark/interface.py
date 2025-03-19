import asyncio
import logging
import re

from textual.app import App
from textual.binding import Binding
from textual.containers import Horizontal
from textual.events import Print
from textual.widgets import Footer, Header, RichLog, Static, Tree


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

    async def update_progress(
        self,
        module: str,
        task: str | None = None,
        progress: int | None = None,
        total: int | None = None,
        status: str | None = None,
    ) -> None:
        # Create module node if it doesn't exist
        if module not in self.modules:
            node = self.tree.root.add(f"[bold]{module}[/bold]", expand=True)
            self.modules[module] = {"node": node, "tasks": {}}

        module_node = self.modules[module]["node"]

        # Update module status if provided
        if status:
            style = {"inprogress": "bold", "complete": "bold green", "failed": "bold red"}.get(status, "bold")
            module_node.label = f"[{style}]{module}[/{style}]"
            module_node.refresh()

        # Update task progress if all required parameters are provided
        if task and progress is not None and total is not None:
            tasks = self.modules[module]["tasks"]
            if task not in tasks:
                tasks[task] = module_node.add_leaf(task)

            task_node = tasks[task]
            task_node.label = (
                f"[green]{task} ({progress}/{total})[/green]" if progress >= total else f"{task} ({progress}/{total})"
            )
            task_node.refresh()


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

    #output-log {
        width: 70%;
        height: 100%;
    }

    #module-progress {
        width: 30%;
        height: 100%;
        overflow-y: auto;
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
            self.running_loop = asyncio.get_event_loop()
            task = self.running_loop.create_task(self.callback())

    def compose(self):
        """Define the widget composition."""
        yield Header()

        with Horizontal(id="main-container"):
            self.output_log = PrintLog(markup=True, id="output-log")
            yield self.output_log
            self.module_progress = ModuleProgress(id="module-progress")
            yield self.module_progress

        yield Footer()

        self.running_loop = asyncio.get_event_loop()
        self.call_callback_once()

    async def update_progress(
        self,
        module: str,
        task: str | None = None,
        progress: int | None = None,
        total: int | None = None,
        status: str | None = None,
    ) -> None:
        await self.module_progress.update_progress(
            module=module, task=task, progress=progress, total=total, status=status
        )
