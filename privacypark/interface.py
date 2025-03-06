import asyncio
import logging
import re

from textual.app import App
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalGroup, Vertical, HorizontalGroup, Center
from textual.events import Print
from textual.widgets import Footer, Header, Log, ProgressBar, Static, RichLog


# Configure logging
log = logging.getLogger(__name__)

class TaskWidget(HorizontalGroup):
    """Widget displaying a task name and progress bar."""

    DEFAULT_CSS = """
    TaskWidget {
        width: 100%;
        layout: horizontal;
    }
    TaskWidget Static {
        width: auto;
        margin-right: 1;
    }
    TaskWidget ProgressBar {
        width: auto;
    }
    """

    def __init__(self, task_name: str, progress: int, total: int, **kwargs):
        super().__init__(**kwargs)
        self.task_name = task_name
        self.progress = progress
        self.total = total
        self.progress_bar = ProgressBar(total=self.total, show_eta=False)

    def compose(self):
        yield Static("├─")
        yield self.progress_bar
        yield Static(self.task_name)

    async def update_progress(self, progress: int, total: int):
        self.progress = progress
        self.total = total
        self.progress_bar.update(total=total, progress=progress)


class ModuleContainer(VerticalGroup):
    """Container for a module. Displays a dynamic header (with a spinner for inprogress)
    and a list of task widgets."""

    def __init__(self, module: str, **kwargs):
        super().__init__(**kwargs)
        self.module = module
        self.task_widgets: dict[str, TaskWidget] = {}
        self.status = "inprogress"  # Status can be "inprogress", "complete", or "failed"
        self._pending_tasks = []  # Store pending tasks (task, progress, total)
        self.task_container = None
        self.header: Static = Static(self.module)
        self._lock = asyncio.Lock()

    @property
    def unique_id(self):
        module_name = str(hash(self.module))
        return f"module-{module_name}"

    def compose(self):
        yield self.header

        # Create the task container
        self.task_container = VerticalGroup(id=f"{self.unique_id}-tasks")
        yield self.task_container

    def on_mount(self) -> None:
        """Mount any pending tasks once the container is mounted."""
        self.run_worker(self._process_pending_tasks)

    async def _process_pending_tasks(self):
        """Process any tasks that were added before the container was mounted."""
        async with self._lock:
            for task, progress, total in self._pending_tasks:
                try:
                    task_widget = TaskWidget(task, progress, total)
                    self.task_widgets[task] = task_widget
                    await self.task_container.mount(task_widget)
                except Exception as e:
                    log.exception("Error processing pending task %s: %s", task, e)
            self._pending_tasks = []

    async def update_task(self, task: str, progress: int, total: int):
        async with self._lock:
            if task in self.task_widgets:
                await self.task_widgets[task].update_progress(progress, total)
            elif self.task_container and self.task_container.is_mounted:
                task_widget = TaskWidget(task, progress, total)
                self.task_widgets[task] = task_widget
                await self.task_container.mount(task_widget)
            else:
                # Otherwise, queue it for later
                self._pending_tasks.append((task, progress, total))

    async def update_status(self, status: str):
        pass



class ModuleProgress(Container):
    """Right panel widget which automatically adds modules and tasks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.modules: dict[str, ModuleContainer] = {}

    async def update_task_progress(self, module: str, task: str, progress: int, total: int):
        """Update the task under the given module. Create module section if needed."""
        if module not in self.modules:
            mod_container = ModuleContainer(module)
            self.modules[module] = mod_container
            await self.mount(mod_container)
        await self.modules[module].update_task(task, progress, total)

    async def update_module(self, module: str, status: str):
        """Update the status of the given module."""
        if module not in self.modules:
            mod_container = ModuleContainer(module)
            self.modules[module] = mod_container
            await self.mount(mod_container)
        await self.modules[module].update_status(status)


class PrintLog(RichLog):
    def on_mount(self) -> None:
        self.begin_capture_print()

    def on_print(self, event: Print) -> None:
        clean_text =  re.sub(r"\x1b\[[0-9;]*m", "", event.text)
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
        # Modules and tasks will be added dynamically
        self.module_progress = ModuleProgress(id="module-progress")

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

        # Use a unique ID or omit the ID if not needed.
        with Horizontal(id="main-container"):
            self.output_log = PrintLog(markup=True, id="output-log")
            # self.output_log.begin_capture_print()
            yield self.output_log
            yield self.module_progress

        yield Footer()

        print("test! "*100)
        self.running_loop = asyncio.get_event_loop()
        self.call_callback_once()

    async def update_task(self, module: str, task: str, progress: int, total: int):
        """
        API method for updating a task's progress.
        This method automatically adds modules/tasks as needed.
        """
        await self.module_progress.update_task_progress(module, task, progress, total)

    async def update_module(self, module: str, status: str):
        """
        API method for updating a module's status.
        This method automatically adds modules as needed.
        """
        await self.module_progress.update_module(module, status)
