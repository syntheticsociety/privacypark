"""Base module class for privacypark modules."""

from abc import ABC, abstractmethod
import asyncio
import logging
import typing

from privacypark.datatypes import WorkflowConfig


if typing.TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI
    UIType = TextualUI | None


class AbstractModule(ABC):
    """Base class for all privacypark modules."""

    def __init__(self, name: str, cfg: WorkflowConfig, ui: UIType):
        self.name = name
        self.cfg = cfg
        self.ui = ui
        self.logger = logging.getLogger(f"privacypark.modules.{name}")

    @abstractmethod
    async def run(self, config: WorkflowConfig, ui=None):
        """Run the module with the given configuration.

        Args:
            config: The workflow configuration
            ui: Optional UI instance for progress reporting
        """

    async def update_status(self, status: str, ui=None):
        """Update the module status in the UI.

        Args:
            status: The new status ("inprogress", "complete", or "failed")
            ui: The UI instance
        """
        if ui:
            await ui.update_status(self.name, status)
        else:
            self.logger.info("Module %s is %s", self.name, status)

    async def update_task(self, task: str, progress: int, total: int, ui=None):
        """Update a task's progress in the UI.

        Args:
            task: The task name
            progress: Current progress value
            total: Total progress value
            ui: The UI instance
        """
        if ui:
            await ui.update_task(self.name, task, progress, total)
        else:
            self.logger.info("Module %s: %s %d/%d", self.name, task, progress, total)

    async def _collect_futures_with_progress(self, futures, task_name):
        results = []
        await self.update_task(task_name, 0, len(futures), self.ui)
        for i, future in enumerate(asyncio.as_completed(futures)):
            results.append(await future)
            await self.update_task(task_name, i + 1, len(futures), self.ui)
        return results
