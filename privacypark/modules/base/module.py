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

    def __init__(self, name: str, cfg: WorkflowConfig, ui: "UIType"):
        self.name = name
        self.cfg = cfg
        self.ui = ui
        self.logger = logging.getLogger(f"privacypark.modules.{name}")

    @abstractmethod
    async def run(self):
        pass

    async def update_status(self, status: str):
        """Update the module status in the UI.

        Args:
            status: The new status ("inprogress", "complete", or "failed")
        """
        if self.ui:
            ui_loop = self.ui.running_loop
            asyncio.run_coroutine_threadsafe(self.ui.update_status(self.name, status), ui_loop)
        else:
            self.logger.info("Module %s is %s", self.name, status)

    async def update_task(self, task: str, progress: int, total: int):
        """ Update a task's progress in the UI. """
        if self.ui:
            ui_loop = self.ui.running_loop
            asyncio.run_coroutine_threadsafe(self.ui.update_task(self.name, task, progress, total), ui_loop)
        else:
            self.logger.info("Module %s: %s %d/%d", self.name, task, progress, total)

    async def _collect_futures_with_progress(self, futures, task_name) -> None | list:
        results = []
        await self.update_task(task_name, 0, len(futures))
        for i, future in enumerate(asyncio.as_completed(futures)):
            try:
                result = await future
                results.append(result)
            except Exception as e:  # noqa: PERF203
                self.logger.exception("Error in task %s: %s", task_name, e)
                await self.update_status("failed")
                return None
            finally:
                await self.update_task(task_name, i + 1, len(futures))
        return results
