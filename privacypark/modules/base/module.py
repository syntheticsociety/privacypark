"""Base module class for privacypark modules."""

import asyncio
import logging
import typing

from abc import ABC, abstractmethod
from collections.abc import Awaitable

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
        if self.ui and self.ui.running_loop:
            asyncio.run_coroutine_threadsafe(self.ui.update_status(self.name, status), self.ui.running_loop)
        else:
            self.logger.info("Module %s is %s", self.name, status)

    async def update_task(self, task: str, progress: int, total: int):
        """Update a task's progress in the UI."""
        if self.ui and self.ui.running_loop:
            asyncio.run_coroutine_threadsafe(
                self.ui.update_task(self.name, task, progress, total), self.ui.running_loop
            )
        else:
            self.logger.info("Module %s: %s %d/%d", self.name, task, progress, total)

    async def _collect_futures_with_progress(self, futures: list[Awaitable], task_name: str) -> list:
        results = []
        error_count = 0
        await self.update_task(task_name, 0, len(futures))

        for i, future in enumerate(asyncio.as_completed(futures)):
            try:
                result = await future
                results.append(result)
                self.logger.debug("Task %s completed successfully (%d/%d)", task_name, i + 1, len(futures))
            except Exception:
                self.logger.exception("Error in task %s (%d/%d)", task_name, i + 1, len(futures))
                error_count += 1
                # Continue processing other tasks instead of failing immediately
            finally:
                await self.update_task(task_name, i + 1, len(futures))

        # Raise if any tasks failed
        if error_count > 0:
            self.logger.error("Tasks failed for %s: %d/%d failed", task_name, error_count, len(futures))
            await self.update_status("failed")

            msg = f"Task '{task_name}' failed: {error_count}/{len(futures)} subtasks failed"
            raise RuntimeError(msg)

        return results
