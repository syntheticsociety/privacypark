"""Base module class for privacypark modules."""

import asyncio
import logging
import typing

from abc import ABC, abstractmethod
from collections.abc import Awaitable

from privacypark.core.exceptions import ExceptionGroup, is_expected_failure
from privacypark.datatypes import WorkflowConfig
from privacypark.modules.base.progress import TaskProgress


if typing.TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI

    UIType = TextualUI | None


class AbstractModule(ABC):
    """Base class for all privacypark modules."""

    def __init__(self, name: str, cfg: WorkflowConfig, ui: "UIType"):
        self.name = name
        self.cfg = cfg
        self.ui = ui
        self.logger = logging.getLogger(f"privacypark.modules.{name.removeprefix('privacypark.modules.')}")

    @abstractmethod
    async def run(self) -> typing.Any:
        pass

    async def update_status(self, status: str):
        """Update the module status in the UI.

        Args:
            status: The new status ("inprogress", "complete", or "failed")
        """
        if self.ui is None or not await self.ui.dispatch_update(self.ui.update_status(self.name, status)):
            self.logger.info("Module %s is %s", self.name, status)

    async def update_task(self, task: str, progress: TaskProgress):
        """Update a task's progress in the UI."""
        if self.ui is None or not await self.ui.dispatch_update(self.ui.update_task(self.name, task, progress)):
            self.logger.info("Module %s: %s [%s]", self.name, task, progress.format_status_plain())

    async def _collect_futures_with_progress(self, futures: list[Awaitable], task_name: str) -> list:
        results = []
        errors: list[Exception] = []
        success_count = 0
        failure_count = 0
        total = len(futures)

        # Initial state: 0 success, 0 failure, all running
        progress = TaskProgress(success=0, failure=0, running=total, total=total)
        await self.update_task(task_name, progress)

        for future in asyncio.as_completed(futures):
            try:
                result = await future
                results.append(result)
                success_count += 1
                self.logger.debug("Task %s completed successfully (%d/%d)", task_name, success_count, total)
            except Exception as exc:  # noqa: PERF203
                if is_expected_failure(exc):
                    self.logger.error("Error in task %s: %s", task_name, exc)  # noqa: TRY400 - stack adds nothing
                else:
                    self.logger.exception("Error in task %s", task_name)
                errors.append(exc)
                failure_count += 1
            finally:
                # Update progress with current counts
                progress = TaskProgress(
                    success=success_count,
                    failure=failure_count,
                    running=total - success_count - failure_count,
                    total=total,
                )
                await self.update_task(task_name, progress)

        # Raise if any tasks failed
        if progress.has_failures:
            self.logger.error("Tasks failed for %s: %d/%d failed", task_name, progress.failure, progress.total)
            await self.update_status("failed")

            msg = f"Task '{task_name}' failed: {progress.failure}/{progress.total} subtasks failed"
            cause: Exception = errors[0] if len(errors) == 1 else ExceptionGroup(msg, errors)
            raise RuntimeError(msg) from cause

        return results
