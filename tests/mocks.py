"""Shared mock classes and utilities for testing."""

import asyncio
import threading

from collections.abc import Coroutine
from typing import Any

import pytest

from privacypark.datatypes import WorkflowConfig
from privacypark.modules.base.module import AbstractModule
from privacypark.modules.base.progress import TaskProgress
from privacypark.ui.dispatch import dispatch


class MockUI:
    """Mock UI for testing."""

    def __init__(self) -> None:
        self.status_updates: list[tuple[str, str]] = []
        self.task_updates: list[tuple[str, str, TaskProgress]] = []
        self.callback_error: BaseException | None = None
        self.closing = threading.Event()
        # Mirror TextualUI: no loop until one is actually running
        try:
            self.running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self.running_loop = None

    async def dispatch_update(self, update: Coroutine[Any, Any, None]) -> bool:
        if self.running_loop is None or self.closing.is_set():
            update.close()
            return False
        return await dispatch(self.running_loop, update)

    async def update_status(self, module_name: str, status: str) -> None:
        self.status_updates.append((module_name, status))

    async def update_task(self, module_name: str, task_name: str, progress: TaskProgress) -> None:
        self.task_updates.append((module_name, task_name, progress))

    async def run_async(self) -> None:
        pass

    async def wait_for_callback(self) -> None:
        pass


class MockModuleSimple(AbstractModule):
    """Simple mock implementation of AbstractModule for basic testing."""

    def __init__(self, name: str, config: WorkflowConfig, ui: MockUI | None = None) -> None:
        """Initialize mock module."""
        super().__init__(name, config, ui)
        self.call_count = 0

    async def run(self) -> str:
        """Simple run method that calls update methods."""
        await self.update_status("running")
        await self.update_task("test_task", TaskProgress(success=1, failure=0, running=1, total=2))
        await self.update_task("test_task", TaskProgress(success=2, failure=0, running=0, total=2))
        await self.update_status("completed")
        return "success"


class MockModule(AbstractModule):
    """Mock module for testing."""

    def __init__(self, name: str, cfg: WorkflowConfig, ui: MockUI | None, should_fail: bool = False) -> None:
        super().__init__(name, cfg, ui)
        self.should_fail = should_fail
        self.called = False

    async def run(self) -> dict[str, str]:
        self.called = True
        await self.update_status("inprogress")

        if self.should_fail:
            msg = "Mock failure"
            raise ValueError(msg)

        await asyncio.sleep(0.01)  # Simulate work
        await self.update_status("complete")
        return {"result": "success"}


class MockModuleMixedTasks(AbstractModule):
    """Mock module that has some failing tasks."""

    def __init__(self, name: str, cfg: WorkflowConfig, ui: MockUI) -> None:
        super().__init__(name, cfg, ui)

    async def run(self) -> list:
        """Run mixed tasks with some failures."""
        tasks = [
            *[self._normal_task(i) for i in range(3)],
            *[self._crashing_task(i) for i in range(2)],
        ]
        return await self._collect_futures_with_progress(tasks, "mixed_tasks")

    async def _normal_task(self, i: int) -> str:
        """Task that completes normally."""
        await asyncio.sleep(0.01)
        return f"success_{i}"

    async def _crashing_task(self, i: int) -> str:
        """Task that crashes."""
        await asyncio.sleep(0.01)
        msg = f"Simulated crash in task {i}"
        raise RuntimeError(msg)


class MockModuleAllFail(AbstractModule):
    """Mock module where all tasks fail."""

    def __init__(self, name: str, cfg: WorkflowConfig, ui: MockUI) -> None:
        super().__init__(name, cfg, ui)

    async def run(self) -> list:
        """Run tasks that all fail."""
        tasks = [
            self._crashing_task(0),
            self._crashing_task(1),
            self._crashing_task(2),
        ]
        return await self._collect_futures_with_progress(tasks, "all_crash_tasks")

    async def _crashing_task(self, i: int) -> str:
        """Task that crashes."""
        await asyncio.sleep(0.01)
        msg = f"Simulated crash in task {i}"
        raise RuntimeError(msg)


async def mock_run_success(cfg: WorkflowConfig, ui: MockUI) -> dict[str, str]:
    """Mock module entry point for successful testing."""
    module = MockModule("test_module", cfg, ui)
    return await module.run()


async def mock_run_failure(cfg: WorkflowConfig, ui: MockUI) -> dict[str, str]:
    """Mock module entry point for failure testing."""
    module = MockModule("test_module", cfg, ui, should_fail=True)
    return await module.run()


@pytest.fixture
def mock_ui() -> MockUI:
    """Create a mock UI instance."""
    return MockUI()
