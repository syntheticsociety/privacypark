"""Tests for the base module implementation."""

import asyncio

import pytest

from privacypark.modules.base.module import AbstractModule


class TestModule(AbstractModule):
    """Test module implementation."""

    def __init__(self, name="test", cfg=None, ui=None):
        super().__init__(name, cfg, ui)
        self.run_called = False

    async def run(self):
        self.run_called = True
        await self.update_status("inprogress")
        await asyncio.sleep(0.1)  # Simulate work
        await self.update_status("complete")
        return {"result": "success"}


class MockUI:
    """Mock UI for testing."""

    def __init__(self):
        self.status_updates = []
        self.task_updates = []
        self.running_loop = asyncio.get_event_loop()

    async def update_status(self, module_name, status):
        print("update_status", module_name, status)
        self.status_updates.append((module_name, status))

    async def update_task(self, module_name, task_name, progress, total):
        print("update_task", module_name, task_name, progress, total)
        self.task_updates.append((module_name, task_name, progress, total))


@pytest.mark.asyncio
async def test_abstract_module_run():
    """Test that the module run method works correctly."""
    module = TestModule()
    result = await module.run()

    assert module.run_called
    assert result == {"result": "success"}


@pytest.mark.asyncio
async def test_module_status_updates():
    """Test that status updates are properly sent to the UI."""
    ui = MockUI()
    module = TestModule(ui=ui)

    await module.run()
    await asyncio.sleep(1.)  # Wait for updates to be processed

    assert len(ui.status_updates) == 2
    assert ui.status_updates[0] == ("test", "inprogress")
    assert ui.status_updates[1] == ("test", "complete")


@pytest.mark.asyncio
async def test_module_task_updates():
    """Test that task updates are properly sent to the UI."""
    ui = MockUI()
    module = TestModule(ui=ui)

    await module.update_task("task1", 0, 10)
    await module.update_task("task1", 5, 10)
    await module.update_task("task1", 10, 10)

    await asyncio.sleep(1.)  # Wait for updates to be processed

    assert len(ui.task_updates) == 3
    assert ui.task_updates[0] == ("test", "task1", 0, 10)
    assert ui.task_updates[1] == ("test", "task1", 5, 10)
    assert ui.task_updates[2] == ("test", "task1", 10, 10)


@pytest.mark.asyncio
async def test_module_no_ui():
    """Test that modules work correctly without UI."""
    module = TestModule()

    # This should not raise any exceptions
    await module.run()
    await module.update_status("inprogress")
    await module.update_task("task1", 0, 10)

    assert module.run_called
