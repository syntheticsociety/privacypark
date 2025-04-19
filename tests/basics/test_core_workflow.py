"""Tests for the core workflow module."""

import asyncio
from unittest import mock

import pytest

from privacypark.core.workflow import run_modules, run_workflow
from privacypark.datatypes import WorkflowConfig
from privacypark.modules.base.module import AbstractModule


class MockUI:
    """Mock UI for testing."""

    def __init__(self):
        self.status_updates = []
        self.task_updates = []
        self.running_loop = asyncio.new_event_loop()

    async def update_status(self, module_name, status):
        self.status_updates.append((module_name, status))

    async def update_task(self, module_name, task_name, progress, total):
        self.task_updates.append((module_name, task_name, progress, total))

    async def run_async(self):
        pass


class MockModule(AbstractModule):
    """Mock module for testing."""

    def __init__(self, name, cfg, ui, should_fail=False):
        super().__init__(name, cfg, ui)
        self.should_fail = should_fail
        self.called = False

    async def run(self):
        self.called = True
        await self.update_status("inprogress")

        if self.should_fail:
            raise ValueError("Mock module failure")

        await asyncio.sleep(0.1)  # Simulate work
        await self.update_status("complete")
        return {"result": "success"}


# Mock module that will be imported
async def run(cfg, ui):
    """Mock module entry point for testing."""
    module = MockModule("test_module", cfg, ui)
    return await module.run()


@pytest.mark.asyncio
@mock.patch("importlib.import_module")
async def test_run_modules_success(mock_import):
    """Test successful module execution."""
    # Setup
    cfg = WorkflowConfig()
    cfg.settings.modules = ["test.module"]
    cfg.settings.seed = 42
    ui = MockUI()

    # Mock the module import
    mock_module = mock.MagicMock()
    mock_module.__name__ = "privacypark.test.module"
    mock_module.run = run
    mock_import.return_value = mock_module

    # Run modules
    await run_modules(cfg, ui)

    # Assertions
    mock_import.assert_called_once_with(".test.module", package="privacypark")
    assert len(ui.status_updates) >= 1
    assert any(status == "inprogress" for _, status in ui.status_updates)


@pytest.mark.asyncio
@mock.patch("importlib.import_module")
async def test_run_modules_failure(mock_import):
    """Test module execution with failure."""
    # Setup
    cfg = WorkflowConfig()
    cfg.settings.modules = ["test.module"]
    cfg.settings.seed = 42
    ui = MockUI()

    # Create a mock module that will fail
    async def failing_run(cfg, ui):
        module = MockModule("test_module", cfg, ui, should_fail=True)
        return await module.run()

    # Mock the module import
    mock_module = mock.MagicMock()
    mock_module.__name__ = "privacypark.test.module"
    mock_module.run = failing_run
    mock_import.return_value = mock_module

    # Run modules (should catch the exception)
    await run_modules(cfg, ui)

    # Assertions
    mock_import.assert_called_once_with(".test.module", package="privacypark")
    assert len(ui.status_updates) >= 1
    assert any(status == "inprogress" for _, status in ui.status_updates)


@pytest.mark.asyncio
@mock.patch("ray.init")
@mock.patch("privacypark.core.workflow.run_modules")
async def test_run_workflow_no_ui(mock_run_modules, mock_ray_init):
    """Test workflow execution without UI."""
    # Setup
    cfg = WorkflowConfig()
    cfg.settings.modules = ["test.module"]
    cfg.settings.seed = 42

    # Run workflow
    await run_workflow(cfg, no_rich_ui=True)

    # Assertions
    mock_ray_init.assert_called_once()
    mock_run_modules.assert_called_once_with(cfg, ui=None)


@pytest.mark.asyncio
@mock.patch("ray.init")
@mock.patch("privacypark.core.workflow.run_modules")
@mock.patch("privacypark.ui.textual.TextualUI")
async def test_run_workflow_with_ui(mock_ui_class, mock_run_modules, mock_ray_init):
    """Test workflow execution with UI."""
    # Setup
    cfg = WorkflowConfig()
    cfg.settings.modules = ["test.module"]
    cfg.settings.seed = 42
    mock_ui = MockUI()
    mock_ui_class.return_value = mock_ui

    # Run workflow
    await run_workflow(cfg, no_rich_ui=False)

    # Assertions
    mock_ray_init.assert_called_once()
    mock_ui_class.assert_called_once()
    # Note: run_modules is called by the callback, not directly
