"""Tests for fault tolerance in module task collection."""

import pytest

from privacypark.datatypes import WorkflowConfig

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockModuleAllFail, MockModuleMixedTasks, MockUI, mock_ui  # noqa: F401


@pytest.mark.asyncio
async def test_module_handles_partial_failures(workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test that AbstractModule raises RuntimeError when some tasks fail."""
    module = MockModuleMixedTasks("test_module", workflow_config, mock_ui)

    with pytest.raises(RuntimeError, match="Task 'mixed_tasks' failed: 2/5 subtasks failed"):
        await module.run()


@pytest.mark.asyncio
async def test_module_returns_none_when_all_tasks_fail(workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test that AbstractModule raises RuntimeError when all tasks fail."""
    module = MockModuleAllFail("test_module", workflow_config, mock_ui)

    with pytest.raises(RuntimeError, match="Task 'all_crash_tasks' failed: 3/3 subtasks failed"):
        await module.run()
