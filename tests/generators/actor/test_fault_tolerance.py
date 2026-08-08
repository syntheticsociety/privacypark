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


@pytest.mark.asyncio
async def test_task_failures_are_chained(workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test that a module with multiple failing tasks raises an ExceptionGroup with all the original exceptions."""
    module = MockModuleAllFail("test_module", workflow_config, mock_ui)

    with pytest.raises(RuntimeError) as exc_info:
        await module.run()

    cause = exc_info.value.__cause__
    assert isinstance(cause, ExceptionGroup)
    # Set because order might differ
    assert {str(e) for e in cause.exceptions} == {f"Simulated crash in task {i}" for i in range(3)}


@pytest.mark.asyncio
async def test_single_task_failure_is_chained_directly(workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test that a module with a single failing task raises the original exception directly."""
    module = MockModuleAllFail("test_module", workflow_config, mock_ui)
    module.run = lambda: module._collect_futures_with_progress([module._crashing_task(7)], "one_crash")

    with pytest.raises(RuntimeError) as exc_info:
        await module.run()

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert str(exc_info.value.__cause__) == "Simulated crash in task 7"
