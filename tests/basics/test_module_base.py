"""Test the base module class."""

import asyncio

from typing import Any
from unittest.mock import AsyncMock

import pytest

from privacypark.modules.base.progress import TaskProgress

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockModuleSimple


@pytest.mark.asyncio
async def test_update_calls_with_ui(workflow_config: Any) -> None:
    """Test that update methods call UI when available."""
    # Create mock UI with a real, running loop
    mock_ui = AsyncMock()
    mock_ui.running_loop = asyncio.get_running_loop()
    mock_ui.update_status.return_value = None
    mock_ui.update_task.return_value = None

    # Create module and set UI
    module = MockModuleSimple("test_module", workflow_config, mock_ui)
    module.ui = mock_ui

    # Run the module
    result = await module.run()

    # Verify result
    assert result == "success"

    # Verify UI was called
    assert mock_ui.update_status.call_count == 2
    assert mock_ui.update_task.call_count == 2

    # Check specific calls
    mock_ui.update_status.assert_any_call("test_module", "completed")
    mock_ui.update_task.assert_any_call(
        "test_module", "test_task", TaskProgress(success=1, failure=0, running=1, total=2)
    )
    mock_ui.update_task.assert_any_call(
        "test_module", "test_task", TaskProgress(success=2, failure=0, running=0, total=2)
    )


@pytest.mark.asyncio
async def test_update_calls_without_ui(workflow_config: Any) -> None:
    """Test that update methods don't crash when no UI is available."""
    module = MockModuleSimple("test_module_no_ui", workflow_config, ui=None)

    # This should not raise any exceptions
    result = await module.run()
    assert result == "success"


@pytest.mark.asyncio
async def test_failing_ui_update_is_not_swallowed(workflow_config: Any) -> None:
    """Test that errors raised by a UI update are not ignored."""
    ui = AsyncMock()
    ui.running_loop = asyncio.get_running_loop()
    ui.update_status.side_effect = RuntimeError("UI is gone")

    module = MockModuleSimple("test_module", workflow_config, ui)

    with pytest.raises(RuntimeError, match="UI is gone"):
        await module.run()
