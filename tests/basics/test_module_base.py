"""Test the base module class."""

import logging

from typing import Any

import pytest

from privacypark.modules.base.progress import TaskProgress

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockModuleSimple, MockUI


@pytest.mark.asyncio
async def test_update_calls_with_ui(workflow_config: Any) -> None:
    """Test that update methods call UI when available."""
    ui = MockUI()

    result = await MockModuleSimple("test_module", workflow_config, ui).run()

    assert result == "success"
    assert ui.status_updates == [("test_module", "running"), ("test_module", "completed")]
    assert ui.task_updates == [
        ("test_module", "test_task", TaskProgress(success=1, failure=0, running=1, total=2)),
        ("test_module", "test_task", TaskProgress(success=2, failure=0, running=0, total=2)),
    ]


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
    ui = MockUI()

    async def failing_update(module_name: str, status: str) -> None:
        raise RuntimeError("UI is gone")

    ui.update_status = failing_update
    module = MockModuleSimple("test_module", workflow_config, ui)

    with pytest.raises(RuntimeError, match="UI is gone"):
        await module.run()


@pytest.mark.asyncio
async def test_updates_are_logged_when_the_interface_is_closing(workflow_config: Any, caplog) -> None:
    ui = MockUI()
    ui.closing.set()

    with caplog.at_level(logging.INFO):
        assert await MockModuleSimple("test_module", workflow_config, ui).run() == "success"

    assert not ui.status_updates
    assert "Module test_module is completed" in caplog.text
