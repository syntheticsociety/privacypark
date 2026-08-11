"""Test the base module class."""

import logging

from typing import Any

import pytest

from privacypark.generators.flow import GeneratorProcessError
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


class _OneTaskModule(MockModuleSimple):
    def __init__(self, name: str, cfg: Any, ui: Any, error: Exception) -> None:
        super().__init__(name, cfg, ui)
        self.error = error

    async def run(self) -> list:
        return await self._collect_futures_with_progress([self._failing_task()], "one_task")

    async def _failing_task(self) -> str:
        raise self.error


async def _failure_records(workflow_config: Any, error: Exception, caplog) -> list[logging.LogRecord]:
    module = _OneTaskModule("test_module", workflow_config, MockUI(), error)
    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError):
        await module.run()
    return [record for record in caplog.records if record.message.startswith("Error in task")]


@pytest.mark.asyncio
async def test_our_own_failures_are_logged_without_a_traceback(workflow_config: Any, caplog) -> None:
    error = GeneratorProcessError("The generator process did not finish within 3600s and was stopped.", -9)

    records = await _failure_records(workflow_config, error, caplog)

    assert len(records) == 1
    assert records[0].exc_info is None
    assert "did not finish within 3600s" in records[0].getMessage()


@pytest.mark.asyncio
async def test_unexpected_failures_keep_their_traceback(workflow_config: Any, caplog) -> None:
    records = await _failure_records(workflow_config, ValueError("something we did not foresee"), caplog)

    assert len(records) == 1
    assert records[0].exc_info is not None
