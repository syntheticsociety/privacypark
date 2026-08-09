"""Tests for the core workflow module."""

import asyncio
import logging

from unittest.mock import AsyncMock, MagicMock

import pytest

from pytest_mock import MockerFixture

from privacypark.core.workflow import run_modules, run_workflow
from privacypark.datatypes import WorkflowConfig

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockUI, mock_run_failure, mock_run_success, mock_ui  # noqa: F401


@pytest.mark.asyncio
async def test_run_modules_success(mocker: MockerFixture, workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test successful module execution."""
    mock_ui.running_loop = asyncio.get_running_loop()
    mock_module = MagicMock()
    mock_module.__name__ = "privacypark.test.module"
    mock_module.run = mock_run_success
    mock_import = mocker.patch("importlib.import_module", return_value=mock_module)
    thread_updates = mocker.spy(asyncio, "run_coroutine_threadsafe")

    await run_modules(workflow_config, mock_ui)

    mock_import.assert_called_once_with(".test.module", package="privacypark")
    assert len(mock_ui.status_updates) >= 1
    assert any(status == "inprogress" for _, status in mock_ui.status_updates)
    assert any(status == "complete" for _, status in mock_ui.status_updates)
    assert thread_updates.call_count >= 3


@pytest.mark.asyncio
async def test_run_modules_failure(mocker: MockerFixture, workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """A failing module re-raises so callers can detect the failure (non-zero exit)."""
    mock_ui.running_loop = asyncio.get_running_loop()
    mock_module = MagicMock()
    mock_module.__name__ = "privacypark.test.module"
    mock_module.run = mock_run_failure
    mock_import = mocker.patch("importlib.import_module", return_value=mock_module)
    thread_updates = mocker.spy(asyncio, "run_coroutine_threadsafe")

    with pytest.raises(ValueError, match="Mock failure"):
        await run_modules(workflow_config, mock_ui)

    mock_import.assert_called_once_with(".test.module", package="privacypark")
    assert any(status == "inprogress" for _, status in mock_ui.status_updates)
    assert any(status == "failed" for _, status in mock_ui.status_updates)
    assert thread_updates.call_count >= 3


@pytest.mark.asyncio
async def test_run_workflow_no_ui(mocker: MockerFixture, workflow_config: WorkflowConfig, tmp_path) -> None:
    """Test workflow execution without UI."""
    mock_run_modules = mocker.patch("privacypark.core.workflow.run_modules")
    config_path = tmp_path / "workflow.yaml"

    await run_workflow(workflow_config, config_path=config_path, no_rich_ui=True)

    mock_run_modules.assert_called_once_with(workflow_config, ui=None)


@pytest.mark.asyncio
async def test_run_workflow_with_ui(mocker: MockerFixture, workflow_config: WorkflowConfig, tmp_path) -> None:
    """Test workflow execution with UI."""
    ui = MockUI()
    ui.wait_for_callback = AsyncMock()
    mock_ui_class = mocker.patch("privacypark.ui.textual.TextualUI", return_value=ui)
    config_path = tmp_path / "workflow.yaml"

    await run_workflow(workflow_config, config_path=config_path, no_rich_ui=False)

    mock_ui_class.assert_called_once()
    ui.wait_for_callback.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_workflow_with_ui_surfaces_failure(
    mocker: MockerFixture, workflow_config: WorkflowConfig, tmp_path
) -> None:
    """A failure recorded by the UI worker thread is re-raised so the process exits non-zero."""
    failing_ui = MockUI()
    failing_ui.callback_error = ValueError("boom")
    failing_ui.wait_for_callback = AsyncMock()
    mocker.patch("privacypark.ui.textual.TextualUI", return_value=failing_ui)
    config_path = tmp_path / "workflow.yaml"

    with pytest.raises(ValueError, match="boom"):
        await run_workflow(workflow_config, config_path=config_path, no_rich_ui=False)

    failing_ui.wait_for_callback.assert_awaited_once()


def _stub_module(mocker: MockerFixture) -> None:
    module = MagicMock()
    module.__name__ = "privacypark.test.module"
    module.run = mock_run_success
    mocker.patch("importlib.import_module", return_value=module)


@pytest.mark.asyncio
@pytest.mark.parametrize(("seed", "warns"), [(None, True), (7, False)])
async def test_an_unseeded_run_warns_that_it_is_not_reproducible(
    seed: int | None, warns: bool, mocker: MockerFixture, workflow_config: WorkflowConfig, caplog
) -> None:
    _stub_module(mocker)
    workflow_config.settings.seed = seed

    with caplog.at_level(logging.WARNING):
        await run_modules(workflow_config, None)

    assert ("settings.seed" in caplog.text) is warns
