"""Tests for the core workflow module."""

from unittest.mock import MagicMock

import pytest

from pytest_mock import MockerFixture

from privacypark.core.workflow import run_modules, run_workflow
from privacypark.datatypes import WorkflowConfig

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockUI, mock_run_failure, mock_run_success, mock_ui  # noqa: F401


@pytest.mark.asyncio
async def test_run_modules_success(mocker: MockerFixture, workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test successful module execution."""
    mock_module = MagicMock()
    mock_module.__name__ = "privacypark.test.module"
    mock_module.run = mock_run_success
    mock_import = mocker.patch("importlib.import_module", return_value=mock_module)

    await run_modules(workflow_config, mock_ui)

    mock_import.assert_called_once_with(".test.module", package="privacypark")
    assert len(mock_ui.status_updates) >= 1
    assert any(status == "inprogress" for _, status in mock_ui.status_updates)


@pytest.mark.asyncio
async def test_run_modules_failure(mocker: MockerFixture, workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """A failing module re-raises so callers can detect the failure (non-zero exit)."""
    mock_module = MagicMock()
    mock_module.__name__ = "privacypark.test.module"
    mock_module.run = mock_run_failure
    mock_import = mocker.patch("importlib.import_module", return_value=mock_module)

    with pytest.raises(ValueError, match="Mock failure"):
        await run_modules(workflow_config, mock_ui)

    mock_import.assert_called_once_with(".test.module", package="privacypark")
    assert any(status == "inprogress" for _, status in mock_ui.status_updates)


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
    mock_ui_class = mocker.patch("privacypark.ui.textual.TextualUI", return_value=MockUI())
    config_path = tmp_path / "workflow.yaml"

    await run_workflow(workflow_config, config_path=config_path, no_rich_ui=False)

    mock_ui_class.assert_called_once()


@pytest.mark.asyncio
async def test_run_workflow_with_ui_surfaces_failure(
    mocker: MockerFixture, workflow_config: WorkflowConfig, tmp_path
) -> None:
    """A failure recorded by the UI worker thread is re-raised so the process exits non-zero."""
    failing_ui = MockUI()
    failing_ui.callback_error = ValueError("boom")
    mocker.patch("privacypark.ui.textual.TextualUI", return_value=failing_ui)
    config_path = tmp_path / "workflow.yaml"

    with pytest.raises(ValueError, match="boom"):
        await run_workflow(workflow_config, config_path=config_path, no_rich_ui=False)
