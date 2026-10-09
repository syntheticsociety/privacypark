"""Module progress and errors."""

import logging

import pytest

from privacypark.generators.flow import GeneratorProcessError
from privacypark.modules.base.progress import TaskProgress

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockModuleSimple, MockUI


@pytest.mark.parametrize("with_ui", [False, True], ids=["console", "ui"])
async def test_progress(workflow_config, with_ui: bool) -> None:
    ui = MockUI() if with_ui else None
    assert await MockModuleSimple("test", workflow_config, ui).run() == "success"
    if ui is not None:
        assert ui.status_updates == [("test", "running"), ("test", "completed")]
        assert ui.task_updates == [
            ("test", "test_task", TaskProgress(success=1, failure=0, running=1, total=2)),
            ("test", "test_task", TaskProgress(success=2, failure=0, running=0, total=2)),
        ]


async def test_ui_failure(workflow_config) -> None:
    async def fail(module_name, status) -> None:
        raise RuntimeError("UI is gone")

    ui = MockUI()
    ui.update_status = fail
    with pytest.raises(RuntimeError, match="UI is gone"):
        await MockModuleSimple("test", workflow_config, ui).run()


async def test_closing_ui(workflow_config, caplog) -> None:
    ui = MockUI()
    ui.closing.set()
    with caplog.at_level(logging.INFO):
        assert await MockModuleSimple("test", workflow_config, ui).run() == "success"
    assert not ui.status_updates
    assert "Module test is completed" in caplog.text


class _FailingModule(MockModuleSimple):
    error: Exception

    async def run(self) -> None:
        await self._collect_futures_with_progress([self.fail()], "task")

    async def fail(self):
        raise self.error


@pytest.mark.parametrize(
    ("error", "traceback"),
    [(GeneratorProcessError("generator timed out", -9), False), (ValueError("unexpected failure"), True)],
    ids=["expected", "unexpected"],
)
async def test_failure_logging(workflow_config, caplog, error, traceback: bool) -> None:
    module = _FailingModule("test", workflow_config, MockUI())
    module.error = error
    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError, match="failed"):
        await module.run()
    records = [record for record in caplog.records if record.message.startswith("Error in task")]
    assert len(records) == 1
    assert (records[0].exc_info is not None) is traceback
    assert str(error) in caplog.text
