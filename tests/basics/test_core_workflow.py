"""Workflow execution through the CLI, UI and worker."""

import json
import logging
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from privacypark.core.workflow import run_modules

from tests.fixtures import workflow_config  # noqa: F401
from tests.mocks import MockUI


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
async def test_module_status(monkeypatch, workflow_config, fails: bool) -> None:
    calls = []
    error = ValueError("boom")

    async def run(cfg, ui) -> None:
        calls.append(cfg)
        if fails:
            raise error

    monkeypatch.setitem(sys.modules, "privacypark.test.module", SimpleNamespace(__name__="test", run=run))
    ui = MockUI()
    if fails:
        with pytest.raises(ValueError, match="boom") as raised:
            await run_modules(workflow_config, ui)
        assert raised.value is error
    else:
        await run_modules(workflow_config, ui)

    assert calls == [workflow_config]
    assert ui.status_updates == [("test", "inprogress"), ("test", "failed" if fails else "complete")]


@pytest.mark.parametrize("rich_ui", [False, True], ids=["console", "ui"])
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_workflow(tmp_path: Path, rich_ui: bool, fails: bool) -> None:
    (tmp_path / "data.csv").write_text("a,b\n1,x\n2,y\n3,z\n")
    (tmp_path / "domain.json").write_text(json.dumps({"features": {"a": "continuous", "b": "nominal"}}))
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(
        json.dumps(
            {
                "settings": {"seed": 7, "num_cpus": 1, "num_gpus": 0, "modules": ["generation"]},
                "dataset": {"filename": str(tmp_path / "data.csv"), "domain": str(tmp_path / "domain.json")},
                "generators": {"g": {"model": "builtin:missing" if fails else "builtin:resample"}},
                "modules": {"generation": {"output_path": str(tmp_path / "out"), "synth_count": 2}},
            }
        )
    )
    result = subprocess.run(  # noqa: S603 - fixed CLI command
        [sys.executable, "-m", "privacypark", str(config_path), *([] if rich_ui else ["--no-rich-ui"])],
        input="",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = tmp_path / "out/rep=0/model=g/data.sample.synthetic.csv"
    if fails:
        assert result.returncode != 0, result.stderr
        assert "Model not found: missing" in result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        generated = pd.read_csv(output)
        assert len(generated) == 2
        assert list(generated.columns) == ["a", "b"]
        assert set(map(tuple, generated.to_numpy())) <= {(1, "x"), (2, "y"), (3, "z")}


@pytest.mark.parametrize(("seed", "warns"), [(None, True), (7, False)])
async def test_seed_warning(seed, warns, workflow_config, caplog) -> None:
    workflow_config.settings.modules = []
    workflow_config.settings.seed = seed
    with caplog.at_level(logging.WARNING):
        await run_modules(workflow_config)
    assert ("settings.seed" in caplog.text) is warns
