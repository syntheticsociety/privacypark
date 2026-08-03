import json
import subprocess
import sys

import pytest

from privacypark.utils import pixi


def test_pixi_command_uses_current_python_without_environment() -> None:
    assert pixi.pixi_command(None) == [sys.executable]


def test_pixi_command_wraps_environment_in_pixi_run() -> None:
    assert pixi.pixi_command("env-sdv") == [
        "pixi",
        "run",
        "--manifest-path",
        str(pixi.MANIFEST_PATH),
        "--frozen",
        "-e",
        "env-sdv",
        "python",
    ]


def test_validate_pixi_envs_reports_missing(monkeypatch) -> None:
    stdout = json.dumps({"environments_info": [{"name": "default"}, {"name": "env-sdv"}]})
    monkeypatch.setattr(
        pixi.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=stdout, stderr=""),
    )

    pixi.validate_pixi_envs(["env-sdv", None])
    with pytest.raises(ValueError, match=r"Missing pixi environment\(s\): env-tabpfn"):
        pixi.validate_pixi_envs(["env-sdv", "env-tabpfn"])


def test_validate_pixi_envs_skips_pixi_when_nothing_required(monkeypatch) -> None:
    def fail(*args, **kwargs):
        pytest.fail("pixi should not be invoked when no environment is required")

    monkeypatch.setattr(pixi.subprocess, "run", fail)
    pixi.validate_pixi_envs([None, None])
