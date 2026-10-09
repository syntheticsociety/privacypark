import json
import subprocess
import sys

import pytest

from privacypark.utils import pixi


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        (None, [sys.executable]),
        ("env-sdv", ["pixi", "run", "--manifest-path", str(pixi.MANIFEST_PATH), "--frozen", "-e", "env-sdv", "python"]),
    ],
    ids=["builtin", "vendor"],
)
def test_command(environment, expected) -> None:
    assert pixi.pixi_command(environment) == expected


def test_missing_environment(monkeypatch) -> None:
    stdout = json.dumps({"environments_info": [{"name": "default"}, {"name": "env-sdv"}]})
    monkeypatch.setattr(
        pixi.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=stdout, stderr=""),
    )

    pixi.validate_pixi_envs(["env-sdv"])
    with pytest.raises(ValueError, match=r"Missing pixi environment\(s\): env-tabpfn"):
        pixi.validate_pixi_envs(["env-sdv", "env-tabpfn"])


def test_project_manifest(monkeypatch) -> None:
    commands = []
    stdout = json.dumps({"environments_info": [{"name": "env-sdv"}]})
    monkeypatch.setattr(
        pixi.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or subprocess.CompletedProcess(command, 0, stdout, ""),
    )

    pixi.validate_pixi_envs(["env-sdv"])
    assert commands == [["pixi", "info", "--json", "--manifest-path", str(pixi.MANIFEST_PATH)]]


def test_pixi_failure(monkeypatch) -> None:
    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output="", stderr="could not solve the environment\n")

    monkeypatch.setattr(pixi.subprocess, "run", fail)

    with pytest.raises(ValueError, match="could not solve the environment"):
        pixi.validate_pixi_envs(["env-sdv"])


def test_no_environments(monkeypatch) -> None:
    def fail(*args, **kwargs):
        pytest.fail("pixi should not be invoked when no environment is required")

    monkeypatch.setattr(pixi.subprocess, "run", fail)
    pixi.validate_pixi_envs([])
