"""CLI manifest checks and confirmation."""

import json
import subprocess
import sys

from pathlib import Path

import pytest

from privacypark.__main__ import confirm_manifest_override
from privacypark.core.exceptions import CheckpointConfigMismatchError
from privacypark.core.manifest import MANIFEST_NAME, check_workflow_manifest
from privacypark.datatypes.workflow import structure_workflow_config


@pytest.fixture
def recorded_workflow(tmp_path: Path) -> tuple[Path, Path]:
    # No active modules: a successful CLI run can finish without spawning workers.
    config = {
        "settings": {"seed": 7},
        "modules": {"generation": {"output_dir": str(tmp_path / "out")}},
    }
    check_workflow_manifest(structure_workflow_config(config))
    config["settings"]["seed"] = 8
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path, tmp_path / "out" / MANIFEST_NAME


@pytest.mark.parametrize(
    ("answer", "force", "continues"),
    [
        ("y\n", False, True),
        ("n\n", False, False),
        ("", False, False),
        ("", True, True),
    ],
)
def test_manifest_override(recorded_workflow, answer: str, force: bool, continues: bool) -> None:
    config_path, manifest_path = recorded_workflow
    original = manifest_path.read_bytes()
    checkpoint = manifest_path.parent / "sample.csv"
    checkpoint.write_text("x\n1\n", encoding="utf-8")
    result = subprocess.run(  # noqa: S603 - fixed CLI command
        [sys.executable, "-m", "privacypark", str(config_path), "--no-rich-ui", *(["--force"] if force else [])],
        input=answer,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == (0 if continues else 1), result.stderr
    assert "settings.seed: 7 -> 8" in result.stderr
    assert ("[y/N]" in result.stderr) is not force
    assert "Traceback" not in result.stderr
    assert "CheckpointConfigMismatchError" not in result.stderr
    assert checkpoint.read_text(encoding="utf-8") == "x\n1\n"
    if continues:
        assert json.loads(manifest_path.read_text(encoding="utf-8"))["settings"]["seed"] == 8
    else:
        assert "error:" in result.stderr
        assert "Workflow cancelled" in result.stderr
        assert manifest_path.read_bytes() == original
        assert not (config_path.parent / "logs").exists()


def test_matching_manifest(recorded_workflow) -> None:
    config_path, manifest_path = recorded_workflow
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["settings"]["seed"] = 7
    config_path.write_text(json.dumps(config), encoding="utf-8")
    original = manifest_path.read_bytes()

    result = subprocess.run(  # noqa: S603 - fixed CLI command
        [sys.executable, "-m", "privacypark", str(config_path), "--no-rich-ui"],
        input="",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "[y/N]" not in result.stderr
    assert manifest_path.read_bytes() == original


def test_unrecorded_checkpoints(recorded_workflow) -> None:
    config_path, manifest_path = recorded_workflow
    manifest_path.unlink()
    (manifest_path.parent / "sample.csv").touch()

    result = subprocess.run(  # noqa: S603 - fixed CLI command
        [sys.executable, "-m", "privacypark", str(config_path)],
        input="",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "error:" in result.stderr
    assert f"no {MANIFEST_NAME}" in result.stderr
    assert "Traceback" not in result.stderr
    assert not manifest_path.exists()


def test_config_directory_resolver(tmp_path) -> None:
    directory = tmp_path / "config"
    directory.mkdir()
    config = directory / "workflow.yaml"
    config.write_text("modules:\n  generation:\n    output_dir: ${config_dir:}/out\n")

    subprocess.run(
        [sys.executable, "-m", "privacypark", str(config.relative_to(tmp_path)), "--no-rich-ui"],
        cwd=tmp_path,
        check=True,
    )
    assert (directory / "out" / MANIFEST_NAME).is_file()


@pytest.mark.parametrize(
    ("generation", "settings", "out", "logs"),
    [
        ({}, {}, "generation", "logs"),
        ({"output_dir": "results"}, {"log_dir": "run-logs"}, "results", "run-logs"),
    ],
)
def test_workflow_directories(tmp_path, generation, settings, out, logs) -> None:
    directory = tmp_path / "config"
    directory.mkdir()
    config = directory / "workflow.yaml"
    config.write_text(json.dumps({"modules": {"generation": generation}, "settings": settings}))
    subprocess.run(
        [sys.executable, "-m", "privacypark", str(config.relative_to(tmp_path)), "--no-rich-ui"],
        cwd=tmp_path,
        check=True,
    )
    assert (directory / out / MANIFEST_NAME).is_file()
    assert list((directory / logs).glob("*.log"))
    assert list(tmp_path.iterdir()) == [directory]


def test_interrupted_confirmation(mocker, capsys, tmp_path: Path) -> None:
    mocker.patch("builtins.input", side_effect=KeyboardInterrupt)
    error = CheckpointConfigMismatchError(tmp_path / MANIFEST_NAME, ["settings.seed: 7 -> 8"])

    with pytest.raises(SystemExit, match="error: Workflow cancelled"):
        confirm_manifest_override(error)

    assert "settings.seed: 7 -> 8" in capsys.readouterr().err


@pytest.mark.parametrize(("answer", "accepts"), [(" YES ", True), ("Y", True), ("", False), ("maybe", False)])
def test_confirmation(mocker, tmp_path: Path, answer: str, accepts: bool) -> None:
    mocker.patch("builtins.input", return_value=answer)
    error = CheckpointConfigMismatchError(tmp_path / MANIFEST_NAME, ["settings.seed: 7 -> 8"])
    if accepts:
        assert confirm_manifest_override(error)
    else:
        with pytest.raises(SystemExit, match="Workflow cancelled"):
            confirm_manifest_override(error)
