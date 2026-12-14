"""Configuration changes allow or prevent checkpoint reuse."""

import json
import logging

from pathlib import Path

import pytest

from privacypark.core.exceptions import CheckpointConfigMismatchError, PrivacyParkError, UnrecordedCheckpointsError
from privacypark.core.manifest import MANIFEST_NAME, check_workflow_manifest
from privacypark.core.workflow import run_workflow
from privacypark.datatypes.workflow import structure_workflow_config


def _config(tmp_path: Path, **overrides):
    for name, content in [("df.csv", "x\n1\n2\n"), ("df.json", '{"features": {"x": "continuous"}}')]:
        path = tmp_path / name
        if not path.exists():
            path.write_text(content)
    config = {
        "settings": {"seed": 7, "num_cpus": 2, "modules": ["generation"]},
        "dataset": {"filename": str(tmp_path / "df.csv"), "domain": str(tmp_path / "df.json")},
        "generators": {"g": {"model": "builtin:resample"}},
        "modules": {"generation": {"output_dir": str(tmp_path / "out"), "reps": 1}},
    }
    for dotted, value in overrides.items():
        section, key = dotted.split(".", 1)
        config[section][key] = value
    return structure_workflow_config(config)


def test_first_run(tmp_path: Path) -> None:
    check_workflow_manifest(_config(tmp_path))
    recorded = json.loads((tmp_path / "out" / MANIFEST_NAME).read_text())
    assert recorded["settings"]["seed"] == 7
    assert recorded["generators"]["g"]["model"] == "builtin:resample"
    assert recorded["preprocessing_version"] == 1
    assert set(recorded["environment"]) >= {"privacypark", "python"}


@pytest.mark.parametrize("version", [None, 0, 2], ids=["missing", "older", "newer"])
@pytest.mark.parametrize("force", [False, True])
def test_preprocessing_mismatch(tmp_path: Path, mocker, version, force) -> None:
    config = _config(tmp_path)
    check_workflow_manifest(config)
    path = tmp_path / "out" / MANIFEST_NAME
    recorded = json.loads(path.read_text())
    if version is None:
        recorded.pop("preprocessing_version")
    else:
        recorded["preprocessing_version"] = version
    path.write_text(json.dumps(recorded))
    originals = {path: path.read_bytes()}
    for name in (
        "rep=0/.symlinks.chk",
        "df.domain.csv",
        "rep=0/df.sample.csv.domain.csv",
        "rep=0/model=g/df.sample.encoded.parquet",
    ):
        output = path.parent / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("existing output")
        originals[output] = output.read_bytes()
    confirm = mocker.Mock(return_value=True)
    with pytest.raises(PrivacyParkError, match=r"preprocessing version.*Choose a new.*output directory"):
        check_workflow_manifest(config, force=force, confirm_override=confirm)
    confirm.assert_not_called()
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize(
    ("before", "after", "difference"),
    [
        ({}, {"settings.seed": 8}, r"settings\.seed: 7 -> 8"),
        ({}, {"settings.deterministic": True}, r"settings\.deterministic"),
        ({}, {"generators.g": {"model": "builtin:head"}}, r"generators\.g\.model"),
        ({}, {"generators.h": {"model": "builtin:head"}}, r"generators\.h: added"),
        (
            {"generators.g": {"model": "rap:rap"}},
            {"generators.g": {"model": "rap:rap", "gpu_share": 0}},
            r"generators\.g\.cpu_only: False -> True",
        ),
    ],
    ids=["seed", "determinism", "model", "added", "cpu-mode"],
)
def test_resume_mismatch(tmp_path: Path, before, after, difference) -> None:
    check_workflow_manifest(_config(tmp_path, **before))
    path = tmp_path / "out" / MANIFEST_NAME
    original = path.read_bytes()
    with pytest.raises(CheckpointConfigMismatchError, match=difference):
        check_workflow_manifest(_config(tmp_path, **after))
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("settings.num_cpus", 16),
        ("settings.num_gpus", 2),
        ("settings.log_dir", "elsewhere"),
        ("settings.modules", []),
        ("settings.attempts", 1),
        ("settings.timeout", 60),
        ("modules.generation", {"reps": 3}),
        ("generators.g", {"model": "rap:rap", "gpu_share": 0.25}),
        ("generators.g", {"model": "rap:rap", "timeout": 60}),
    ],
    ids=["cpus", "gpus", "logs", "modules", "attempts", "timeout", "reps", "gpu-share", "generator-timeout"],
)
def test_operational_resume(tmp_path: Path, key, value) -> None:
    before = {"generators.g": {"model": "rap:rap"}}
    if key == "modules.generation":
        value = {"output_dir": str(tmp_path / "out"), **value}
    check_workflow_manifest(_config(tmp_path, **before))
    path = tmp_path / "out" / MANIFEST_NAME
    original = path.read_bytes()
    check_workflow_manifest(_config(tmp_path, **{**before, key: value}))
    assert path.read_bytes() == original


def test_resume_rejects_old_output_path(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    check_workflow_manifest(cfg)
    path = tmp_path / "out" / MANIFEST_NAME
    recorded = json.loads(path.read_text())
    generation = recorded["modules"]["generation"]
    generation.pop("output_dir")
    generation["output_path"] = "./out"
    path.write_text(json.dumps(recorded))
    with pytest.raises(CheckpointConfigMismatchError, match="output_path"):
        check_workflow_manifest(cfg)


def test_force_resume(tmp_path: Path, caplog) -> None:
    check_workflow_manifest(_config(tmp_path))
    with caplog.at_level(logging.WARNING):
        check_workflow_manifest(_config(tmp_path, **{"settings.seed": 8}), force=True)
    assert json.loads((tmp_path / "out" / MANIFEST_NAME).read_text())["settings"]["seed"] == 8
    assert "settings.seed: 7 -> 8" in caplog.text
    check_workflow_manifest(_config(tmp_path, **{"settings.seed": 8}))


@pytest.mark.parametrize("corrupt", [False, True], ids=["missing", "corrupt"])
def test_unrecorded_results(tmp_path: Path, corrupt: bool) -> None:
    config = _config(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "sample.csv").write_text("x\n1\n")
    if corrupt:
        (output / MANIFEST_NAME).write_text("not json{")
    with pytest.raises(UnrecordedCheckpointsError, match=MANIFEST_NAME):
        check_workflow_manifest(config)


def test_empty_corrupt_manifest(tmp_path: Path) -> None:
    config = _config(tmp_path)
    check_workflow_manifest(config)
    path = tmp_path / "out" / MANIFEST_NAME
    path.write_text("not json{")
    check_workflow_manifest(config)
    assert json.loads(path.read_text())["settings"]["seed"] == 7


def test_no_modules(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    check_workflow_manifest(structure_workflow_config({"settings": {"seed": 1}}))
    assert list(tmp_path.iterdir()) == []


async def test_refuse_before_modules(mocker, tmp_path: Path) -> None:
    run_modules = mocker.patch("privacypark.core.workflow.run_modules")
    check_workflow_manifest(_config(tmp_path))
    with pytest.raises(CheckpointConfigMismatchError):
        await run_workflow(_config(tmp_path, **{"settings.seed": 8}), config_path=tmp_path / "workflow.yaml")
    run_modules.assert_not_called()


@pytest.mark.parametrize("change", ["none", "rewrite-domain", "domain", "dataset-size"])
def test_input_resume(tmp_path: Path, change: str) -> None:
    config = _config(tmp_path)
    check_workflow_manifest(config)
    domain = tmp_path / "df.json"
    if change == "rewrite-domain":
        domain.write_bytes(domain.read_bytes())
    elif change == "domain":
        domain.write_text('{"features": {"x": "nominal"}}')
    elif change == "dataset-size":
        (tmp_path / "df.csv").write_text("x\n1\n2\n3\n")
    if change in {"domain", "dataset-size"}:
        with pytest.raises(CheckpointConfigMismatchError):
            check_workflow_manifest(config)
    else:
        check_workflow_manifest(config)


@pytest.mark.parametrize("changed", [False, True], ids=["same", "changed"])
def test_environment_resume(tmp_path: Path, caplog, changed: bool) -> None:
    config = _config(tmp_path)
    check_workflow_manifest(config)
    path = tmp_path / "out" / MANIFEST_NAME
    if changed:
        recorded = json.loads(path.read_text())
        recorded["environment"]["privacypark"] = "0.0.0"
        path.write_text(json.dumps(recorded))
    with caplog.at_level(logging.WARNING):
        check_workflow_manifest(config)
    assert ("records results produced with" in caplog.text) is changed
