"""The manifest stops a run from resuming checkpoints written from a different configuration."""

import json

from pathlib import Path

import pytest

from pytest_mock import MockerFixture

from privacypark.core.exceptions import CheckpointConfigMismatchError, UnrecordedCheckpointsError
from privacypark.core.manifest import MANIFEST_NAME, check_workflow_manifest, fingerprint, manifest_paths
from privacypark.core.workflow import run_workflow
from privacypark.datatypes.workflow import structure_workflow_config


def make_config(tmp_path: Path, **overrides):
    """Build a workflow configuration whose generation module writes under tmp_path."""
    (tmp_path / "df.csv").write_text("x\n1\n2\n")
    (tmp_path / "df.json").write_text("{}")

    config = {
        "settings": {"seed": 7, "num_cpus": 2, "modules": ["modules.generation"]},
        "dataset": {"filename": str(tmp_path / "df.csv"), "domain": str(tmp_path / "df.json")},
        "generators": {"g": {"model": "builtin:resample"}},
        "modules": {"generation": {"output_path": str(tmp_path / "out"), "reps": 1}},
    }
    for dotted, value in overrides.items():
        section, _, key = dotted.partition(".")
        config[section][key] = value
    return structure_workflow_config(config)


def test_first_run_records_the_configuration(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    (manifest_path,) = manifest_paths(make_config(tmp_path))
    assert manifest_path.name == MANIFEST_NAME
    recorded = json.loads(manifest_path.read_text())
    assert recorded["settings"]["seed"] == 7
    assert recorded["generators"]["g"]["model"] == "builtin:resample"


def test_rerunning_the_same_configuration_is_allowed(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))
    check_workflow_manifest(make_config(tmp_path))


def test_changed_seed_is_refused(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    with pytest.raises(CheckpointConfigMismatchError, match=r"settings\.seed: 7 -> 8"):
        check_workflow_manifest(make_config(tmp_path, **{"settings.seed": 8}))


def test_changed_generator_is_refused(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    with pytest.raises(CheckpointConfigMismatchError, match=r"generators\.g\.model"):
        check_workflow_manifest(make_config(tmp_path, **{"generators.g": {"model": "builtin:head"}}))


def test_added_generator_is_refused(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    with pytest.raises(CheckpointConfigMismatchError, match=r"generators\.h: added"):
        check_workflow_manifest(make_config(tmp_path, **{"generators.h": {"model": "builtin:head"}}))


def test_changed_repetition_count_is_refused(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    module = {"output_path": str(tmp_path / "out"), "reps": 3}
    with pytest.raises(CheckpointConfigMismatchError, match=r"modules\.generation\.reps: 1 -> 3"):
        check_workflow_manifest(make_config(tmp_path, **{"modules.generation": module}))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("settings.num_cpus", 16),
        ("settings.num_gpus", 2),
        ("settings.log_dir", "elsewhere"),
        ("settings.modules", []),
    ],
)
def test_operational_settings_do_not_block_a_rerun(tmp_path: Path, key: str, value: object) -> None:
    """These cannot change what a checkpoint holds, so they must not stand in the way."""
    check_workflow_manifest(make_config(tmp_path))

    check_workflow_manifest(make_config(tmp_path, **{key: value}))


def test_results_without_a_manifest_are_refused(tmp_path: Path) -> None:
    """Checkpoints written before this check existed could come from any configuration."""
    (tmp_path / "out" / "rep=0").mkdir(parents=True)
    (tmp_path / "out" / "rep=0" / "df.sample.csv").write_text("x\n1\n")

    with pytest.raises(UnrecordedCheckpointsError, match=MANIFEST_NAME):
        check_workflow_manifest(make_config(tmp_path))


def test_unreadable_manifest_beside_results_is_refused(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))
    (manifest_path,) = manifest_paths(make_config(tmp_path))
    manifest_path.write_text("not json{")
    (manifest_path.parent / "rep=0").mkdir()

    with pytest.raises(UnrecordedCheckpointsError):
        check_workflow_manifest(make_config(tmp_path))


def test_unreadable_manifest_in_an_empty_directory_is_replaced(tmp_path: Path) -> None:
    """Nothing has been computed yet, so there is nothing to mix: record the configuration again."""
    check_workflow_manifest(make_config(tmp_path))
    (manifest_path,) = manifest_paths(make_config(tmp_path))
    manifest_path.write_text("not json{")

    check_workflow_manifest(make_config(tmp_path))

    assert json.loads(manifest_path.read_text())["settings"]["seed"] == 7


def test_configuration_without_modules_records_nothing(tmp_path: Path) -> None:
    cfg = structure_workflow_config({"settings": {"seed": 1}})

    assert manifest_paths(cfg) == []
    check_workflow_manifest(cfg)  # must not raise


def test_fingerprint_leaves_out_operational_settings(tmp_path: Path) -> None:
    assert set(fingerprint(make_config(tmp_path))["settings"]) == {"seed", "deterministic"}


@pytest.mark.asyncio
async def test_run_workflow_refuses_before_any_module_starts(mocker: MockerFixture, tmp_path: Path) -> None:
    run_modules = mocker.patch("privacypark.core.workflow.run_modules")
    await run_workflow(make_config(tmp_path), config_path=tmp_path / "workflow.yaml", no_rich_ui=True)
    run_modules.reset_mock()

    with pytest.raises(CheckpointConfigMismatchError):
        await run_workflow(
            make_config(tmp_path, **{"settings.seed": 8}), config_path=tmp_path / "workflow.yaml", no_rich_ui=True
        )

    run_modules.assert_not_called()
