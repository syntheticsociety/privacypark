"""The manifest stops a run from resuming checkpoints written from a different configuration."""

from __future__ import annotations

import json
import logging

from pathlib import Path
from typing import ClassVar

import pytest

from pytest_mock import MockerFixture

from privacypark.core.exceptions import CheckpointConfigMismatchError, PrivacyParkError, UnrecordedCheckpointsError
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
    assert recorded["preprocessing_version"] == 1


@pytest.mark.parametrize("version", [None, 0, 2, 4])
@pytest.mark.parametrize("force", [False, True])
def test_incompatible_preprocessing_cannot_be_overridden(
    tmp_path: Path, mocker: MockerFixture, version: int | None, force: bool
) -> None:
    config = make_config(tmp_path)
    check_workflow_manifest(config)
    (manifest_path,) = manifest_paths(config)
    recorded = json.loads(manifest_path.read_text())
    if version is None:
        recorded.pop("preprocessing_version", None)
    else:
        recorded["preprocessing_version"] = version
    manifest_path.write_text(json.dumps(recorded))
    original_contents = {manifest_path: manifest_path.read_bytes()}
    for relative_path in (
        "rep=0/.symlinks.chk",
        "df.domain.csv",
        "rep=0/df.sample.csv.domain.csv",
        "rep=0/model=g/df.sample.encoded.parquet",
    ):
        path = manifest_path.parent / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("existing output")
        original_contents[path] = path.read_bytes()
    confirm = mocker.Mock(return_value=True)

    with pytest.raises(PrivacyParkError, match=r"preprocessing version.*Choose a new.*output directory"):
        check_workflow_manifest(config, force=force, confirm_override=confirm)

    confirm.assert_not_called()
    assert {path: path.read_bytes() for path in original_contents} == original_contents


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


def test_changed_repetition_count_does_not_block_rerun(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    module = {"output_path": str(tmp_path / "out"), "reps": 3}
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


def test_moving_generator_to_cpu_refuses_to_reuse_gpu_results(tmp_path: Path) -> None:
    """CPU and GPU runs use different pixi environments and give different numbers."""
    check_workflow_manifest(make_config(tmp_path, **{"generators.g": {"model": "rap:rap"}}))

    generator = {"model": "rap:rap", "num_gpus": 0}
    with pytest.raises(CheckpointConfigMismatchError, match=r"generators\.g\.cpu_only: False -> True"):
        check_workflow_manifest(make_config(tmp_path, **{"generators.g": generator}))


def test_changed_gpu_share_does_not_block_rerun(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path, **{"generators.g": {"model": "rap:rap", "num_gpus": 1.0}}))

    generator = {"model": "rap:rap", "num_gpus": 0.25}
    check_workflow_manifest(make_config(tmp_path, **{"generators.g": generator}))


def test_changed_generator_timeout_does_not_block_rerun(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))

    generator = {"model": "builtin:resample", "timeout": 60}
    check_workflow_manifest(make_config(tmp_path, **{"generators.g": generator}))


def test_changed_attempts_does_not_block_rerun(tmp_path: Path) -> None:
    check_workflow_manifest(make_config(tmp_path))
    check_workflow_manifest(make_config(tmp_path, **{"settings.attempts": 1}))


def test_force_rewrites_mismatched_manifest_and_logs_differences(tmp_path: Path, caplog) -> None:
    check_workflow_manifest(make_config(tmp_path))

    with caplog.at_level(logging.WARNING):
        check_workflow_manifest(make_config(tmp_path, **{"settings.seed": 8}), force=True)

    (manifest_path,) = manifest_paths(make_config(tmp_path))
    assert json.loads(manifest_path.read_text())["settings"]["seed"] == 8
    assert "settings.seed: 7 -> 8" in caplog.text
    check_workflow_manifest(make_config(tmp_path, **{"settings.seed": 8}))  # the rewrite now matches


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


class TestInputContentsAreFingerprinted:
    @staticmethod
    def _config(tmp_path: Path, domain: dict) -> object:
        (tmp_path / "acs.csv").write_text("a,b\n1,x\n2,y\n", encoding="utf-8")
        (tmp_path / "acs.json").write_text(json.dumps(domain), encoding="utf-8")
        return make_config(
            tmp_path,
            **{"dataset.filename": str(tmp_path / "acs.csv"), "dataset.domain": str(tmp_path / "acs.json")},
        )

    FEATURES: ClassVar[dict] = {"features": {"a": "continuous", "b": "nominal"}}
    EDITED: ClassVar[dict] = {**FEATURES, "preprocessing": {"continuous_binning": 64}}

    def test_editing_the_domain_changes_the_fingerprint(self, tmp_path: Path) -> None:
        before = fingerprint(self._config(tmp_path, self.FEATURES))

        assert fingerprint(self._config(tmp_path, self.EDITED)) != before

    def test_rewriting_the_domain_unchanged_does_not(self, tmp_path: Path) -> None:
        before = fingerprint(self._config(tmp_path, self.FEATURES))

        assert fingerprint(self._config(tmp_path, self.FEATURES)) == before

    def test_editing_the_dataset_changes_the_fingerprint(self, tmp_path: Path) -> None:
        config = self._config(tmp_path, self.FEATURES)
        before = fingerprint(config)

        (tmp_path / "acs.csv").write_text("a,b\n1,x\n2,y\n3,z\n", encoding="utf-8")

        assert fingerprint(config) != before

    def test_a_changed_domain_refuses_to_resume(self, tmp_path: Path) -> None:
        check_workflow_manifest(self._config(tmp_path, self.FEATURES))

        with pytest.raises(CheckpointConfigMismatchError):
            check_workflow_manifest(self._config(tmp_path, self.EDITED))


class TestTheManifestRecordsTheEnvironment:
    def test_the_environment_is_written_beside_the_configuration(self, tmp_path: Path) -> None:
        config = make_config(tmp_path)

        check_workflow_manifest(config)

        recorded = json.loads(manifest_paths(config)[0].read_text(encoding="utf-8"))
        assert set(recorded["environment"]) >= {"privacypark", "python"}

    def test_a_changed_environment_warns_but_still_resumes(self, tmp_path: Path, caplog) -> None:
        config = make_config(tmp_path)
        check_workflow_manifest(config)
        (manifest_path,) = manifest_paths(config)
        recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded["environment"]["privacypark"] = "0.0.0"
        manifest_path.write_text(json.dumps(recorded), encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            check_workflow_manifest(config)  # must not raise

        assert "records results produced with" in caplog.text

    def test_an_unchanged_environment_says_nothing(self, tmp_path: Path, caplog) -> None:
        config = make_config(tmp_path)
        check_workflow_manifest(config)

        with caplog.at_level(logging.WARNING):
            check_workflow_manifest(config)

        assert "environment" not in caplog.text
