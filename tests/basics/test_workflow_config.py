"""Tests for the validation of workflow configuration."""

from pathlib import Path

import pytest

from privacypark.datatypes.workflow import Dataset, structure_workflow_config


@pytest.mark.parametrize("seed", [-1, 2**32, 2**64])
def test_out_of_range_seed_is_rejected(seed: int) -> None:
    """Test that seeds outside the range accepted by numpy.random.seed are rejected."""
    with pytest.raises(ValueError, match=r"'seed' must be .*@ \$\.settings"):
        structure_workflow_config({"settings": {"seed": seed}})


@pytest.mark.parametrize("seed", [0, 1, 2**32 - 1, None])
def test_in_range_seed_is_accepted(seed: int | None) -> None:
    cfg = structure_workflow_config({"settings": {"seed": seed}})

    assert cfg.settings.seed == seed


def test_timeout_defaults_to_an_hour_and_can_be_switched_off() -> None:
    assert structure_workflow_config({}).settings.timeout == 3600
    assert structure_workflow_config({"settings": {"timeout": None}}).settings.timeout is None


@pytest.mark.parametrize("timeout", [0, -1])
def test_timeout_that_can_never_pass_is_rejected(timeout: int) -> None:
    with pytest.raises(ValueError, match=r"'timeout' must be .*@ \$\.settings"):
        structure_workflow_config({"settings": {"timeout": timeout}})


def test_module_without_its_config_block_is_rejected() -> None:
    """Test that listing a module in settings.modules without configuring it fails."""
    with pytest.raises(ValueError, match=r"settings\.modules runs 'generation'.*block is missing"):
        structure_workflow_config({"settings": {"modules": ["modules.generation"]}})


def test_configured_module_is_accepted() -> None:
    cfg = structure_workflow_config(
        {"settings": {"modules": ["modules.generation"]}, "modules": {"generation": {"reps": 2}}}
    )

    assert cfg.modules.generation is not None
    assert cfg.modules.generation.reps == 2


def test_dataset_domain_count_mismatch_is_rejected(tmp_path: Path) -> None:
    """Test that unequal filename/domain counts fail."""
    (tmp_path / "alpha.csv").write_text("x\n1\n")
    (tmp_path / "beta.csv").write_text("x\n1\n")
    (tmp_path / "only.json").write_text("{}")

    with pytest.raises(ValueError, match=r"matched 2 file\(s\) but 'dataset\.domain' matched 1"):
        Dataset(filename=str(tmp_path / "*.csv"), domain=str(tmp_path / "only.json"))


def test_duplicate_dataset_stems_are_rejected(tmp_path: Path) -> None:
    """Test that duplicate dataset stems are rejected."""
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "alpha.csv").write_text("x\n1\n")
    (nested / "alpha.csv").write_text("x\n1\n")
    (tmp_path / "one.json").write_text("{}")
    (tmp_path / "two.json").write_text("{}")

    with pytest.raises(ValueError, match=r"share the same filename stem: \['alpha'\]"):
        Dataset(
            filename=[str(tmp_path / "alpha.csv"), str(nested / "alpha.csv")],
            domain=[str(tmp_path / "one.json"), str(tmp_path / "two.json")],
        )


def test_matching_dataset_and_domain_counts_are_accepted(tmp_path: Path) -> None:
    (tmp_path / "alpha.csv").write_text("x\n1\n")
    (tmp_path / "beta.csv").write_text("x\n1\n")
    (tmp_path / "alpha.json").write_text("{}")
    (tmp_path / "beta.json").write_text("{}")

    dataset = Dataset(filename=str(tmp_path / "*.csv"), domain=str(tmp_path / "*.json"))

    assert [path.stem for path in dataset.filename] == ["alpha", "beta"]
