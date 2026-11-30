"""Workflow configuration validation."""

from pathlib import Path

import pytest

from privacypark.datatypes.workflow import Dataset, structure_workflow_config


@pytest.mark.parametrize("seed", [-1, 2**32, 2**64])
def test_invalid_seed(seed: int) -> None:
    with pytest.raises(ValueError, match=r"'seed' must be .*@ \$\.settings"):
        structure_workflow_config({"settings": {"seed": seed}})


@pytest.mark.parametrize("seed", [0, 1, 2**32 - 1, None])
def test_valid_seed(seed: int | None) -> None:
    cfg = structure_workflow_config({"settings": {"seed": seed}})

    assert cfg.settings.seed == seed


def test_cpu_pool_minimum() -> None:
    with pytest.raises(ValueError, match="num_cpus"):
        structure_workflow_config({"settings": {"num_cpus": 0}})
    assert structure_workflow_config({"settings": {"num_cpus": 1}}).settings.num_cpus == 1
    assert structure_workflow_config({}).settings.num_cpus is None


@pytest.mark.parametrize(("value", "key"), [
    ({"settings": {"log_dir": None}}, "log_dir"),
    ({"modules": {"generation": {"output_dir": None}}}, "output_dir"),
    ({"modules": {"generation": {"output_path": "out"}}}, "output_path"),
])
def test_invalid_workflow_directory(value, key) -> None:
    with pytest.raises(ValueError, match=key):
        structure_workflow_config(value)


def test_timeout_defaults() -> None:
    assert structure_workflow_config({}).settings.timeout == 3600
    assert structure_workflow_config({"settings": {"timeout": None}}).settings.timeout is None


@pytest.mark.parametrize("timeout", [0, -1])
def test_invalid_timeout(timeout: int) -> None:
    with pytest.raises(ValueError, match=r"'timeout' must be .*@ \$\.settings"):
        structure_workflow_config({"settings": {"timeout": timeout}})


def test_missing_module_config() -> None:
    with pytest.raises(ValueError, match=r"settings\.modules runs 'generation'.*block is missing"):
        structure_workflow_config({"settings": {"modules": ["modules.generation"]}})


def test_module_config() -> None:
    cfg = structure_workflow_config(
        {"settings": {"modules": ["modules.generation"]}, "modules": {"generation": {"reps": 2}}}
    )

    assert cfg.modules.generation is not None
    assert cfg.modules.generation.reps == 2


def test_domain_count(tmp_path: Path) -> None:
    (tmp_path / "alpha.csv").write_text("x\n1\n")
    (tmp_path / "beta.csv").write_text("x\n1\n")
    (tmp_path / "only.json").write_text("{}")

    with pytest.raises(ValueError, match=r"matched 2 file\(s\) but 'dataset\.domain' matched 1"):
        Dataset(filename=str(tmp_path / "*.csv"), domain=str(tmp_path / "only.json"))


def test_duplicate_stems(tmp_path: Path) -> None:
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


def test_dataset_pairing(tmp_path: Path) -> None:
    (tmp_path / "alpha.csv").write_text("x\n1\n")
    (tmp_path / "beta.csv").write_text("x\n1\n")
    (tmp_path / "alpha.json").write_text("{}")
    (tmp_path / "beta.json").write_text("{}")

    dataset = Dataset(filename=str(tmp_path / "*.csv"), domain=str(tmp_path / "*.json"))

    assert [path.stem for path in dataset.filename] == ["alpha", "beta"]


@pytest.mark.parametrize("payload", [[], ["settings"], "settings", 3, None])
def test_invalid_config(payload) -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        structure_workflow_config(payload)


@pytest.mark.parametrize("written", ["generation", "modules.generation", ["generation"]])
def test_module_spelling(written) -> None:
    cfg = structure_workflow_config({"settings": {"modules": written}, "modules": {"generation": {}}})

    assert cfg.settings.modules == ["modules.generation"]


def test_custom_module() -> None:
    cfg = structure_workflow_config({"settings": {"modules": ["contrib.custom"]}})

    assert cfg.settings.modules == ["contrib.custom"]


class TestGeneratorGpuOverride:
    @staticmethod
    def _config(**generator) -> object:
        return structure_workflow_config({"generators": {"g": {"model": "builtin:resample", **generator}}})

    @pytest.mark.parametrize("gpu_share", [0, 0.5, 1, None])
    def test_valid_gpu_override(self, gpu_share: float | None) -> None:
        assert self._config(gpu_share=gpu_share).generators["g"].gpu_share == gpu_share

    def test_default_gpu_override(self) -> None:
        assert self._config().generators["g"].gpu_share is None

    def test_negative_gpu_override(self) -> None:
        with pytest.raises(ValueError, match=r"'gpu_share' must be"):
            self._config(gpu_share=-1)

    def test_generator_rejects_num_gpus(self) -> None:
        with pytest.raises(ValueError, match="num_gpus"):
            self._config(num_gpus=0.25)

    def test_share_above_one(self) -> None:
        with pytest.raises(ValueError, match="gpu_share"):
            self._config(gpu_share=1.5)


class TestGeneratorNames:
    """Generator names must fit in one folder."""

    @staticmethod
    def _config(name: str) -> object:
        return structure_workflow_config(
            {
                "settings": {"seed": 1, "num_gpus": 0},
                "generators": {name: {"model": "builtin:indhist"}},
                "modules": {"generation": {"output_dir": "out"}},
            }
        )

    @pytest.mark.parametrize("name", ["dpart/privbayes", "../escaped", "..", ""])
    def test_invalid_name(self, name: str) -> None:
        with pytest.raises(ValueError, match="cannot be used as a folder"):
            self._config(name)

    @pytest.mark.parametrize("name", ["hist", "a b", "eps_1.0", "rap:rap"])
    def test_valid_name(self, name: str) -> None:
        assert name in self._config(name).generators

    def test_nested_name(self) -> None:
        with pytest.raises(ValueError, match=r"extra fields found \(name\)"):
            structure_workflow_config(
                {
                    "settings": {"seed": 1, "num_gpus": 0},
                    "generators": {"hist": {"model": "builtin:indhist", "name": "other"}},
                    "modules": {"generation": {"output_dir": "out"}},
                }
            )
