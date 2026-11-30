"""Provider settings and environment selection."""

import subprocess
import sys

from pathlib import Path

import pandas as pd
import pytest
import tomllib
import yaml

from privacypark.core.exceptions import (
    CPUOnlyProviderError,
    ModelClassFormatError,
    ModelNotFoundError,
    PrivacyParkError,
    ProviderNotFoundError,
)
from privacypark.datatypes.workflow import Generator
from privacypark.generators.actors.base import AbstractActor, BoundsMixin
from privacypark.generators.actors.builtin import BuiltinActor
from privacypark.generators.registry import GeneratorRegistry, ProviderConfig, register_provider


PROVIDERS = GeneratorRegistry.provider_names()
ROOT = Path(__file__).parents[2]


def test_preprocessing_policy() -> None:
    assert GeneratorRegistry.provider_config("dpart").needs_bounds
    dpmm = GeneratorRegistry.provider_config("dpmm")
    assert dpmm.needs_bounds
    assert dpmm.nominal_encoder == "OrdinalEncoder"
    assert not dpmm.bounds_allow_missing
    assert GeneratorRegistry.provider_config("begreat").bounds_allow_missing
    assert not GeneratorRegistry.provider_config("tabpfn").needs_bounds
    assert GeneratorRegistry.provider_config("synthcity").continuous_encoder == "minmax"


def test_lazy_vendor_import() -> None:
    code = """
import sys
from privacypark.generators.registry import GeneratorRegistry
GeneratorRegistry.provider_config("sdv")
assert "sdv" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


@pytest.mark.parametrize(
    ("model", "gpus"),
    [
        ("builtin:resample", 0),
        ("dpart:privbayes", 0),
        ("dpmm:dpmm", 0),
        ("sdv:GaussianCopulaSynthesizer", 0.01),
        ("sdv:TVAESynthesizer", 0.1),
        ("synthcity:ctgan", 0.1),
        ("synthcity:tvae", 1),
        ("rap:rap", 1),
    ],
)
def test_gpu_policy(model: str, gpus: float) -> None:
    config, _ = GeneratorRegistry.resolve_config(Generator(model=model))
    assert config.num_gpus == gpus
    if model.startswith("builtin:"):
        assert config.env_for(has_gpus=False) is None
        assert config.num_cpus == 1


def test_invalid_model() -> None:
    with pytest.raises(PrivacyParkError, match="Model not found: missing") as error:
        BuiltinActor("missing").fit_model(pd.DataFrame({"x": [1]}))
    assert isinstance(error.value, ModelNotFoundError)


def test_invalid_format() -> None:
    with pytest.raises(PrivacyParkError, match=r"provider:model.*bad-model") as error:
        GeneratorRegistry.resolve_provider("bad-model")
    assert isinstance(error.value, ModelClassFormatError)


def test_unknown_provider() -> None:
    with pytest.raises(PrivacyParkError, match=r"Provider not found: missing.*Available providers:") as error:
        GeneratorRegistry.resolve_provider("missing:model")
    assert isinstance(error.value, ProviderNotFoundError)
    assert all(provider in str(error.value) for provider in PROVIDERS)


def test_privatepgm_cpu_flags() -> None:
    """CPU compiler flags stay out of GPU runs."""
    config = GeneratorRegistry.provider_config("privatepgm")
    assert "--xla_backend_optimization_level=0" in config.cpu_env_vars["XLA_FLAGS"]
    assert config.cpu_env_vars["JAX_COMPILATION_CACHE_DIR"].startswith("{scratch}")
    assert "XLA_FLAGS" not in config.env_vars
    assert config.env_for(has_gpus=False) == "env-privatepgm-cpu"
    assert config.env_for(has_gpus=True) == "env-privatepgm"


@pytest.mark.parametrize(
    ("provider", "gpu_env", "cpu_env"),
    [
        ("ctabgan", "env-ctabgan", "env-ctabgan-cpu"),
        ("privatepgm", "env-privatepgm", "env-privatepgm-cpu"),
        ("tablediffusion", "env-tablediffusion", "env-tablediffusion-cpu"),
        ("tabpfn", "env-tabpfn", "env-tabpfn-cpu"),
        ("rap", "env-rap", "env-rap-cpu"),
        ("rappp", "env-rappp", "env-rappp-cpu"),
        ("mostlyai", "env-mostlyai", "env-mostlyai-cpu"),
        ("begreat", "env-begreat", "env-begreat-cpu"),
        ("realtabformer", "env-realtabformer", "env-realtabformer-cpu"),
        ("ttvae", "env-ttvae", "env-ttvae-cpu"),
        ("synthyverse", "env-synthyverse", "env-synthyverse-cpu"),
        ("synthcity", "env-synthcity", "env-synthcity-cpu"),
    ],
)
def test_provider_environments(provider: str, gpu_env: str, cpu_env: str) -> None:
    config, _ = GeneratorRegistry.resolve_provider(f"{provider}:any-model")
    assert config.env_for(has_gpus=True) == gpu_env
    assert config.env_for(has_gpus=False) == cpu_env


@pytest.mark.parametrize(
    "provider",
    ["builtin", "dpart", "dpmm", "sdv"],
)
def test_single_environment(provider: str) -> None:
    config, _ = GeneratorRegistry.resolve_provider(f"{provider}:any-model")
    assert config.cpu_pixi_env is None
    assert config.env_for(has_gpus=False) == config.pixi_env


@pytest.mark.parametrize(
    ("share", "has_gpus", "cpu_env", "expected"),
    [
        (0, True, "env-x-cpu", "env-x-cpu"),
        (0, False, "env-x-cpu", "env-x-cpu"),
        (0.01, True, "env-x-cpu", "env-x"),
        (0.01, False, "env-x-cpu", "env-x-cpu"),
        (0, True, None, "env-x"),
    ],
    ids=["zero", "zero-no-gpu", "fractional", "no-gpu", "single"],
)
def test_environment_choice(share, has_gpus, cpu_env, expected) -> None:
    config = ProviderConfig(actor=AbstractActor, pixi_env="env-x", cpu_pixi_env=cpu_env, num_gpus=share)
    assert config.env_for(has_gpus=has_gpus) == expected


def test_hardware_environments() -> None:
    generators = [Generator(model="tabpfn:tabpfn", name="a"), Generator(model="sdv:TVAESynthesizer", name="b")]

    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=True) == ["env-sdv", "env-tabpfn"]
    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=False) == ["env-sdv", "env-tabpfn-cpu"]


@pytest.mark.parametrize(
    ("override", "share", "environment"),
    [(None, 0.1, "env-synthcity"), (0, 0, "env-synthcity-cpu"), (1, 1, "env-synthcity")],
    ids=["default", "cpu", "gpu"],
)
def test_gpu_override(override, share, environment) -> None:
    config, _ = GeneratorRegistry.resolve_config(Generator(model="synthcity:ctgan", gpu_share=override))
    assert config.num_gpus == share
    assert config.env_for(has_gpus=True) == environment


def test_cpu_only_override() -> None:
    with pytest.raises(CPUOnlyProviderError, match=r"'bench' sets gpu_share=1.*'dpart' is CPU-only"):
        GeneratorRegistry.resolve_config(Generator(model="dpart:privbayes", name="bench", gpu_share=1))


def test_mixed_environments() -> None:
    generators = [
        Generator(model="synthcity:ctgan", name="ctgan-gpu", gpu_share=1),
        Generator(model="synthcity:ctgan", name="ctgan-cpu", gpu_share=0),
    ]
    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=True) == ["env-synthcity", "env-synthcity-cpu"]


def test_vendor_task_environments() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pixi = config["tool"]["pixi"]
    cpu = {item["environment"] for item in pixi["tasks"]["test-vendors"]["depends-on"]}
    gpu = {item["environment"] for item in pixi["target"]["linux-64-cuda"]["tasks"]["test-vendors"]["depends-on"]}
    configs = [GeneratorRegistry.resolve_provider(f"{provider}:any-model")[0] for provider in PROVIDERS]
    assert cpu == {
        entry.env_for(has_gpus=False).replace("env-", "env-tests-", 1) for entry in configs if entry.pixi_env
    }
    assert gpu == {entry.env_for(has_gpus=True).replace("env-", "env-tests-", 1) for entry in configs if entry.pixi_env}


def test_ci_environments() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/test-basic.yml").read_text())
    listed = {entry["environment"] for entry in workflow["jobs"]["test-vendors"]["strategy"]["matrix"]["include"]}
    expected = {
        config.env_for(has_gpus=False).replace("env-", "env-tests-", 1)
        for provider in PROVIDERS
        if (config := GeneratorRegistry.resolve_provider(f"{provider}:any-model")[0]).pixi_env
    }
    assert listed == expected


def test_providers_can_let_bounds_allow_missing_values(monkeypatch) -> None:
    monkeypatch.setattr(GeneratorRegistry, "_providers", {})

    @register_provider("test_generator_registry", needs_bounds=True, bounds_allow_missing=True)
    class MissingTolerant(BoundsMixin, AbstractActor):
        pass

    assert GeneratorRegistry._providers["test_generator_registry"].bounds_allow_missing
    assert not ProviderConfig(actor=MissingTolerant).bounds_allow_missing


def test_capability_mismatch() -> None:
    with pytest.raises(TypeError, match="needs_domain"):

        @register_provider("test_generator_registry", needs_domain=True)
        class FlagWithoutMethod(AbstractActor):
            pass

    with pytest.raises(TypeError, match="needs_domain"):

        @register_provider("test_generator_registry")
        class MethodWithoutFlag(AbstractActor):
            def set_domain(self, domain) -> None: ...
