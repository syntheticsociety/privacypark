"""Tests for GeneratorRegistry configuration."""

import subprocess
import sys

from pathlib import Path

import pytest
import tomllib
import yaml

from privacypark.core.exceptions import CPUOnlyProviderError
from privacypark.datatypes.workflow import Generator
from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import GeneratorRegistry, register_provider


PROVIDERS = GeneratorRegistry.provider_names()
ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_modules_own_their_actor_and_metadata(provider: str) -> None:
    code = f"""
from privacypark.generators.registry import GeneratorRegistry
config = GeneratorRegistry.provider_config({provider!r})
assert config.actor.__module__ == "privacypark.generators.actors.{provider}"
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_provider_behavior_flags() -> None:
    assert GeneratorRegistry.provider_config("dpart").needs_bounds
    dpmm = GeneratorRegistry.provider_config("dpmm")
    assert dpmm.needs_bounds
    assert dpmm.nominal_encoder == "OrdinalEncoder"
    assert not GeneratorRegistry.provider_config("tabpfn").needs_bounds


def test_provider_loading_does_not_import_vendor_package() -> None:
    code = """
import sys
from privacypark.generators.registry import GeneratorRegistry
GeneratorRegistry.provider_config("sdv")
assert "sdv" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_builtin_config() -> None:
    """Builtin provider has no pixi env and no GPU."""
    config = GeneratorRegistry.provider_config("builtin")
    assert config.pixi_env is None
    assert config.num_gpus == 0
    assert config.num_cpus == 1.0


def test_sdv_config() -> None:
    """SDV provider has pixi env and callable num_gpus."""
    config = GeneratorRegistry.provider_config("sdv")
    assert config.pixi_env == "env-sdv"
    assert callable(config.num_gpus)
    assert config.num_gpus("GaussianCopulaSynthesizer") == 0.01
    assert config.num_gpus("TVAESynthesizer") == 0.1


def test_synthcity_config() -> None:
    """SynthCity provider has pixi env and callable num_gpus."""
    config = GeneratorRegistry.provider_config("synthcity")
    assert config.pixi_env == "env-synthcity"
    assert callable(config.num_gpus)
    # Small GPU models
    assert config.num_gpus("pategan") == 0.1
    assert config.num_gpus("ctgan") == 0.1
    assert config.num_gpus("privbayes") == 0.1
    assert config.num_gpus("rtvae") == 0.1
    assert config.num_gpus("ddpm") == 0.1
    # Large GPU models
    assert config.num_gpus("great") == 1.0


@pytest.mark.parametrize(("model", "encoder"), [("privbayes", "kbin"), ("ctgan", "minmax")])
def test_synthcity_binning_is_specific_to_privbayes(model: str, encoder: str) -> None:
    config, _ = GeneratorRegistry.resolve_config(Generator(model=f"synthcity:{model}", name="g"))

    assert config.continuous_encoder == encoder


def test_privatepgm_config() -> None:
    """PrivatePGM's XLA compile-speedup flags live in cpu_env_vars, so GPU runs do not get them."""
    config = GeneratorRegistry.provider_config("privatepgm")
    assert config.pixi_env == "env-privatepgm"
    assert "--xla_backend_optimization_level=0" in config.cpu_env_vars["XLA_FLAGS"]
    assert config.cpu_env_vars["JAX_COMPILATION_CACHE_DIR"].startswith("{scratch}")
    assert config.num_gpus == 0.1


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
        ("synthyverse", "env-synthyverse", "env-synthyverse-cpu"),
        ("synthcity", "env-synthcity", "env-synthcity-cpu"),
    ],
)
def test_cuda_providers_declare_a_cpu_environment(provider: str, gpu_env: str, cpu_env: str) -> None:
    config, _ = GeneratorRegistry.resolve_provider(f"{provider}:any-model")
    assert config.env_for(has_gpus=True) == gpu_env
    assert config.env_for(has_gpus=False) == cpu_env


@pytest.mark.parametrize(
    "provider",
    ["builtin", "dpart", "dpmm", "sdv"],
)
def test_providers_without_a_cpu_variant_keep_one_environment(provider: str) -> None:
    config, _ = GeneratorRegistry.resolve_provider(f"{provider}:any-model")
    assert config.cpu_pixi_env is None
    assert config.env_for(has_gpus=False) == config.pixi_env


def _config(**metadata) -> object:
    from privacypark.generators.registry import ProviderConfig

    return ProviderConfig(actor=AbstractActor, **metadata)


@pytest.mark.parametrize("has_gpus", [True, False])
def test_zero_gpu_reservation_selects_the_cpu_environment(has_gpus: bool) -> None:
    config = _config(pixi_env="env-x", cpu_pixi_env="env-x-cpu", num_gpus=0.0)

    assert config.env_for(has_gpus=has_gpus) == "env-x-cpu"


def test_a_fractional_reservation_still_means_the_gpu_environment() -> None:
    config = _config(pixi_env="env-x", cpu_pixi_env="env-x-cpu", num_gpus=0.01)

    assert config.env_for(has_gpus=True) == "env-x"


def test_zero_reservation_without_a_cpu_environment_keeps_the_only_one() -> None:
    config = _config(pixi_env="env-x", num_gpus=0.0)

    assert config.env_for(has_gpus=True) == "env-x"


def test_iter_pixi_envs_follows_the_available_hardware() -> None:
    generators = [Generator(model="tabpfn:tabpfn", name="a"), Generator(model="sdv:TVAESynthesizer", name="b")]

    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=True) == ["env-sdv", "env-tabpfn"]
    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=False) == ["env-sdv", "env-tabpfn-cpu"]


class TestGeneratorGpuOverride:
    def test_a_zero_override_selects_the_cpu_environment(self) -> None:
        config, _ = GeneratorRegistry.resolve_config(Generator(model="synthcity:ctgan", num_gpus=0))

        assert config.num_gpus == 0
        assert config.env_for(has_gpus=True) == "env-synthcity-cpu"

    def test_a_full_gpu_override_replaces_a_fractional_reservation(self) -> None:
        config, _ = GeneratorRegistry.resolve_config(Generator(model="synthcity:ctgan", num_gpus=1))

        assert config.num_gpus == 1.0
        assert config.env_for(has_gpus=True) == "env-synthcity"

    def test_no_override_keeps_the_registered_reservation(self) -> None:
        config, _ = GeneratorRegistry.resolve_config(Generator(model="synthcity:ctgan"))

        assert config.num_gpus == 0.1

    def test_an_override_on_a_cpu_only_provider_is_refused(self) -> None:
        with pytest.raises(CPUOnlyProviderError, match=r"'bench' sets num_gpus=1.*'dpart' is CPU-only"):
            GeneratorRegistry.resolve_config(Generator(model="dpart:privbayes", name="bench", num_gpus=1))

    def test_both_arms_of_one_model_validate_both_environments(self) -> None:
        generators = [
            Generator(model="synthcity:ctgan", name="ctgan-gpu", num_gpus=1),
            Generator(model="synthcity:ctgan", name="ctgan-cpu", num_gpus=0),
        ]

        assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=True) == ["env-synthcity", "env-synthcity-cpu"]


def test_vendor_tasks_follow_registry_environments() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pixi = config["tool"]["pixi"]
    cpu = {item["environment"] for item in pixi["tasks"]["test-vendors"]["depends-on"]}
    gpu = {item["environment"] for item in pixi["target"]["linux-64-cuda"]["tasks"]["test-vendors"]["depends-on"]}
    configs = [GeneratorRegistry.resolve_provider(f"{provider}:any-model")[0] for provider in PROVIDERS]
    assert cpu == {
        entry.env_for(has_gpus=False).replace("env-", "env-tests-", 1) for entry in configs if entry.pixi_env
    }
    assert gpu == {entry.env_for(has_gpus=True).replace("env-", "env-tests-", 1) for entry in configs if entry.pixi_env}


def test_ci_vendor_matrix_follows_registry_environments() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/test-basic.yml").read_text())
    listed = {entry["environment"] for entry in workflow["jobs"]["test-vendors"]["strategy"]["matrix"]["include"]}
    expected = {
        config.env_for(has_gpus=False).replace("env-", "env-tests-", 1)
        for provider in PROVIDERS
        if (config := GeneratorRegistry.resolve_provider(f"{provider}:any-model")[0]).pixi_env
    }
    assert listed == expected


def test_rap_config() -> None:
    """RAP runs in its own environment and requires a full GPU."""
    config = GeneratorRegistry.provider_config("rap")
    assert config.pixi_env == "env-rap"
    assert config.cpu_pixi_env == "env-rap-cpu"
    assert config.num_gpus == 1


def test_gpu_providers() -> None:
    """Verify GPU-intensive providers are configured correctly."""
    gpu_providers = ["rap", "ctabgan", "tablediffusion", "tabpfn"]
    for provider in gpu_providers:
        config = GeneratorRegistry.provider_config(provider)
        num_gpus = config.num_gpus if not callable(config.num_gpus) else config.num_gpus("default")
        assert num_gpus >= 0.5, f"{provider} should require significant GPU resources"


def test_cpu_only_providers() -> None:
    """Verify CPU-only providers have no GPU allocation."""
    cpu_providers = ["builtin", "dpart", "dpmm"]
    for provider in cpu_providers:
        config = GeneratorRegistry.provider_config(provider)
        assert config.num_gpus == 0, f"{provider} should be CPU-only"


def test_registration_rejects_capability_flag_drift() -> None:
    with pytest.raises(TypeError, match="needs_domain"):

        @register_provider("test_generator_registry", needs_domain=True)
        class FlagWithoutMethod(AbstractActor):
            pass

    with pytest.raises(TypeError, match="needs_domain"):

        @register_provider("test_generator_registry")
        class MethodWithoutFlag(AbstractActor):
            def set_domain(self, domain) -> None: ...
