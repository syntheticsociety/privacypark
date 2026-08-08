"""Tests for GeneratorRegistry configuration."""

import subprocess
import sys

import pytest

from privacypark.datatypes.workflow import Generator
from privacypark.generators.registry import GeneratorRegistry


PROVIDERS = ("builtin", "ctabgan", "dpart", "privatepgm", "rap", "sdv", "synthcity", "tablediffusion", "tabpfn")


def test_all_providers_registered() -> None:
    """Verify all expected providers are registered."""
    assert set(GeneratorRegistry.provider_names()) == set(PROVIDERS)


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
    assert GeneratorRegistry.provider_config("tabpfn").encode_categorical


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


def test_privatepgm_config() -> None:
    """PrivatePGM provider has both pixi env and env_vars."""
    config = GeneratorRegistry.provider_config("privatepgm")
    assert config.pixi_env == "env-privatepgm"
    # JAX must fall back to CPU rather than fail when no GPU is visible
    assert config.env_vars["JAX_PLATFORMS"] == "cuda,cpu"
    assert config.num_gpus == 0.1


@pytest.mark.parametrize(
    ("provider", "gpu_env", "cpu_env"),
    [
        ("ctabgan", "env-ctabgan", "env-ctabgan-cpu"),
        ("privatepgm", "env-privatepgm", "env-privatepgm-cpu"),
        ("tablediffusion", "env-tablediffusion", "env-tablediffusion-cpu"),
        ("tabpfn", "env-tabpfn", "env-tabpfn-cpu"),
    ],
)
def test_cuda_providers_declare_a_cpu_environment(provider: str, gpu_env: str, cpu_env: str) -> None:
    config = GeneratorRegistry.provider_config(provider)
    assert config.env_for(has_gpus=True) == gpu_env
    assert config.env_for(has_gpus=False) == cpu_env


@pytest.mark.parametrize("provider", ["builtin", "dpart", "rap", "sdv", "synthcity"])
def test_providers_without_a_cpu_variant_keep_one_environment(provider: str) -> None:
    config = GeneratorRegistry.provider_config(provider)
    assert config.cpu_pixi_env is None
    assert config.env_for(has_gpus=False) == config.pixi_env


def test_iter_pixi_envs_follows_the_available_hardware() -> None:
    generators = [Generator(model="tabpfn:tabpfn", name="a"), Generator(model="sdv:TVAESynthesizer", name="b")]

    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=True) == ["env-sdv", "env-tabpfn"]
    assert GeneratorRegistry.iter_pixi_envs(generators, has_gpus=False) == ["env-sdv", "env-tabpfn-cpu"]


def test_rap_config() -> None:
    """RAP provider has no pixi env but requires GPU."""
    config = GeneratorRegistry.provider_config("rap")
    assert config.pixi_env is None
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
    cpu_providers = ["builtin", "dpart"]
    for provider in cpu_providers:
        config = GeneratorRegistry.provider_config(provider)
        assert config.num_gpus == 0, f"{provider} should be CPU-only"
