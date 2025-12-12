"""Tests for GeneratorRegistry configuration."""

from privacypark.generators.registry import GeneratorRegistry


def test_all_providers_registered() -> None:
    """Verify all expected providers are registered."""
    expected_providers = {
        "builtin",
        "sdv",
        "synthcity",
        "dpart",
        "rap",
        "ctabgan",
        "privatepgm",
        "tablediffusion",
        "tabpfn",
    }
    assert set(GeneratorRegistry._providers.keys()) == expected_providers


def test_builtin_config() -> None:
    """Builtin provider has no pixi env and no GPU."""
    config = GeneratorRegistry._providers["builtin"]
    assert config.runtime_env == {}
    assert config.num_gpus == 0
    assert config.num_cpus == 1.0


def test_sdv_config() -> None:
    """SDV provider has pixi env and callable num_gpus."""
    config = GeneratorRegistry._providers["sdv"]
    assert config.runtime_env == {"pixi": {"env": "env-sdv"}}
    assert callable(config.num_gpus)
    assert config.num_gpus("GaussianCopulaSynthesizer") == 0.01
    assert config.num_gpus("TVAESynthesizer") == 0.1


def test_synthcity_config() -> None:
    """SynthCity provider has pixi env and callable num_gpus."""
    config = GeneratorRegistry._providers["synthcity"]
    assert config.runtime_env == {"pixi": {"env": "env-synthcity"}}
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
    config = GeneratorRegistry._providers["privatepgm"]
    assert config.runtime_env["pixi"]["env"] == "env-privatepgm"
    assert config.runtime_env["env_vars"]["JAX_PLATFORMS"] == "gpu"
    assert config.num_gpus == 0.1


def test_rap_config() -> None:
    """RAP provider has no pixi env but requires GPU."""
    config = GeneratorRegistry._providers["rap"]
    assert config.runtime_env == {}
    assert config.num_gpus == 1


def test_gpu_providers() -> None:
    """Verify GPU-intensive providers are configured correctly."""
    gpu_providers = ["rap", "ctabgan", "tablediffusion", "tabpfn"]
    for provider in gpu_providers:
        config = GeneratorRegistry._providers[provider]
        num_gpus = config.num_gpus if not callable(config.num_gpus) else config.num_gpus("default")
        assert num_gpus >= 0.5, f"{provider} should require significant GPU resources"


def test_cpu_only_providers() -> None:
    """Verify CPU-only providers have no GPU allocation."""
    cpu_providers = ["builtin", "dpart"]
    for provider in cpu_providers:
        config = GeneratorRegistry._providers[provider]
        assert config.num_gpus == 0, f"{provider} should be CPU-only"
