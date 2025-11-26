"""Tests for the Ray Pixi runtime environment plugin."""

import os
import sys

from collections.abc import Generator

import pytest
import ray

from ray.exceptions import RuntimeEnvSetupError


@pytest.fixture(autouse=True)
def _setup_ray() -> Generator:
    """Initialize Ray for each test with plugin registered."""
    os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi.PixiPlugin"}]'
    ray.init(ignore_reinit_error=True, num_cpus=2, include_dashboard=False)
    yield
    ray.shutdown()


# Helper to create remote task that returns Python info
@ray.remote
def get_python_info() -> dict[str, str]:
    return {"executable": sys.executable, "prefix": sys.prefix}


def _run_with_pixi(
    env: str, execution_method: str | None = None, timeout_s: int = 30
) -> dict[str, str]:
    runtime_env: dict = {
        "pixi": {"env": env},
        "config": {"setup_timeout_seconds": timeout_s},
    }
    if execution_method:
        runtime_env["pixi"]["execution_method"] = execution_method
    return ray.get(get_python_info.options(runtime_env=runtime_env).remote())


@pytest.mark.parametrize(
    ("env", "execution_method", "expected_in_executable"),
    [
        ("env-tests", "pixi-prefix", ["env-tests", "/bin/python"]),
        ("env-tests", "pixi-run", ["env-tests", "pixi"]),
        ("env-tests", None, ["env-tests", "/bin/python"]),
        ("env-dpart", "pixi-prefix", ["env-dpart", "/bin/python"]),
        ("default", "pixi-prefix", ["default", "/bin/python"]),
    ],
)
def test_pixi_execution_methods(
    env: str,
    execution_method: str | None,
    expected_in_executable: list[str],
) -> None:
    """Test that the plugin correctly sets up Python executable for different environments and methods."""
    result = _run_with_pixi(env, execution_method)

    for expected in expected_in_executable:
        assert expected in result["executable"].lower()



def test_environment_switching() -> None:
    """Test that the plugin can switch between consecutive environments."""
    baseline = _run_with_pixi("env-tests")
    result = _run_with_pixi("default")

    assert "env-tests" in baseline["executable"]
    assert "default" in result["executable"]
    assert baseline["executable"] != result["executable"]


@pytest.mark.parametrize(
    ("config", "expected_error"),
    [
        ({"env": "nonexistent_env"}, "does not exist"),
        ({"env": "env-tests", "execution_method": "invalid"}, "Unsupported execution method"),
    ],
)
def test_invalid_configurations(config: dict, expected_error: str) -> None:
    """Test that the plugin raises errors for invalid configurations."""

    @ray.remote
    def should_fail() -> str:
        return "This should not run"

    with pytest.raises(RuntimeEnvSetupError, match=expected_error):
        ray.get(
            should_fail.options(
                runtime_env={
                    "pixi": config,
                    "config": {"setup_timeout_seconds": 10},
                }
            ).remote()
        )


def test_plugin_does_not_interfere_when_not_used() -> None:
    """Test that tasks run normally when pixi runtime_env is not specified."""

    @ray.remote
    def simple_task() -> str:
        return "success"

    assert ray.get(simple_task.remote()) == "success"
