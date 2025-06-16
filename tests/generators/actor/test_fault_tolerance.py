"""Tests for fault tolerance in actor-based generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import ray

from privacypark.datatypes import Generator
from privacypark.generators.actor import AbstractActor
from privacypark.generators.builtin import ResampleModel
from privacypark.generators.registry import GeneratorRegistry

from tests.fixtures import ray_init, workflow_config  # noqa: F401
from tests.mocks import MockModuleAllFail, MockModuleMixedTasks, MockUI, mock_ui  # noqa: F401


if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Generate deterministic sample DataFrame for testing."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({col: rng.integers(0, 10, size=100) for col in "abcd"})


@pytest.fixture
def sample_domain() -> dict[str, dict[str, str]]:
    """Generate sample domain configuration for testing."""
    return {
        "features": {
            "a": "continuous",
            "b": "ordinal",
            "c": "nominal",
            "d": "ordinal",
        }
    }


@ray.remote(num_cpus=1)
class CrashingActor(AbstractActor):
    """Actor that crashes during generation."""

    def _get_model_cls(self, model_name: str) -> type[ResampleModel]:
        """Get model class that crashes on demand."""

        class SimpleModel(ResampleModel):
            def sample(self, count: int, replace: bool, should_crash: bool = False) -> pd.DataFrame:
                if should_crash:
                    msg = "Actor crash simulation"
                    raise RuntimeError(msg)
                return pd.DataFrame({"a": [1] * count, "b": [2] * count})

        return SimpleModel

    def generate_data(self, model: ResampleModel, count: int) -> pd.DataFrame:
        """Generate data, potentially crashing."""
        if self._gen_params.get("should_crash", False):
            msg = "Simulated actor crash"
            raise RuntimeError(msg)
        return model.sample(count, **self._gen_params)


@pytest.mark.asyncio
async def test_module_handles_partial_failures(workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test that AbstractModule raises RuntimeError when tasks fail."""
    module = MockModuleMixedTasks("test_module", workflow_config, mock_ui)

    # The module should raise an exception when tasks fail
    with pytest.raises(RuntimeError, match="Task 'mixed_tasks' failed: 2/5 subtasks failed"):
        await module.run()


@pytest.mark.asyncio
async def test_module_returns_none_when_all_tasks_fail(workflow_config: WorkflowConfig, mock_ui: MockUI) -> None:
    """Test that AbstractModule raises RuntimeError when all tasks fail."""
    module = MockModuleAllFail("test_module", workflow_config, mock_ui)

    # The module should raise an exception when all tasks fail
    with pytest.raises(RuntimeError, match="Task 'all_crash_tasks' failed: 3/3 subtasks failed"):
        await module.run()


@pytest.mark.asyncio
async def test_actor_crash_handling(ray_init: None, sample_data: pd.DataFrame, mocker: MockerFixture) -> None:
    """Test that the system properly handles actor crashes."""

    def mock_get_model(generator: Generator) -> CrashingActor:
        return CrashingActor.remote(
            generator.model,
            model_params=generator.model_params,
            fit_params=generator.fit_params,
            gen_params=generator.gen_params,
        )

    mocker.patch(
        "privacypark.generators.registry.GeneratorRegistry.get_model_from_config",
        side_effect=mock_get_model,
    )

    config = Generator(
        name="crashing_model",
        model="mock:crashing_model",
        model_params={},
        fit_params={},
        gen_params={"should_crash": True},
    )

    actor = GeneratorRegistry.get_model_from_config(config)
    sample_ray = ray.put(sample_data)

    with pytest.raises(ray.exceptions.RayTaskError):
        await actor.fit_and_generate.remote(sample_ray, 100, _random_seed_offset=0)
