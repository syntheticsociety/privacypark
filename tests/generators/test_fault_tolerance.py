"""Tests for actor fault tolerance and error handling."""

import asyncio

import pandas as pd
import pytest
import ray

from privacypark.datatypes import DomainConfig, FeatureType, Generator
from privacypark.generators.actor import AbstractActor
from privacypark.generators.builtin import ResampleModel
from privacypark.generators.flow import generate_sample
from privacypark.modules.base.module import AbstractModule

from .abstract import ray_init, sample_data


# Create a custom actor that crashes on demand
@ray.remote(num_cpus=1)
class CrashingActor(AbstractActor):
    """A Ray actor that crashes on demand for testing fault tolerance."""

    def _get_model_cls(self, model_name):
        # Simple pass-through model class
        class SimpleModel(ResampleModel):
            def sample(self, *args, **kwargs):
                if kwargs.pop("should_crash", False):
                    # Simulate a crash
                    raise RuntimeError("Actor crash simulation")
                return super().sample(*args, **kwargs)

        return SimpleModel

    def generate_data(self, model, count: int):
        crash = self._gen_params.get("should_crash", False)
        if crash:
            # Simulate a segfault or other catastrophic error
            ray.actor.exit_actor()
        return model.sample(count, **self._gen_params)


class MockModule(AbstractModule):
    """A mock module for testing error handling."""

    def __init__(self, name="test_module"):
        # Initialize without parent call to avoid UI dependency
        self.name = name
        self.logger = None  # Will be set in run method

    async def run(self):
        """Run a test with a mixture of succeeding and failing tasks."""
        import logging

        self.logger = logging.getLogger("test_module")

        # Create both normal and crashing futures
        normal_futures = [self._normal_task(i) for i in range(3)]
        crash_futures = [self._crashing_task(i) for i in range(2)]

        # Mix them together
        all_futures = normal_futures + crash_futures

        # The collect method should handle the crashing futures and continue with the normal ones
        results = await self._collect_futures_with_progress(all_futures, "mixed_tasks")

        # Results should be None because of the crashing futures
        return results

    async def _normal_task(self, i):
        await asyncio.sleep(0.1)
        return f"normal_result_{i}"

    async def _crashing_task(self, i):
        await asyncio.sleep(0.2)
        raise RuntimeError(f"Simulated crash in task {i}")

    async def update_status(self, status):
        pass

    async def update_task(self, task, progress, total):
        pass


@pytest.mark.asyncio
async def test_module_error_handling():
    """Test that the AbstractModule correctly handles task failures."""
    module = MockModule()
    result = await module.run()

    # The result should be None because at least one task failed
    assert result is None


@pytest.mark.asyncio
async def test_actor_crash_handling(ray_init, sample_data, monkeypatch):
    """Test that the system properly handles actor crashes."""

    # Create a crashing actor configuration
    crashing_config = Generator(
        name="crashing_model",
        model="mock:crashing_model",
        model_params={},
        fit_params={},
        gen_params={},
    )

    # Create a simple domain configuration
    domain = DomainConfig(features=dict.fromkeys(sample_data.columns, FeatureType.ordinal))

    # Define the mock implementation
    def get_model_mock(g):
        if g.model == "mock:crashing_model":
            return CrashingActor.remote(g.model, model_params=g.model_params, fit_params=g.fit_params, gen_params=g.gen_params)
        pytest.fail(f"Unexpected model: {g.model}")

    monkeypatch.setattr("privacypark.generators.registry.GeneratorRegistry.get_model_from_config", get_model_mock)

    crashing_config.gen_params = {"should_crash": True}
    with pytest.raises(ray.exceptions.ActorDiedError):
        # This should crash
        await generate_sample(sample_data, domain, crashing_config, 0, 100)

    # This should succeed
    crashing_config.gen_params = {"should_crash": False}
    result = await generate_sample(sample_data, domain, crashing_config, 0, 100)
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == 100
    assert list(result.columns) == list(sample_data.columns)


@pytest.mark.asyncio
async def test_actor_timeout_handling(ray_init, sample_data, monkeypatch):
    """Test that the system properly handles actor timeouts."""

    # Create a custom actor that hangs instead of crashing
    @ray.remote(num_cpus=1)
    class HangingActor(AbstractActor):
        def _get_model_cls(self, model_name):
            class HangingModel(ResampleModel):
                def sample(self, *args, **kwargs):
                    if kwargs.pop("should_hang", False):
                        # Simulate a hang
                        import time

                        time.sleep(10)  # This should trigger the timeout
                    return super().sample(*args, **kwargs)

            return HangingModel

    def get_mock_model(g):
        if g.model == "mock:hanging_model":
            return HangingActor.remote(g.model, model_params=g.model_params, fit_params=g.fit_params, gen_params=g.gen_params)
        pytest.fail(f"Unexpected model: {g.model}")

    monkeypatch.setattr("privacypark.generators.registry.GeneratorRegistry.get_model_from_config", get_mock_model)

    # Create a hanging actor configuration
    hanging_config = Generator(
        name="hanging_model",
        model="mock:hanging_model",
        model_params={},
        fit_params={},
        gen_params={},
    )

    domain = DomainConfig(features=dict.fromkeys(sample_data.columns, FeatureType.ordinal))

    hanging_config.gen_params = {"should_hang": True}
    with pytest.raises(asyncio.TimeoutError):
        await generate_sample(sample_data, domain, hanging_config, 1, 100, timeout_generation=1)

    hanging_config.gen_params = {"should_hang": False}
    result = await generate_sample(sample_data, domain, hanging_config, 1, 100)
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == 100
    assert list(result.columns) == list(sample_data.columns)

