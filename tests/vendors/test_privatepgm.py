import pandas as pd
import pytest
import ray

from privacypark.generators.actor import PrivatePGMActor

from .abstract import AbstractActorTest


class TestPrivatePGMActor(AbstractActorTest):
    """Test suite for PrivatePGMActor."""

    runtime_env: dict = {"pixi": {"env": "env-privatepgm"}, "env_vars": {"JAX_PLATFORMS": "gpu"}}
    actor_class = PrivatePGMActor
    num_gpus = 0.1

    @pytest.fixture(params=[
        ("aim", {"epsilon": 0.1}),
        ("aim", {"epsilon": 1.0}),
        ("mst", {"epsilon": 1.0, "delta": 1e-9}),
        ("mst", {"epsilon": 0.1})
    ])
    def actor(self, request, ray_session):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)

    def test_aim_with_custom_params(self, sample_data):
        """Test AIM with custom kways and max_model_size parameters."""
        actor = self.create_actor("aim", {"epsilon": 1.0}, fit_params={"kways": 2, "max_model_size": 40})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=50))

        self.assert_valid_generation(data, 50, list(sample_data.columns))
