import pandas as pd
import pytest
import ray

from privacypark.generators.actor import PrivatePGMActor

from .abstract import AbstractActorTest, ray_session, sample_data


class TestPrivatePGMActor(AbstractActorTest):
    """Test suite for PrivatePGMActor."""

    runtime_env: dict = {"pixi": {"env": "env-privatepgm"}, "env_vars": {"JAX_PLATFORMS": "gpu"}}
    actor_class = PrivatePGMActor
    num_gpus = 0.1

    @pytest.fixture(params=[("aim", {"epsilon": 1.0}), ("mst", {"epsilon": 1.0})])
    def actor(self, request, ray_session):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)

    @pytest.mark.parametrize("model_name", ["aim", "mst"])
    @pytest.mark.parametrize("epsilon", [0.1, 1.0, 10.0])
    def test_different_epsilons(self, sample_data, model_name, epsilon):
        actor = self.create_actor(model_name, {"epsilon": epsilon})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=100))

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (100, 4)
        assert list(data.columns) == list(sample_data.columns)

    def test_aim_with_custom_params(self, sample_data):
        """Test AIM with custom kways and max_model_size parameters."""
        actor = self.create_actor("aim", {"epsilon": 1.0}, fit_params={"kways": 2, "max_model_size": 40})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=50))

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (50, 4)
        assert list(data.columns) == list(sample_data.columns)

    def test_mst_basic(self, sample_data):
        """Test MST basic functionality."""
        actor = self.create_actor("mst", {"epsilon": 1.0, "delta": 1e-9})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=100))

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (100, 4)
        assert list(data.columns) == list(sample_data.columns)
