import pandas as pd
import pytest
import ray

from privacypark.generators.actor import DPartActor

from .abstract import AbstractActorTest, ray_init, sample_data


class TestDPartActor(AbstractActorTest):
    """Test suite for DPartActor."""

    RUNTIME_ENV: dict = {"pixi": {"env": "env-dpart"}}
    ACTOR_CLASS = DPartActor

    @pytest.fixture(params=[("privbayes", {"epsilon": 1.0}), ("dpsynthpop", {"epsilon": 1.0}), ("independent", {})])
    def actor(self, request, ray_init):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)

    @pytest.mark.parametrize("model_name", ["privbayes", "dpsynthpop"])
    @pytest.mark.parametrize("epsilon", [0.1, 1.0, 10.0])
    def test_different_epsilons(self, ray_init, sample_data, model_name, epsilon):
        actor = self.create_actor(model_name, {"epsilon": epsilon})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=100))

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (100, 4)
        assert list(data.columns) == list(sample_data.columns)

    def test_no_params_required(self, ray_init, sample_data):
        actor = self.create_actor("independent", {})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=100))

        assert isinstance(data, pd.DataFrame)
        assert data.shape[0] == 100
        assert list(data.columns) == list(sample_data.columns)
