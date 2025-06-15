import pandas as pd
import pytest
import ray

from privacypark.generators.actor import RAPActor

from .abstract import AbstractActorTest, ray_init, sample_data


class TestRAPActor(AbstractActorTest):
    """Test suite for RAPActor."""

    RUNTIME_ENV: dict = {}
    NUM_GPUS = 0.5
    ACTOR_CLASS = RAPActor

    @pytest.fixture(params=[("rap", {}, {"T": 2}), ("rapsoftmax", {}, {"epsilon": 1.0, "T": 2})])
    def actor(self, request, ray_init):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)

    @pytest.mark.parametrize("epsilon", [0.1, 1.0, 10.0])
    def test_different_epsilons(self, ray_init, sample_data, epsilon):
        actor = self.create_actor("rapsoftmax", fit_params={"epsilon": epsilon, "T": 2})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=100))

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (100, 4)
        assert list(data.columns) == list(sample_data.columns)
