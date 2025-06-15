import pandas as pd
import pytest
import ray

from privacypark.generators.actor import CTABGANActor

from .abstract import AbstractActorTest, ray_init, sample_data


class TestCTABGANActor(AbstractActorTest):
    """Test suite for CTABGANActor."""

    RUNTIME_ENV: dict = {}
    ACTOR_CLASS = CTABGANActor

    @pytest.fixture(params=[("ctabganplusdp", {"epochs": 5}, {"sigma": 1.0})])
    def actor(self, request, ray_init):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)

    def test_fit_and_generate(self, ray_init, sample_data):
        actor = self.create_actor("ctabganplusdp", {}, {"sigma": 1.0})
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=100))
        assert isinstance(data, pd.DataFrame)
        # The CTABGANActor returns the generated data with the same columns as the input.
        assert data.shape == (100, sample_data.shape[1])
        assert list(data.columns) == list(sample_data.columns)
