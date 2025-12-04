import pandas as pd
import pytest
import ray

from privacypark.generators.actor import CTABGANActor

from .abstract import AbstractActorTest


class TestCTABGANActor(AbstractActorTest):
    """Test suite for CTABGANActor."""

    runtime_env: dict = {}
    actor_class = CTABGANActor

    @pytest.fixture(params=[("ctabganplusdp", {"epochs": 5}, {"sigma": 1.0})])
    def actor(self, request, ray_session):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
