import pytest

from privacypark.generators.actor import CTABGANActor

from .abstract import AbstractActorTest


class TestCTABGANActor(AbstractActorTest):
    """Test suite for CTABGANActor."""

    runtime_env: dict = {}
    actor_class = CTABGANActor

    @pytest.fixture(params=[
        ("ctabganplusdp", {"epochs": 5}, {"eps": 0., "infer_column_types": True}),
        ("ctabganplusdp", {"epochs": 5}, {"eps": 1000., "infer_column_types": True}),
        ("ctabganplusdp", {"epochs": 5}, {"eps": 0., "infer_column_types": False}),
        ("ctabganplusdp", {"epochs": 5}, {"eps": 1000., "infer_column_types": False})
    ])
    def actor(self, request, ray_session):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
