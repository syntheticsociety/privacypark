import pytest

from .abstract import AbstractActorTest


class TestRAPActor(AbstractActorTest):
    """Test suite for RAPActor."""

    provider = "rap"

    @pytest.fixture(
        params=[
            ("rap", {}, {"T": 2}),
            ("rapsoftmax", {}, {"epsilon": 0.0, "T": 2}),
            ("rapsoftmax", {}, {"epsilon": 1000.0, "T": 2}),
        ]
    )
    def actor(self, request, ray_session):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
