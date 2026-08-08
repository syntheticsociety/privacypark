import pytest

from .abstract import AbstractActorTest


class TestCTABGANActor(AbstractActorTest):
    """Test suite for CTABGANActor."""

    provider = "ctabgan"

    # `batch_size` must stay below 200 so each epoch runs at least one step
    @pytest.fixture(
        params=[
            ("ctabganplus", {"epochs": 5, "batch_size": 50}, {"infer_column_types": True}),
            ("ctabganplus", {"epochs": 5, "batch_size": 50}, {"infer_column_types": False}),
        ]
    )
    def actor(self, request):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
