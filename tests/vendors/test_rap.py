import pytest
import torch

from .abstract import AbstractActorTest


# RAP is a GPU-only generator
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RAP requires a CUDA GPU")


class TestRAPActor(AbstractActorTest):
    """Test suite for RAPActor."""

    provider = "rap"

    @pytest.fixture(
        params=[
            ("rap", {}, {"T": 2}),
            ("rapsoftmax", {}, {"epsilon": 0.1, "T": 2}),
            ("rapsoftmax", {}, {"epsilon": 1000.0, "T": 2}),
        ]
    )
    def actor(self, request):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
