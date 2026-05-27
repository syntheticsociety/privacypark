import numpy as np
import pytest

from packaging.version import Version

from .abstract import AbstractActorTest


# CTAB-GAN+DP requires numpy<2.0
pytestmark = pytest.mark.skipif(
    Version(np.__version__).major >= 2,
    reason="CTAB-GAN+DP requires numpy<2.0; run via `pixi run test-vendors` (env-tests-ctabgan)",
)


class TestCTABGANActor(AbstractActorTest):
    """Test suite for CTABGANActor."""

    provider = "ctabgan"

    @pytest.fixture(
        params=[
            ("ctabganplusdp", {"epochs": 5}, {"eps": 0.0, "infer_column_types": True}),
            ("ctabganplusdp", {"epochs": 5}, {"eps": 1000.0, "infer_column_types": True}),
            ("ctabganplusdp", {"epochs": 5}, {"eps": 0.0, "infer_column_types": False}),
            ("ctabganplusdp", {"epochs": 5}, {"eps": 1000.0, "infer_column_types": False}),
        ]
    )
    def actor(self, request):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
