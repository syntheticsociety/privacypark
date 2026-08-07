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

    # `batch_size` must be below 200: the RDP accountant needs a sampling rate q = batch_size/n_rows between 0 and 1
    # and don't use eps=0.0: compute_sigma raises "No noise scale reaches eps=0.0" otherwise
    @pytest.fixture(
        params=[
            ("ctabganplusdp", {"epochs": 5, "batch_size": 50}, {"eps": 1.0, "infer_column_types": True}),
            ("ctabganplusdp", {"epochs": 5, "batch_size": 50}, {"eps": 1000.0, "infer_column_types": True}),
            ("ctabganplusdp", {"epochs": 5, "batch_size": 50}, {"eps": 1.0, "infer_column_types": False}),
            ("ctabganplusdp", {"epochs": 5, "batch_size": 50}, {"eps": 1000.0, "infer_column_types": False}),
        ]
    )
    def actor(self, request):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
