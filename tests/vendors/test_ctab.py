import pytest

from .abstract import AbstractActorTest


class TestCTABGANActor(AbstractActorTest):
    """Test suite for CTABGANActor."""

    provider = "ctabgan"
    # Use CSV string method to avoid NumPy serialization issues
    generator_method = "fit_and_generate_csv_string"

    @pytest.fixture(
        params=[
            ("ctabganplusdp", {"epochs": 5}, {"eps": 0.0, "infer_column_types": True}),
            ("ctabganplusdp", {"epochs": 5}, {"eps": 1000.0, "infer_column_types": True}),
            ("ctabganplusdp", {"epochs": 5}, {"eps": 0.0, "infer_column_types": False}),
            ("ctabganplusdp", {"epochs": 5}, {"eps": 1000.0, "infer_column_types": False}),
        ]
    )
    def actor(self, request, ray_session):
        model_name, model_params, fit_params = request.param
        return self.create_actor(model_name, model_params, fit_params)
