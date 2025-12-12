import pytest

from .abstract import AbstractActorTest


class TestDPartActor(AbstractActorTest):
    """Test suite for DPartActor."""

    provider = "dpart"
    # Use CSV string method to avoid NumPy serialization issues
    generator_method = "fit_and_generate_csv_string"

    @pytest.fixture(
        params=[
            ("privbayes", {"epsilon": 0.1}),
            ("privbayes", {"epsilon": 1000.0}),
            ("dpsynthpop", {"epsilon": 0.1}),
            ("dpsynthpop", {"epsilon": 1000.0}),
            ("independent", {}),
        ]
    )
    def actor(self, request, ray_session):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)
