import pytest

from privacypark.generators.actor import TableDiffusionActor

from .abstract import AbstractActorTest


class TestTableDiffusionActor(AbstractActorTest):
    """Test suite for TableDiffusionActor."""

    runtime_env: dict = {"pixi": {"env": "env-tablediffusion"}}
    actor_class = TableDiffusionActor
    num_gpus = 1.0
    # Use CSV string method to avoid NumPy serialization issues between environments
    generator_method = "fit_and_generate_csv_string"

    @pytest.fixture(
        params=[
            ("tablediffusion", {"epoch_target": 2, "epsilon_target": 1.}),
            ("tablediffusion", {"epoch_target": 2, "epsilon_target": 1000.0}),
            # ("wgan", {"epoch_target": 2, "epsilon_target": 0.1}),
            # ("wgan", {"epoch_target": 2, "epsilon_target": 1000.}),
            # ("pategan", {"epoch_target": 2, "epsilon_target": 0.1}),
            # ("pategan", {"epoch_target": 2, "epsilon_target": 1000.0}),
        ]
    )
    def actor(self, request, ray_session):
        """Create a TableDiffusion actor with various models and epsilon values for testing."""
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)
