import pytest

from .abstract import AbstractActorTest


pytest.importorskip(
    "tablediffusion", reason="tablediffusion not installed; run via `pixi run test-vendors` (env-tests-tablediffusion)"
)


class TestTableDiffusionActor(AbstractActorTest):
    """Test suite for TableDiffusionActor."""

    provider = "tablediffusion"

    @pytest.fixture(
        params=[
            ("tablediffusion", {"epoch_target": 2, "epsilon_target": 1.0}),
            ("tablediffusion", {"epoch_target": 2, "epsilon_target": 1000.0}),
            # ("wgan", {"epoch_target": 2, "epsilon_target": 0.1}),
            # ("wgan", {"epoch_target": 2, "epsilon_target": 1000.}),
            # ("pategan", {"epoch_target": 2, "epsilon_target": 0.1}),
            # ("pategan", {"epoch_target": 2, "epsilon_target": 1000.0}),
        ]
    )
    def actor(self, request):
        """Create a TableDiffusion actor with various models and epsilon values for testing."""
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)

    @pytest.mark.parametrize(
        "model_name", ["dpattentionvae", "dpattentiongan", "dpautogan", "pategan", "tablediffusion"]
    )
    def test_models_store_privacy_parameters(self, model_name):
        actor = self.create_actor(model_name, {"cuda": False, "epsilon_target": 3.0, "delta": 4e-6})

        model = actor.get_model_instance()

        assert (model.epsilon_target, model._delta) == (3.0, 4e-6)
