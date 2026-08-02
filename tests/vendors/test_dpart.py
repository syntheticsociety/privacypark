import pytest

from .abstract import AbstractActorTest


pytest.importorskip("dpart", reason="dpart not installed; run via `pixi run test-vendors` (env-tests-dpart)")


class TestDPartActor(AbstractActorTest):
    """Test suite for DPartActor."""

    provider = "dpart"

    @pytest.fixture(
        params=[
            ("privbayes", {"epsilon": 0.1}),
            ("privbayes", {"epsilon": 1000.0}),
            ("dpsynthpop", {"epsilon": 0.1}),
            ("dpsynthpop", {"epsilon": 1000.0}),
            ("independent", {}),
        ]
    )
    def actor(self, request):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)

    @pytest.mark.parametrize(
        ("model_name", "dependency_epsilon", "column_epsilon"),
        [("privbayes", 0.5, 0.25), ("dpsynthpop", 0, 0.5), ("independent", 0, 0.5)],
    )
    def test_models_use_epsilon_from_fit_params(
        self, model_name, dependency_epsilon, column_epsilon, data_two_continuous
    ):
        actor = self.create_actor(model_name, fit_params={"epsilon": 1.0})

        model = actor.fit_model(data_two_continuous)

        assert model.dep_manager.epsilon == dependency_epsilon
        assert {method.epsilon for method in model.methods.values()} == {column_epsilon}
