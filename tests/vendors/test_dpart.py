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
