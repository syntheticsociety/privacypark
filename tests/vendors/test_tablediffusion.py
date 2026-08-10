import pytest

from .helpers import make_actor, skip_unless_active


pytestmark = skip_unless_active("tablediffusion")


@pytest.mark.parametrize("model_name", ["dpattentionvae", "dpattentiongan", "dpautogan", "pategan", "tablediffusion"])
def test_models_store_privacy_parameters(model_name):
    actor = make_actor("tablediffusion", model_name, {"cuda": False, "epsilon_target": 3.0, "delta": 4e-6})
    model = actor.get_model_instance()

    assert (model.epsilon_target, model._delta) == (3.0, 4e-6)
