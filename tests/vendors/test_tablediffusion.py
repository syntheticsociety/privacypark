import pytest

from .helpers import make_actor, skip_unless_active
from tests.generators.actor.helpers import model_instance


pytestmark = skip_unless_active("tablediffusion")


@pytest.mark.parametrize("model_name", ["dpattentionvae", "dpattentiongan", "dpautogan", "pategan", "tablediffusion"])
def test_models_store_privacy_parameters(model_name):
    actor = make_actor("tablediffusion", model_name, {"cuda": False, "epsilon_target": 3.0, "delta": 4e-6})
    model = model_instance(actor)

    assert (model.epsilon_target, model._delta) == (3.0, 4e-6)


def test_rdp_alpha_grid_gains_orders_close_to_one():
    from opacus.accountants.rdp import RDPAccountant

    actor = make_actor("tablediffusion", "tablediffusion", {"cuda": False, "epsilon_target": 1.0})
    default_grid = list(RDPAccountant.DEFAULT_ALPHAS)

    actor._widen_rdp_alpha_grid()

    assert 1.01 in RDPAccountant.DEFAULT_ALPHAS
    assert set(default_grid) <= set(RDPAccountant.DEFAULT_ALPHAS)
