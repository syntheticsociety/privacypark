import pytest

from .helpers import dataset, make_actor, skip_unless_active
from tests.generators.actor.helpers import model_instance


pytestmark = skip_unless_active("tablediffusion")


@pytest.mark.parametrize("model_name", ["dpattentionvae", "dpattentiongan", "dpautogan", "pategan", "tablediffusion"])
def test_models_store_privacy_parameters(model_name):
    actor = make_actor("tablediffusion", model_name, {"cuda": False, "epsilon_target": 3.0, "delta": 4e-6})
    model = model_instance(actor)

    assert (model.epsilon_target, model._delta) == (3.0, 4e-6)


def test_rdp_alpha_grid_gains_orders():
    from opacus.accountants.rdp import RDPAccountant

    actor = make_actor("tablediffusion", "tablediffusion", {"cuda": False, "epsilon_target": 1.0})
    default_grid = list(RDPAccountant.DEFAULT_ALPHAS)

    actor._widen_rdp_alpha_grid()

    assert (min(RDPAccountant.DEFAULT_ALPHAS), max(RDPAccountant.DEFAULT_ALPHAS)) == (1.01, 486)
    assert set(default_grid) <= set(RDPAccountant.DEFAULT_ALPHAS)


@pytest.mark.parametrize(("epsilon", "delta", "sample_rate"), [(0.1, 1e-9, 1.0), (1000.0, 1e-5, 1 / 98)])
def test_rdp_alpha_grid_contains_opacus_order(epsilon, delta, sample_rate):
    from opacus.accountants.rdp import RDPAccountant
    from opacus.accountants.utils import get_noise_multiplier

    make_actor("tablediffusion", "tablediffusion", {"cuda": False, "epsilon_target": 1.0})._widen_rdp_alpha_grid()
    sigma = get_noise_multiplier(target_epsilon=epsilon, target_delta=delta, sample_rate=sample_rate, epochs=100)
    accountant = RDPAccountant()
    accountant.history = [(sigma, sample_rate, int(100 / sample_rate))]

    _, order = accountant.get_privacy_spent(delta=delta)

    assert min(RDPAccountant.DEFAULT_ALPHAS) < order < max(RDPAccountant.DEFAULT_ALPHAS)


def test_integer_codes_only_used_as_categories():
    data = dataset("mixed_types")  # one floating-point column and one column with five integer categories
    actor = make_actor("tablediffusion", "tablediffusion", {"cuda": False, "epsilon_target": 10.0, "epoch_target": 1})

    model = actor.fit_model(data)
    generated = actor.generate(model, 10)

    assert model.data_dim == 1 + 5  # one input for the floating-point column and one per category
    assert generated.dtypes.to_dict() == data.dtypes.to_dict()
