import numpy as np
import pandas as pd
import pytest

from .helpers import dataset, make_actor, skip_unless_active
from tests.generators.actor.helpers import MockModel, model_instance


pytestmark = skip_unless_active("tablediffusion")


@pytest.mark.parametrize("model_name", ["pategan", "tablediffusion", "wgan"])
def test_models_store_privacy_parameters(model_name):
    actor = make_actor("tablediffusion", model_name, {"cuda": False, "epsilon_target": 3.0, "delta": 4e-6})
    model = model_instance(actor)

    assert (model.epsilon_target, model._delta) == (3.0, 4e-6)


def test_dpautogan_is_disabled():
    actor = make_actor("tablediffusion", "dpautogan", {"cuda": False, "epsilon_target": 3.0})

    with pytest.raises(ValueError, match=r"dpautogan is disabled"):
        model_instance(actor)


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


@pytest.mark.parametrize("model_name", ["pategan", "wgan"])
@pytest.mark.parametrize("missing_code", [False, True])
def test_gans_encode_and_decode_categories_with_upstream_processor(model_name, missing_code, mocker):
    """Check the upstream processor with a mock model."""
    codes = np.arange(4, dtype=float) - int(missing_code)
    data = pd.DataFrame({"minmax__value": [10.0, 20.0, 30.0, 40.0], "ordinal__label": codes})

    class RawArrayModel(MockModel):
        def fit(self, df, *, n_epochs, epsilon):
            self.data = df

        def sample(self, *, n):
            scores = np.eye(4)[::-1] * 1.1 - 0.8
            return np.column_stack((np.full(n, 0.5), scores))

    actor = make_actor("tablediffusion", model_name, {"cuda": False, "epsilon_target": 1.0})
    actor._load_models()  # Add the library to sys.path before mocking the model.
    mocker.patch.object(actor, "_get_model_cls", return_value=RawArrayModel)

    model = actor.fit_model(data)
    generated = actor.generate(model, 4)

    assert isinstance(model.data, np.ndarray)
    assert model.data.shape == (4, 5)
    np.testing.assert_array_equal(model.data[:, 1:], np.eye(4))
    np.testing.assert_allclose(model.data[:, 0], [0, 1 / 3, 2 / 3, 1])
    expected = pd.DataFrame({"minmax__value": [25.0] * 4, "ordinal__label": codes[::-1]})
    pd.testing.assert_frame_equal(generated, expected)


def test_columns_whose_names_share_a_prefix_fit_and_sample():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "nominal_as_ordinal_auto__a": rng.integers(0, 3, 64),
            "nominal_as_ordinal_auto__a_b": rng.integers(0, 4, 64),
            "minmax__x": rng.uniform(0, 1, 64),
        }
    )
    actor = make_actor("tablediffusion", "tablediffusion", {"cuda": False, "epsilon_target": 10.0, "epoch_target": 1})

    generated = actor.generate(actor.fit_model(data), 10)

    assert list(generated.columns) == list(data.columns)
    assert len(generated) == 10
    assert generated["nominal_as_ordinal_auto__a"].isin(range(3)).all()
    assert generated["nominal_as_ordinal_auto__a_b"].isin(range(4)).all()
