import pytest


pytest.importorskip("dpmm", reason="dpmm not installed; run the dpmm vendor environment")

import pandas as pd

from .helpers import SEED, dataset, infer_bounds, make_actor
from tests.generators.actor.helpers import model_instance


def mixed_frame() -> pd.DataFrame:
    """Return encoded toy data, as if it had come from a preprocessor output."""
    return pd.DataFrame(
        {
            "minmax__x": [index / 63 for index in range(64)],
            "ordinal_auto__group": [index % 4 for index in range(64)],
        }
    )


def dpmm_actor(model="mst", model_params=None, data=None):
    frame = mixed_frame() if data is None else data
    return make_actor("dpmm", model, model_params or {"epsilon": 1.0}, data=frame)


def budgets(pipeline) -> tuple[float, float]:
    """Return model and processing budgets."""
    return pipeline.gen.epsilon, pipeline.proc.binner_settings["epsilon"]


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
def test_budget_and_privtree_policy_are_fixed(model: str) -> None:
    pipeline = model_instance(dpmm_actor(model, {"epsilon": 2.0}))

    assert budgets(pipeline) == (pytest.approx(1.8), pytest.approx(0.2))
    assert pipeline.proc.binner_type == "priv-tree"
    assert pipeline.proc.binner_settings["n_bins"] == "auto"


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
def test_max_model_size_and_compress_reach_the_mechanism(model: str) -> None:
    params = {"epsilon": 1.0, "max_model_size": 40, "compress": False}
    mechanism = model_instance(dpmm_actor(model, params)).gen.generator

    assert mechanism.max_model_size == 40
    assert not mechanism.compress


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
def test_the_defaults_keep_dpmm_uncapped_and_compressed(model: str) -> None:
    mechanism = model_instance(dpmm_actor(model)).gen.generator

    assert mechanism.max_model_size is None
    assert mechanism.compress


def test_category_codes_survive_the_round_trip() -> None:
    data = mixed_frame()
    generated = dpmm_actor(data=data).fit_and_generate(data, count=32, _random_seed=SEED)

    assert set(generated["ordinal_auto__group"]) <= set(data["ordinal_auto__group"])
    assert generated["minmax__x"].between(0.0, 1.0).all()


def test_a_code_outside_the_bounds_is_refused() -> None:
    data = mixed_frame()
    actor = make_actor("dpmm", "mst", {"epsilon": 1.0})
    bounds = infer_bounds(data)
    bounds["ordinal_auto__group"] = {"categories": [0, 1]}
    actor.set_bounds(bounds)

    with pytest.raises(ValueError, match="outside its bounds"):
        actor.fit_and_generate(data, count=8, _random_seed=SEED)


def test_the_same_seed_does_not_reproduce_dpmm_row_for_row() -> None:
    """Confirm that OpenDP noise makes dpmm non-reproducible."""
    data = dataset("two_continuous")
    first = make_actor("dpmm", "mst", {"epsilon": 1.0}, data=data).fit_and_generate(data, count=32, _random_seed=SEED)
    second = make_actor("dpmm", "mst", {"epsilon": 1.0}, data=data).fit_and_generate(data, count=32, _random_seed=SEED)

    assert not first.equals(second)
