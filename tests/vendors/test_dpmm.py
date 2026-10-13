import pytest


pytest.importorskip("dpmm", reason="dpmm not installed; run the dpmm vendor environment")

import pandas as pd

from privacypark.generators.actors.base import DEFAULT_DELTA
from privacypark.generators.actors.dpmm import DPMMActor

from .helpers import SEED, dataset, infer_bounds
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
    actor = DPMMActor(model, model_params=model_params or {"epsilon": 1.0}, seed=SEED)
    bounds = infer_bounds(frame)
    if "ordinal_auto__group" in frame:
        bounds["ordinal_auto__group"] = {"categories": [0, 1, 2, 3]}
    actor.set_bounds(bounds)
    return actor


def budgets(pipeline) -> tuple[float, float]:
    """Return model and processing budgets."""
    return pipeline.gen.epsilon, pipeline.proc.binner_settings["epsilon"]


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
def test_budget_and_privtree_policy_are_fixed(model: str) -> None:
    actor = dpmm_actor(model, {"epsilon": 2.0})
    pipeline = model_instance(actor)

    assert budgets(pipeline) == (pytest.approx(1.8), pytest.approx(0.2))
    assert pipeline.proc.binner_type == "priv-tree"
    assert pipeline.proc.binner_settings["n_bins"] == "auto"
    assert actor.run_metadata == {"delta": DEFAULT_DELTA, "cdp_rho": pipeline.gen.generator.rho}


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


def test_the_same_seed_does_not_reproduce_dpmm_row_for_row() -> None:
    """Confirm that OpenDP noise makes dpmm non-reproducible."""
    data = dataset("two_continuous")
    first = dpmm_actor(data=data).fit_and_generate(data, count=32, _random_seed=SEED)
    second = dpmm_actor(data=data).fit_and_generate(data, count=32, _random_seed=SEED)

    assert not first.equals(second)
