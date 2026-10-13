"""Regression tests for dpmm's score calibration and public domain handling."""

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("dpmm")

from dpmm.models import priv_bayes
from dpmm.models.base.mbi import Dataset, Domain
from dpmm.models.priv_bayes import MI

from privacypark.generators.actors._dpmm import PublicDomainBinner
from privacypark.generators.actors.dpmm import DPMMActor


@pytest.mark.parametrize("rows", [1, 10, 100_000])
def test_nmi_calibration(rows: int) -> None:
    DPMMActor._load_models()
    data = Dataset(pd.DataFrame({"a": np.zeros(rows), "b": np.zeros(rows)}), Domain(["a", "b"], [2, 2]))
    mechanism = priv_bayes.ExponentialMechanism(data, epsilon=0.5)

    probabilities = mechanism(np.array([0.0, 1.0]))

    assert mechanism.delta == 4.0
    assert np.log(probabilities[1] / probabilities[0]) == pytest.approx(0.5 / (2 * 2))
    assert mechanism(np.array([-1e-14, 1 + 1e-14])) == pytest.approx(probabilities)


def test_nmi_can_change_by_one() -> None:
    domain = Domain(["a", "b"], [2, 2])
    constant = pd.DataFrame({"a": np.zeros(1000, dtype=int), "b": np.zeros(1000, dtype=int)})
    adjacent = constant.copy()
    adjacent.iloc[-1] = 1

    assert MI(Dataset(constant, domain))(("a",), "b") == 0.0
    assert MI(Dataset(adjacent, domain))(("a",), "b") == pytest.approx(1.0)


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
@pytest.mark.parametrize("rare", [False, True])
def test_sample_constants(model: str, rare: bool) -> None:
    data = pd.DataFrame(
        {
            "ordinal__event": [0] * 10,
            "minmax__value": [0.25] * 10,
            "minmax__other": np.linspace(0, 1, 10),
        }
    )
    if rare:
        data.loc[9, "ordinal__event"] = 1
        data.loc[9, "minmax__value"] = 0.75
    actor = DPMMActor(model, model_params={"epsilon": 0.1, "n_jobs": 1}, seed=42)
    actor.set_bounds(
        {
            "ordinal__event": {"categories": [0, 1]},
            "minmax__value": {"min": 0.0, "max": 1.0},
            "minmax__other": {"min": 0.0, "max": 1.0},
        }
    )
    pipeline = actor.fit_model(data)
    generated = actor.generate_data(pipeline, 64)
    pd.testing.assert_frame_equal(generated, actor.generate_data(pipeline, 64))

    assert pipeline.proc.bin_domain["ordinal__event"] == 2
    assert [binner.epsilon for binner in pipeline.proc.binners.values()] == pytest.approx([0.005, 0.005])
    assert generated.shape == (64, 3)
    assert generated.columns.tolist() == data.columns.tolist()
    assert set(generated["ordinal__event"]) <= {0, 1}
    assert generated["minmax__value"].between(0.0, 1.0).all()
    # An unobserved public category survives inversion instead of being overwritten.
    encoded = pd.DataFrame({"ordinal__event": [1], "minmax__value": [0], "minmax__other": [0]})
    assert pipeline.proc.inverse_transform(encoded)["ordinal__event"].iloc[0] == 1


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
def test_categorical_sample_constant(model: str) -> None:
    actor = DPMMActor(model, model_params={"epsilon": 0.1, "n_jobs": 1}, seed=42)
    actor.set_bounds({"ordinal__event": {"categories": [0, 1]}})

    generated = actor.fit_and_generate(pd.DataFrame({"ordinal__event": [0] * 10}), count=64)

    assert len(generated) == 64
    assert set(generated["ordinal__event"]) <= {0, 1}


@pytest.mark.parametrize("model", ["aim", "mst", "privbayes"])
@pytest.mark.parametrize("edges", [[0.0, 1.0], [0.0, 0.0, 0.5, 0.5, 1.0, 1.0]])
def test_private_bins(model: str, edges: list, monkeypatch) -> None:
    from dpmm.processing.binners import PrivTreeBinner

    def private_bins(binner, values):
        # Fix private tree output, retaining real encoding and inverse sampling.
        binner.bins = edges
        binner.n_bins = len(edges) - 1
        binner.dtype = values.dtype
        binner.spent_epsilon = binner.epsilon

    monkeypatch.setattr(PrivTreeBinner, "fit", private_bins)
    actor = DPMMActor(model, model_params={"epsilon": 0.1, "n_jobs": 1}, seed=42)
    actor.set_bounds({"minmax__value": {"min": 0.0, "max": 1.0}})

    generated = actor.fit_and_generate(pd.DataFrame({"minmax__value": [0.25] * 10}), count=1000)

    assert len(generated) == 1000
    assert generated["minmax__value"].between(0.0, 1.0).all()
    assert generated["minmax__value"].min() < generated["minmax__value"].max()


def test_shared_rng(monkeypatch) -> None:
    original_fit = PublicDomainBinner.fit

    def consume_randomness(binner, data):
        original_fit(binner, data)
        binner.random_state.uniform()

    monkeypatch.setattr(PublicDomainBinner, "fit", consume_randomness)
    actor = DPMMActor("mst", seed=42)
    actor.set_bounds({"ordinal__event": {"categories": [0, 1]}})
    prepared = actor.prepare_data(pd.DataFrame({"ordinal__event": [0, 1]}))
    pipeline = actor.build_model(prepared, n_jobs=1)
    monkeypatch.setattr(pipeline.gen, "fit", lambda *args, **kwargs: None)

    actor.fit(pipeline, prepared)

    assert pipeline.random_state.uniform() == np.random.RandomState(42).uniform(size=2)[1]
