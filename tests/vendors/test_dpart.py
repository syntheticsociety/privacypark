from __future__ import annotations

import pytest


pytest.importorskip("sklearn", reason="dpart's tests need scikit-learn; run `pixi run -e env-tests-dpart pytest`")

import logging
import math

from types import SimpleNamespace

import numpy as np
import pandas as pd

from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from privacypark.generators.actors.dpart import _public_categories
from privacypark.generators.preprocessing import get_bounds_from_preprocessor

from .helpers import SEED, dataset, make_actor, skip_unless_active


pytestmark = skip_unless_active("dpart")


@pytest.mark.parametrize(
    ("model_name", "dependency_epsilon", "column_epsilon"),
    [("privbayes", 0.5, 0.25), ("dpsynthpop", 0, 0.5), ("independent", 0, 0.5)],
)
def test_models_use_epsilon_from_model_params(model_name, dependency_epsilon, column_epsilon):
    actor = make_actor("dpart", model_name, {"epsilon": 1.0})

    model = actor.fit_model(dataset("two_continuous"))

    assert model.dep_manager.epsilon == dependency_epsilon
    assert {method.epsilon for method in model.methods.values()} == {column_epsilon}


def test_privbayes_scores_and_sensitivity_use_bits(monkeypatch):
    from dpart.utils.dependencies import selection

    data = pd.DataFrame({"a": [0, 1] * 50, "b": [0, 1] * 50})
    assert selection.score_candidate(data, ["a"], "b") == pytest.approx(1.0)

    deltas = []
    exponential_mechanism = selection.exponential_mechanism

    def record(scores, delta):
        deltas.append(delta)
        return exponential_mechanism(scores, delta=delta)

    monkeypatch.setattr(selection, "exponential_mechanism", record)
    n = len(data)

    make_actor("dpart", "privbayes", {"epsilon": 1.0}).fit_model(data)

    # PrivBayes (Zhang et al. 2017, Lemma 4.1) uses base-2 logarithms.
    sensitivity = (2 / n) * math.log2((n + 1) / 2) + ((n - 1) / n) * math.log2((n + 1) / (n - 1))
    # With two columns, selecting the predictor uses half the privacy budget.
    assert deltas == [pytest.approx(sensitivity / 0.5)]


@pytest.mark.parametrize("model_name", ["independent", "privbayes"])
def test_histograms_generate_public_categories_absent_from_training(model_name):
    rng = np.random.default_rng(4)
    data = pd.DataFrame({"a": rng.integers(0, 2, 60), "b": rng.integers(0, 3, 60)})
    actor = make_actor("dpart", model_name, {"epsilon": 1.0})
    actor.set_bounds({"a": {"categories": list(range(10))}, "b": {"categories": [0, 1, 2]}})

    generated = actor.fit_and_generate(data, count=2000, _random_seed=SEED)

    assert generated["a"].astype(float).isin(range(2, 10)).any()
    assert generated.notna().all().all()


def test_noise_uses_full_public_histogram(mocker) -> None:
    from dpart.methods import probability_tensor

    noise = mocker.patch.object(probability_tensor, "laplace_mechanism", return_value=np.ones((3, 3)))
    X = pd.DataFrame({"parent": [0, 2]})
    y = pd.Series([0, 2], name="child")
    with _public_categories({"parent": 3, "child": 3}):
        model = probability_tensor.ProbabilityTensor(epsilon=0.5)
        model.fit(*model.preprocess(X, y))

    noise.assert_called_once()
    np.testing.assert_array_equal(noise.call_args.args[0], [[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    assert noise.call_args.kwargs == {"sensitivity": 2, "epsilon": 0.5}


def test_dpart_receives_each_columns_actual_bin_bounds():
    data = pd.DataFrame({"varied": [0.0, 1.0, 2.0, 3.0], "binary": [0.0, 1.0, 0.0, 1.0]})
    transformer = KBinsDiscretizer(n_bins=[4, 2], encode="ordinal", strategy="uniform").fit(data)
    columns = np.array(["kbin__varied", "kbin__binary"])
    processor = SimpleNamespace(
        transformers_=[("kbin", transformer, list(data.columns))],
        output_indices_={"kbin": slice(0, 2)},
        get_feature_names_out=lambda: columns,
    )
    encoded = pd.DataFrame(transformer.transform(data), columns=columns)
    bounds = get_bounds_from_preprocessor(encoded, processor)
    actor = make_actor("dpart", "independent", {"epsilon": 1.0})

    actor.set_bounds(bounds)
    model = actor.fit_model(encoded)

    assert model.bounds == {
        "kbin__varied": {"categories": [0, 1, 2, 3]},
        "kbin__binary": {"categories": [0, 1]},
    }


def test_dpart_accepts_text_category_bounds() -> None:
    column = "passthrough__category"
    # DPart's scikit-learn is too old to construct the orchestrator's preprocessor.
    encoded = pd.DataFrame({column: ["1", "2", "10", "1"]})
    actor = make_actor("dpart", "independent", {"epsilon": 1.0}, data=encoded)
    model = actor.fit_model(encoded)

    assert model.bounds == {column: {"categories": ["1", "10", "2"]}}
    sampled = actor.generate(model, 5)
    assert sampled.shape == (5, 1)
    assert sampled[column].isin(["1", "2", "10"]).all()


def test_constant_column_is_one_category_and_still_samples():
    raw = pd.DataFrame({"category": ["only"] * 4})
    transformer = OrdinalEncoder().fit(raw)
    column = "ordinal__category"
    encoded = pd.DataFrame(transformer.transform(raw), columns=[column])
    processor = SimpleNamespace(
        transformers_=[("ordinal", transformer, ["category"])],
        output_indices_={"ordinal": slice(0, 1)},
        get_feature_names_out=lambda: np.array([column]),
    )
    bounds = get_bounds_from_preprocessor(encoded, processor)
    actor = make_actor("dpart", "independent", {"epsilon": 1.0})
    actor.set_bounds(bounds)
    model = actor.fit_model(encoded)
    sampled = actor.generate(model, 5)

    assert model.bounds == {column: {"categories": [0.0]}}
    assert sampled[column].tolist() == [0.0] * 5


@pytest.mark.parametrize("columns", [["a"], ["b"], ["a", "b"]])
def test_dpsynthpop_keeps_constant_columns(columns: list[str]) -> None:
    from dpart.methods import LogisticRegression, ProbabilityTensor

    rng = np.random.default_rng(0)
    varying = rng.integers(0, 4, 120).astype(float)
    data = pd.DataFrame(
        {
            "a": np.zeros(120) if "a" in columns else varying,
            "b": np.zeros(120) if "b" in columns else varying,
        }
    )
    data = data.astype("category")
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0}, data=data)

    model = actor.fit_model(data)
    generated = actor.generate(model, len(data))

    assert generated.shape == data.shape
    for column in data.columns:
        if column in columns:
            assert isinstance(model.methods[column], ProbabilityTensor)
            assert generated[column].eq(0).all()
        else:
            assert isinstance(model.methods[column], LogisticRegression)
    assert {method.epsilon for method in model.methods.values()} == {0.5}


@pytest.mark.parametrize("constant", [0, 2])
def test_dpsynthpop_public_parent(constant) -> None:
    data = pd.DataFrame({"a": [constant] * 64, "b": [0, 1] * 32})
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0, "visit_order": ["a", "b"]})
    actor.set_bounds({"a": {"categories": list(range(4))}, "b": {"categories": [0, 1]}})
    model = actor.fit_model(data)
    # Force a valid parent code absent from training, without relying on random noise.
    model.methods["a"].conditional_dist = np.array([0.0, 0.0, 0.0, 1.0])

    generated = actor.generate(model, 8)

    assert generated.shape == (8, 2)
    assert generated["a"].eq(3).all()
    assert generated["b"].isin([0, 1]).all()
    encoder = model.methods["b"].X_encoder.encoders["a"]
    np.testing.assert_array_equal(encoder.transform(data[["a"]]).ravel(), data["a"])


def test_dpsynthpop_fits_a_categorical_first_column(caplog) -> None:
    # dpart's constant __ROOT__ feature gives the first fitted column an all-zero feature
    # matrix; diffprivlib used to derive data_norm = 0 from it and refuse to clip
    rng = np.random.default_rng(3)
    data = pd.DataFrame({"cat": rng.choice(["a", "b", "c"], 120), "other": rng.choice(["x", "y"], 120)})
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0}, data=data)

    with caplog.at_level(logging.WARNING):
        generated = actor.fit_and_generate(data)

    assert generated.shape == data.shape
    assert "privacy issue" not in caplog.text


def test_dpsynthpop_still_fits_when_every_column_varies() -> None:
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"a": rng.integers(0, 4, 120).astype(float), "b": rng.integers(0, 3, 120).astype(float)})
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0})

    generated = actor.fit_and_generate(data)

    assert generated.shape == data.shape
