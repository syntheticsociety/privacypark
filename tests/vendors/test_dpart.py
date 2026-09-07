import pytest


pytest.importorskip("sklearn", reason="dpart's tests need scikit-learn; run `pixi run -e env-tests-dpart pytest`")

import logging

from types import SimpleNamespace

import numpy as np
import pandas as pd

from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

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


def test_numeric_passthrough_categories_are_sorted_for_dpart():
    column = "passthrough__category"
    encoded = pd.DataFrame({column: pd.Series([1, 10, 2, 1], dtype="category")})
    processor = SimpleNamespace(
        transformers_=[("passthrough", "passthrough", ["category"])],
        output_indices_={"passthrough": slice(0, 1)},
        get_feature_names_out=lambda: np.array([column]),
    )
    bounds = get_bounds_from_preprocessor(encoded, processor)
    actor = make_actor("dpart", "independent", {"epsilon": 1.0})
    actor.set_bounds(bounds)
    model = actor.fit_model(encoded)

    assert model.bounds == {column: {"categories": [1, 2, 10]}}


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
def test_dpsynthpop_rejects_constant_columns_it_cannot_fit(columns: list[str]) -> None:
    rng = np.random.default_rng(0)
    varying = rng.integers(0, 4, 120).astype(float)
    data = pd.DataFrame(
        {
            "a": np.zeros(120) if "a" in columns else varying,
            "b": np.zeros(120) if "b" in columns else varying,
        }
    )
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0})

    with pytest.raises(ValueError, match="DPsynthpop fits a classifier per column"):
        actor.fit_and_generate(data, _random_seed=SEED)


def test_dpsynthpop_fits_a_categorical_first_column(caplog) -> None:
    # dpart's constant __ROOT__ feature gives the first fitted column an all-zero feature
    # matrix; diffprivlib used to derive data_norm = 0 from it and refuse to clip
    rng = np.random.default_rng(3)
    data = pd.DataFrame({"cat": rng.choice(["a", "b", "c"], 120), "other": rng.choice(["x", "y"], 120)})
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0}, data=data)

    with caplog.at_level(logging.WARNING):
        generated = actor.fit_and_generate(data, _random_seed=SEED)

    assert generated.shape == data.shape
    assert "privacy issue" not in caplog.text


def test_dpsynthpop_still_fits_when_every_column_varies() -> None:
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"a": rng.integers(0, 4, 120).astype(float), "b": rng.integers(0, 3, 120).astype(float)})
    actor = make_actor("dpart", "dpsynthpop", {"epsilon": 1.0})

    generated = actor.fit_and_generate(data, _random_seed=SEED)

    assert generated.shape == data.shape
