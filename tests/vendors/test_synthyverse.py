from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .helpers import SEED, dataset, make_actor, skip_unless_active


pytestmark = skip_unless_active("synthyverse")

TABDDPM_PARAMS = {
    "epochs": 1,
    "batch_size": 16,
    "num_timesteps": 10,
    "model_params": {"n_layers_hidden": 1, "n_units_hidden": 16, "dropout": 0},
}


@pytest.mark.parametrize("kind", ["numeric", "mixed", "categorical"])
@pytest.mark.parametrize("smallest_class", [1, 2, 3])
def test_smote_small_classes(kind, smallest_class) -> None:
    data = pd.DataFrame({"target": ["a"] * 3 + ["b"] * 3, "category": ["x", "y"] * 3})
    if kind != "categorical":
        data["value"] = [0.1, 0.2, 0.3, 1.0, 1.2, 1.4]
    if kind == "numeric":
        data = data.drop(columns="category")
    data = data.iloc[3 - smallest_class :]
    actor = make_actor("synthyverse", "smote", {"target_column": "target"})
    if smallest_class == 1:
        with pytest.raises(ValueError, match=r"smallest class has 1 sample.*Need at least 2"):
            actor.fit_and_generate(data, 8)
        return

    if smallest_class == 2 and kind != "categorical":
        with pytest.raises(ValueError, match="high <= 0"):
            actor.fit_and_generate(data, 8)
        return

    model = actor.fit_model(data)
    generated = actor.generate_data(model, 8)

    assert generated.shape == (8, len(data.columns))
    assert not generated.isna().any().any()
    assert set(generated["target"]) <= {"a", "b"}
    pd.testing.assert_frame_equal(generated, actor.generate_data(model, 8))


@pytest.mark.parametrize("neighbors", [1, 2])
def test_smote_numerical_target_uses_median_classes(neighbors) -> None:
    data = pd.DataFrame({"target": np.linspace(0.1, 1.0, 10), "value": np.linspace(1.0, 2.0, 10)})
    actor = make_actor("synthyverse", "smote", {"target_column": "target", "k_neighbors": neighbors})

    if neighbors == 1:
        with pytest.raises(ValueError, match="high <= 0"):
            actor.fit_and_generate(data, 8)
    else:
        generated = actor.fit_and_generate(data, 8)
        assert generated.shape == (8, 2)
        assert np.isfinite(generated.to_numpy()).all()


TABDIFF_PARAMS = {
    "epochs": 1,
    "batch_size": 8,
    "num_timesteps": 2,
    "d_token": 2,
    "num_layers": 1,
    "mlp_factor": 2,
    "embedding_dim": 16,
    "mlp_dim": 16,
    "mlp_layers": 1,
}


@pytest.mark.parametrize("kind", ["numeric", "mixed", "categorical", "constant-category"])
def test_tabdiff_fits_and_samples(kind) -> None:
    data = pd.DataFrame({"value": np.linspace(0.1, 1.0, 16)})
    if kind != "numeric":
        data["category"] = ["a", "b"] * 8 if kind != "constant-category" else "a"
    if kind == "categorical":
        data = data.drop(columns="value")
    actor = make_actor("synthyverse", "tabdiff", TABDIFF_PARAMS)

    model = actor.fit_model(data)
    generated = actor.generate_data(model, 8)

    assert generated.shape == (8, len(data.columns))
    assert not generated.isna().any().any()
    if "category" in data:
        assert set(generated["category"]) <= set(data["category"])


@pytest.mark.parametrize(
    "data",
    [
        pd.DataFrame({"a": [0, 1] * 16, "b": [0, 1, 2, 3] * 8}),
        pd.DataFrame({"value": [float(index) / 31 for index in range(32)], "category": [0, 1, 2, 3] * 8}),
    ],
    ids=["categorical-only", "mixed"],
)
def test_tabddpm_fits_and_samples_without_target(data: pd.DataFrame) -> None:
    actor = make_actor("synthyverse", "tabddpm", TABDDPM_PARAMS)

    model = actor.fit_model(data)
    generated = actor.generate_data(model, 8)

    assert model.generator.target_column is None
    assert generated.shape == (8, 2)
    assert generated.columns.tolist() == data.columns.tolist()


TABSYN_PARAMS = {
    "vae_num_epochs": 1,
    "epochs": 1,
    "batch_size": 16,
    "vae_d_token": 2,
    "vae_factor": 2,
    "vae_num_layers": 1,
    "embedding_dim": 16,
    "mlp_dim": 16,
    "mlp_layers": 1,
    "num_timesteps": 2,
}


def test_tabsyn_fits_and_samples_without_target() -> None:
    data = pd.DataFrame({"value": [float(index) / 31 for index in range(32)], "category": ["a", "b", "c", "d"] * 8})
    actor = make_actor("synthyverse", "tabsyn", TABSYN_PARAMS)

    model = actor.fit_model(data)
    generated = actor.generate_data(model, 8)

    assert model.generator.target_column is None
    assert generated.shape == (8, 2)
    assert generated.columns.tolist() == data.columns.tolist()
    assert not generated.isna().any().any()
    assert set(generated["category"]) <= set(data["category"])


@pytest.mark.parametrize(
    "data",
    [
        pd.DataFrame({"a": [0, 1] * 16, "category": ["a", "b", "c", "d"] * 8}),
        pd.DataFrame({"constant": [0.5] * 32, "category": ["a", "b", "c", "d"] * 8}),
    ],
    ids=["categorical-only", "constant-numerical"],
)
def test_tabsyn_requires_varying_continuous_column(data: pd.DataFrame) -> None:
    actor = make_actor("synthyverse", "tabsyn", TABSYN_PARAMS)

    with pytest.raises(ValueError, match="TabSynGenerator requires at least one numerical feature"):
        actor.fit_model(data)


def test_tabsyn_accepts_categories_found_only_in_validation() -> None:
    # Every validation row has a category absent from the training split.
    data = pd.DataFrame({"value": [index / 31 for index in range(32)], "id": [f"row {index}" for index in range(32)]})
    actor = make_actor("synthyverse", "tabsyn", TABSYN_PARAMS)

    generated = actor.fit_and_generate(data, 8)

    assert generated.shape == (8, 2)
    assert set(generated["id"]) <= set(data["id"])


def test_xgbddpm_is_reproducible() -> None:
    data = dataset("many_categories").assign(C=lambda frame: (frame["A"] + frame["B"]) % 7)
    params = {"num_timesteps": 3, "xgboost_params": {"n_estimators": 3, "max_depth": 2}}

    first, second = (make_actor("synthyverse", "xgbddpm", params).fit_and_generate(data, 50) for _ in range(2))

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("model_seed", [None, 0, 23])
def test_sampling_uses_the_configured_model_seed(model_seed) -> None:
    params = {} if model_seed is None else {"random_state": model_seed}
    actor = make_actor("synthyverse", "univariate", params, seed=7)
    model = actor.fit_model(dataset("mixed_types"))
    seed = 7 if model_seed is None else model_seed

    generated = actor.generate_data(model, 100)

    pd.testing.assert_frame_equal(generated, model.sample(100, random_state=seed))
    assert not generated.equals(model.sample(100, random_state=seed + 1))


def test_tabddpm_rounds_generated_values_for_integer_columns() -> None:
    data = pd.DataFrame({"passthrough_extra__age": range(18, 82, 2), "category": [0, 1] * 16})
    actor = make_actor("synthyverse", "tabddpm", TABDDPM_PARAMS)

    model = actor.fit_model(data)
    generated = actor.generate_data(model, 8)

    # Keep the training column as float64 so Synthyverse rounds generated ages to integers.
    assert model.generator.column_dtypes["passthrough_extra__age"] == "float64"
    assert (generated["passthrough_extra__age"] % 1 == 0).all()


def data_with_missing_labels(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "passthrough_extra__x": rng.normal(size=rows),
            "passthrough__c": rng.choice(["a", "b", None], rows, p=[0.5, 0.3, 0.2]),
        }
    )


@pytest.mark.parametrize(
    ("name", "model_params"),
    [
        ("xgbdiffusion", {"num_timesteps": 3, "xgboost_params": {"n_estimators": 3, "max_depth": 2}}),
        ("synthpop", {"K": 5}),
        ("tabddpm", TABDDPM_PARAMS),
    ],
)
def test_generated_data_keeps_missing_labels(name, model_params) -> None:
    actor = make_actor("synthyverse", name, model_params)

    generated = actor.fit_and_generate(data_with_missing_labels(), 200, _random_seed=SEED)

    assert generated["passthrough__c"].isna().any()
    assert set(generated["passthrough__c"].dropna()) <= {"a", "b"}


def test_missing_values_remain_distinct_from_literal_labels() -> None:
    data = pd.DataFrame({"passthrough__c": ["a", None, "<missing>"] * 20})
    actor = make_actor("synthyverse", "univariate")

    generated = actor.fit_and_generate(data, 200)

    assert generated["passthrough__c"].isna().any()
    assert set(generated["passthrough__c"].dropna()) == {"a", "<missing>"}


@pytest.mark.parametrize("params", [{}, {"missing_imputation_method": "median"}])
def test_missing_numbers_require_preprocessing(params) -> None:
    data = pd.DataFrame({"passthrough_extra__x": [1.0, np.nan, 3.0], "passthrough__c": ["a", "b", "c"]})
    actor = make_actor("synthyverse", "univariate", params)

    with pytest.raises(ValueError, match=r"synthyverse cannot fit data with missing values.*passthrough_extra__x"):
        actor.fit_and_generate(data, 8)
