from __future__ import annotations

import pandas as pd
import pytest

from .helpers import make_actor, skip_unless_active


pytestmark = skip_unless_active("synthyverse")

TABDDPM_PARAMS = {
    "epochs": 1,
    "batch_size": 16,
    "num_timesteps": 10,
    "model_params": {"n_layers_hidden": 1, "n_units_hidden": 16, "dropout": 0},
}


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

    with pytest.raises(ValueError, match="tabsyn requires at least one varying continuous column"):
        actor.fit_model(data)


def test_tabsyn_rejects_empty_validation_split() -> None:
    # Every validation row holds an identifier that no training row has
    data = pd.DataFrame({"value": [index / 31 for index in range(32)], "id": [f"row {index}" for index in range(32)]})
    actor = make_actor("synthyverse", "tabsyn", TABSYN_PARAMS)

    with pytest.raises(ValueError, match="tabsyn cannot validate its VAE"):
        actor.fit_model(data)
