from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest
import torch

from privacypark.core.exceptions import PrivacyParkError
from privacypark.generators.actors.tabpfn import TabPFNActor


if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class FakeModel:
    def __init__(self, draws: list[list[float]]) -> None:
        self.draws = draws
        self.categorical_features: list[int] = []

    def set_categorical_features(self, indices: list[int]) -> None:
        self.categorical_features = indices

    def fit(self, X: torch.Tensor) -> None:
        self.X = X
        # Like tabpfn-extensions, also flag a column with few distinct values
        self.categorical_features = sorted({*self.categorical_features, 0})

    def generate_synthetic_data(self, **kwargs: Any) -> torch.Tensor:
        self.kwargs = kwargs
        return torch.tensor(self.draws, dtype=torch.float32)


DATA = pd.DataFrame({"minmax__x": [0.0, 0.5, 1.0, 0.5], "nominal_as_ordinal_auto__race": [-1, 0, 3, 3]})


def fitted(draws: list[list[float]]) -> tuple[TabPFNActor, FakeModel]:
    actor = TabPFNActor("tabpfn_unsupervised")
    actor._columns = list(DATA.columns)
    model = FakeModel(draws)
    actor.fit(model, DATA)
    return actor, model


def test_encodes_categories() -> None:
    _, model = fitted([])

    assert model.X[:, 1].tolist() == [0, 1, 2, 2]
    assert DATA["nominal_as_ordinal_auto__race"].tolist() == [-1, 0, 3, 3]


def test_decodes_categories() -> None:
    draws = [[-0.5, 0], [0.5, 1], [1.5, 2]]
    actor, model = fitted(draws)

    synthetic = actor.generate(model, len(draws))

    assert synthetic.to_numpy().tolist() == [[-0.5, -1], [0.5, 0], [1.5, 3]]


def test_restores_declared_feature_types_after_fit() -> None:
    _, model = fitted([])

    assert model.categorical_features == [1]


@pytest.mark.parametrize("draw", [[float("nan"), 0], [0.5, float("nan")], [0.5, float("inf")], [0.5, -float("inf")]])
def test_rejects_invalid_draws(draw: list[float]) -> None:
    actor, model = fitted([draw])

    with pytest.raises(PrivacyParkError, match="non-finite values or invalid category codes"):
        actor.generate(model, 1)


def limited_actor(mocker: MockerFixture, max_rows: int) -> TabPFNActor:
    actor = TabPFNActor("tabpfn_unsupervised")
    mocker.patch.object(actor, "limits", return_value=(max_rows, 10))
    return actor


def test_records_rows_trained_on(mocker: MockerFixture, caplog: pytest.LogCaptureFixture) -> None:
    actor = limited_actor(mocker, max_rows=50)

    prepared = actor.prepare_data(pd.DataFrame({"a": range(200), "b": range(200)}))

    assert actor.run_metadata == {"training_rows": sorted(prepared["a"]), "row_limit": 50}
    assert len(prepared) == 50
    assert "trains on 50 of the 200 sample rows" in caplog.text


def test_follows_limits(mocker: MockerFixture, caplog: pytest.LogCaptureFixture) -> None:
    actor = limited_actor(mocker, max_rows=50)

    prepared = actor.prepare_data(pd.DataFrame({"a": range(20), "b": range(20)}))

    assert actor.run_metadata == {"training_rows": list(range(20)), "row_limit": 50}
    assert len(prepared) == 20
    assert "sample rows" not in caplog.text


@pytest.mark.parametrize("options", [{}, {"t": 0.5, "n_permutations": 1}])
def test_generation_options(options: dict[str, Any]) -> None:
    actor, model = fitted([[0.5, 0]])

    actor.generate(model, 1, **options)

    assert model.kwargs == {"n_samples": 1, "t": 1.0, "n_permutations": 3, **options}
