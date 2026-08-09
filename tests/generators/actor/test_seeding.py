from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from privacypark.generators.actors.synthcity import SynthCityActor
from privacypark.utils import random as pp_random


class _StubData:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def dataframe(self) -> pd.DataFrame:
        return self._df


class _StubPlugin:
    def __init__(self, random_state: int | None = None) -> None:
        self.random_state = random_state
        self.generate_random_state: int | None = None

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> _StubPlugin:
        return self

    def generate(self, count: int, random_state: int | None = None, **kwargs: Any) -> _StubData:
        self.generate_random_state = random_state
        return _StubData(pd.DataFrame({"a": range(count)}))


class _StubActor(SynthCityActor):
    def _get_model_cls(self, model_name: str) -> type[_StubPlugin]:
        return _StubPlugin


DATA = pd.DataFrame({"a": [1, 2, 3]})


@pytest.fixture(autouse=True)
def _no_process_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pp_random, "RANDOM_SEED", None)


def _run(actor: _StubActor) -> _StubPlugin:
    model = actor.fit_model(DATA)
    actor.generate_data(model, 5)
    return model


def test_run_seed_reaches_the_plugin() -> None:
    model = _run(_StubActor("stub", seed=4242))
    assert model.random_state == 4242
    # Sampling re-seeds with a seed derived from (not equal to) the run seed
    assert model.generate_random_state not in (None, 4242)


def test_pinned_random_state_wins() -> None:
    model = _run(_StubActor("stub", {"random_state": 99}, seed=4242))
    assert model.random_state == 99
    assert model.generate_random_state is None  # the run seed stays out of sampling too


def test_pinned_gen_params_random_state_wins() -> None:
    model = _run(_StubActor("stub", gen_params={"random_state": 7}, seed=4242))
    assert model.generate_random_state == 7


def test_unseeded_run_passes_no_random_state() -> None:
    model = _run(_StubActor("stub", seed=None))
    assert model.random_state is None
    assert model.generate_random_state is None


def test_falls_back_to_the_process_global_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pp_random, "RANDOM_SEED", 777)
    model = _run(_StubActor("stub", seed=None))
    assert model.random_state == 777
