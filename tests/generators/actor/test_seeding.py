from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from privacypark.generators.actors.synthcity import SynthCityActor
from privacypark.generators.registry import GeneratorRegistry
from privacypark.utils import random as pp_random

from .helpers import MockModel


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


CONSTRUCTOR_SEEDED = [
    ("synthcity", "marginal_distributions", "random_state"),
    ("mostlyai", "argn", "random_state"),
    ("realtabformer", "tabular", "random_state"),
    ("synthyverse", "univariate", "random_state"),
    ("begreat", "great", "seed"),
    ("rappp", "rappp", "seed"),
]


def _model_instance(provider: str, model: str, mocker, model_params=None, *, seed: int | None):
    actor = GeneratorRegistry.provider_config(provider).actor(model, model_params=model_params or {}, seed=seed)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)
    return actor.get_model_instance()


@pytest.mark.parametrize(("provider", "model", "kwarg"), CONSTRUCTOR_SEEDED)
def test_the_run_seed_reaches_the_constructor(provider: str, model: str, kwarg: str, mocker) -> None:
    assert _model_instance(provider, model, mocker, seed=4242).init_kwargs[kwarg] == 4242


@pytest.mark.parametrize(("provider", "model", "kwarg"), CONSTRUCTOR_SEEDED)
def test_a_pinned_seed_wins_over_the_run_seed(provider: str, model: str, kwarg: str, mocker) -> None:
    instance = _model_instance(provider, model, mocker, {kwarg: 99}, seed=4242)

    assert instance.init_kwargs[kwarg] == 99


@pytest.mark.parametrize(("provider", "model", "kwarg"), CONSTRUCTOR_SEEDED)
def test_an_unseeded_run_passes_no_seed(provider: str, model: str, kwarg: str, mocker) -> None:
    assert kwarg not in _model_instance(provider, model, mocker, seed=None).init_kwargs


@pytest.mark.parametrize(("provider", "model", "kwarg"), CONSTRUCTOR_SEEDED)
def test_a_pinned_seed_survives_the_whole_fit(provider: str, model: str, kwarg: str, mocker) -> None:
    actor = GeneratorRegistry.provider_config(provider).actor(model, model_params={kwarg: 99}, seed=4242)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    fitted = actor.fit_model(pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0, 1, 0]}))

    assert fitted.init_kwargs[kwarg] == 99


class _StubPipeline:
    def __init__(self) -> None:
        self.fit_kwargs: dict[str, Any] = {}
        self.generate_kwargs: dict[str, Any] = {}

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> _StubPipeline:
        self.fit_kwargs = kwargs
        return self

    def generate(self, n_records: int, **kwargs: Any) -> pd.DataFrame:
        self.generate_kwargs = kwargs
        return pd.DataFrame({"a": range(n_records)})


def test_dpmm_seeds_both_fit_and_generate() -> None:
    from privacypark.generators.actors.dpmm import DPMMActor

    actor = DPMMActor("mst", seed=4242)
    model = _StubPipeline()

    actor.fit(model, pd.DataFrame({"a": [1.0]}))
    actor.generate(model, 3)

    assert model.fit_kwargs["random_state"] == 4242
    assert model.generate_kwargs["random_state"] == 4242
