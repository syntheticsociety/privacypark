"""Test how a randomness seed reaches a model, in an actor instance."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.actors.synthcity import SynthCityActor
from privacypark.generators.registry import GeneratorRegistry
from privacypark.utils import random as pp_random

from .helpers import MockModel
from tests.generators.actor.helpers import model_instance


DATA = pd.DataFrame({"a": [1, 2, 3]})


@pytest.fixture(autouse=True)
def _no_seed_for_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pp_random, "RANDOM_SEED", None)


class _SeedableActor(AbstractActor[ModelProtocol]):
    """Mock actor that takes a seed using the actor.seed_model method rather than a constructor kwarg.

    Some actors explicitely have a parameter for a seed, but others don't.
    """

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        return MockModel

    def seed_model(self, model: ModelProtocol, seed: int) -> None:
        model.applied_seed = seed  # type: ignore[attr-defined]


def test_the_seed_the_seed_model_hook_receives(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _SeedableActor("mock_model", seed=42).fit_model(DATA).applied_seed == 42

    monkeypatch.setattr(pp_random, "RANDOM_SEED", 7)
    assert _SeedableActor("mock_model").fit_model(DATA).applied_seed == 7

    monkeypatch.setattr(pp_random, "RANDOM_SEED", None)
    assert not hasattr(_SeedableActor("mock_model").fit_model(DATA), "applied_seed")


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


def _fit_and_generate(actor: _StubActor) -> _StubPlugin:
    model = actor.fit_model(DATA)
    actor.generate_data(model, 5)
    return model


class TestFittingAndSamplingAreSeededSeparately:
    def test_the_seed_of_the_run_reaches_the_fit_and_a_derived_one_reaches_sampling(self) -> None:
        model = _fit_and_generate(_StubActor("stub", seed=4242))

        assert model.random_state == 4242
        assert model.generate_random_state not in (None, 4242)

    def test_a_pinned_random_state_keeps_the_seed_of_the_run_out_of_both(self) -> None:
        model = _fit_and_generate(_StubActor("stub", {"random_state": 99}, seed=4242))

        assert model.random_state == 99
        assert model.generate_random_state is None

    def test_a_pinned_gen_param_wins_over_the_derived_sampling_seed(self) -> None:
        model = _fit_and_generate(_StubActor("stub", gen_params={"random_state": 7}, seed=4242))

        assert model.generate_random_state == 7

    def test_an_unseeded_run_passes_nothing_but_a_seeded_one_fills_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model = _fit_and_generate(_StubActor("stub", seed=None))
        assert model.random_state is None
        assert model.generate_random_state is None

        monkeypatch.setattr(pp_random, "RANDOM_SEED", 777)
        assert _fit_and_generate(_StubActor("stub", seed=None)).random_state == 777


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
    return model_instance(actor)


@pytest.mark.parametrize(("provider", "model", "kwarg"), CONSTRUCTOR_SEEDED)
def test_the_seed_a_constructor_seeded_provider_receives(provider: str, model: str, kwarg: str, mocker) -> None:
    assert _model_instance(provider, model, mocker, seed=4242).init_kwargs[kwarg] == 4242
    assert _model_instance(provider, model, mocker, {kwarg: 99}, seed=4242).init_kwargs[kwarg] == 99
    assert kwarg not in _model_instance(provider, model, mocker, seed=None).init_kwargs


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
