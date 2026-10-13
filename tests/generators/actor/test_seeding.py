"""Test how a randomness seed reaches a model, in an actor instance."""

from __future__ import annotations

import pandas as pd
import pytest

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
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
