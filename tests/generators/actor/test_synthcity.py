from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from privacypark.generators.actors.synthcity import SynthCityActor
from privacypark.utils import random as pp_random

from .helpers import MockModel, model_instance


@pytest.mark.parametrize("model_name", ["aim", "privbayes", "pategan", "great"])
def test_disabled_models_raise(model_name: str) -> None:
    with pytest.raises(ValueError, match=f"synthcity:{model_name} is disabled"):
        SynthCityActor(model_name).build_model(pd.DataFrame())


def test_model_params_reach_the_plugin_with_strict_off(mocker) -> None:
    actor = SynthCityActor("dpgan", model_params={"epsilon": 2.0, "delta": 3e-6}, seed=7)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = model_instance(actor)

    assert model.init_kwargs == {"epsilon": 2.0, "delta": 3e-6, "strict": False, "random_state": 7}
    assert actor.run_metadata["strict"] is False


def test_configured_strict_is_kept_and_recorded(mocker) -> None:
    actor = SynthCityActor("ctgan", model_params={"strict": True})
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    assert model_instance(actor).init_kwargs["strict"] is True
    assert actor.run_metadata["strict"] is True


class _StubData:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def dataframe(self) -> pd.DataFrame:
        return self._df


class _StubPlugin:
    def __init__(self, random_state: int | None = None, strict: bool = True) -> None:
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


def test_generate_preserves_duplicate_rows(mocker) -> None:
    expected = pd.DataFrame({"a": [99, 99, 99]})
    model = _StubPlugin()
    mocker.patch.object(model, "generate", return_value=_StubData(expected))

    generated = SynthCityActor("stub").generate(model, 3)

    pd.testing.assert_frame_equal(generated, expected)


def _fit_and_generate(actor: _StubActor) -> _StubPlugin:
    model = actor.fit_model(pd.DataFrame({"a": [1, 2, 3]}))
    actor.generate_data(model, 5)
    return model


class TestFittingAndSamplingAreSeededSeparately:
    def test_fit_uses_run_seed_and_sampling_uses_derived_seed(self) -> None:
        model = _fit_and_generate(_StubActor("stub", seed=4242))

        assert model.random_state == 4242
        assert model.generate_random_state not in (None, 4242)

    def test_configured_model_seed_overrides_run_seed(self) -> None:
        model = _fit_and_generate(_StubActor("stub", {"random_state": 99}, seed=4242))

        assert model.random_state == 99
        assert model.generate_random_state is None

    def test_configured_sampling_seed_overrides_derived_seed(self) -> None:
        model = _fit_and_generate(_StubActor("stub", gen_params={"random_state": 7}, seed=4242))

        assert model.generate_random_state == 7

    def test_missing_run_seed_uses_global_seed_if_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pp_random, "RANDOM_SEED", None)
        model = _fit_and_generate(_StubActor("stub", seed=None))
        assert model.random_state is None
        assert model.generate_random_state is None

        monkeypatch.setattr(pp_random, "RANDOM_SEED", 777)
        assert _fit_and_generate(_StubActor("stub", seed=None)).random_state == 777
