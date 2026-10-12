from __future__ import annotations

import logging
import sys

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.mostlyai import PROGRESS_MESSAGES_PATH, MostlyAIActor

from .helpers import MockModel


@pytest.mark.parametrize("values", [[1.0 + 1e-12, 1.0 + 2e-12], [1e-10, 2e-10], [-1e-10, 0.0], [None, 1e-10]])
def test_lm_rejects_fractions_rounded_to_whole_numbers(values, mocker: Mock) -> None:
    actor = MostlyAIActor("lm")
    get_model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    with pytest.raises(ValueError, match=r"mostlyai:lm cannot use column 'x'.*whole numbers.*mostlyai:argn"):
        actor.build_model(pd.DataFrame({"x": values}))

    get_model_cls.assert_not_called()


@pytest.mark.parametrize("values", [[1.0, 2.0], [1.000001, 2.000002], [None, None], [0.0, -0.0]])
def test_lm_accepts_supported_numbers(values, mocker: Mock) -> None:
    actor = MostlyAIActor("lm")
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    assert isinstance(actor.build_model(pd.DataFrame({"x": values})), MockModel)


@pytest.mark.parametrize(("model", "params"), [("argn", {}), ("lm", {"tgt_encoding_types": {"x": "LANGUAGE_TEXT"}})])
def test_other_column_types_skip_decimal_check(model, params, mocker: Mock) -> None:
    actor = MostlyAIActor(model)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    assert isinstance(actor.build_model(pd.DataFrame({"x": [1e-10, 2e-10]}), **params), MockModel)


def fitted_model(workspace: Path, progress: pd.DataFrame | None) -> Mock:
    if progress is not None:
        path = workspace / PROGRESS_MESSAGES_PATH
        path.parent.mkdir(parents=True)
        progress.to_csv(path, index=False)
    return Mock(workspace_path_=str(workspace))


@pytest.mark.parametrize(
    ("rows", "cap", "error"),
    [([(1, 1, 0.5), (2, 1, 1.0), (3, 0, 1.1)], cap, None) for cap in [1.0, None]]
    + [
        ([(1, 1, 1.2)], 1.0, "exceeds max_epsilon"),
        (None, None, "cannot verify"),
        ([], None, "cannot verify"),
        ([(1, 0, 0.5)], None, "cannot verify"),
        ([(1, 1, None)], None, "cannot verify"),
        ({"epoch": [1], "is_checkpoint": [1]}, None, "cannot verify"),
        *[([(1, 1, epsilon)], None, "cannot verify") for epsilon in [float("nan"), float("inf"), -0.5]],
    ],
)
def test_checkpoint_budget(rows, cap, error, private_actor, tmp_path) -> None:
    private_actor.build_model(
        pd.DataFrame(), differential_privacy={"max_epsilon": cap, "value_protection_epsilon": 0.05}
    )
    private_actor.run_metadata["dp_eps"] = 0.5  # Missing progress must not reuse the previous fit's epsilon.
    columns = None if isinstance(rows, dict) else ["epoch", "is_checkpoint", "dp_eps"]
    progress = None if rows is None else pd.DataFrame(rows, columns=columns)

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        private_actor.fit(fitted_model(tmp_path, progress), pd.DataFrame())

    if error is None:
        expected = {"kept_epoch": 2.0, "trained_epochs": 3.0, "dp_eps": 1.0, "dp_eps_trained": 1.1}
        assert private_actor.run_metadata.items() >= expected.items()


def test_fit_without_differential_privacy_records_no_epsilon(tmp_path: Path) -> None:
    actor = MostlyAIActor("argn")
    progress = pd.DataFrame({"epoch": [3.0, 4.0], "is_checkpoint": [1, 0]})

    actor.fit(fitted_model(tmp_path, progress), pd.DataFrame())

    expected = {"kept_epoch": 3.0, "trained_epochs": 4.0, "dp_eps": None, "dp_eps_trained": None}
    assert actor.run_metadata.items() >= expected.items()


@pytest.mark.parametrize("epochs", [[], [1.0, 2.0]])
def test_epsilon_unknown_without_checkpoint(
    epochs: list[float], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    actor = MostlyAIActor("argn")
    progress = pd.DataFrame({"epoch": epochs, "is_checkpoint": [0] * len(epochs), "dp_eps": epochs})

    actor.fit(fitted_model(tmp_path, progress), pd.DataFrame())

    assert actor.run_metadata.get("kept_epoch") is None
    assert actor.run_metadata.get("dp_eps") is None
    assert "unknown" in caplog.text
    if epochs:
        assert actor.run_metadata["dp_eps_trained"] == 2.0


def test_fit_warns_when_progress_messages_are_missing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actor = MostlyAIActor("argn")

    with caplog.at_level(logging.WARNING):
        actor.fit(fitted_model(tmp_path, None), pd.DataFrame())

    assert "dp_eps" not in actor.run_metadata
    assert "No progress file" in caplog.text


def test_rejects_differential_privacy_without_value_protection() -> None:
    actor = MostlyAIActor("argn")

    with pytest.raises(ValueError, match=r"value_protection=False.*not differentially private"):
        actor.build_model(pd.DataFrame(), differential_privacy={"max_epsilon": 3.0}, value_protection=False)


def test_rejects_differential_privacy_without_a_value_protection_epsilon() -> None:
    actor = MostlyAIActor("argn")

    with pytest.raises(ValueError, match=r"value_protection_epsilon=None.*not differentially private"):
        actor.build_model(pd.DataFrame(), differential_privacy={"max_epsilon": 3.0, "value_protection_epsilon": None})


@pytest.fixture
def private_actor(monkeypatch, mocker: Mock) -> MostlyAIActor:
    def config(**params):
        return SimpleNamespace(**{"max_epsilon": 10.0, "value_protection_epsilon": 1.0, "delta": 1e-5, **params})

    monkeypatch.setitem(sys.modules, "mostlyai.engine.domain", SimpleNamespace(DifferentialPrivacyConfig=config))
    actor = MostlyAIActor("argn")
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)
    return actor


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [("max_epsilon", cap, "value_protection_epsilon < max_epsilon") for cap in [0.1, 1.0]]
    + [
        (name, value, name)
        for name in ["max_epsilon", "value_protection_epsilon"]
        for value in [0.0, -1.0, float("nan"), float("inf")]
    ],
)
def test_invalid_budget(private_actor, name, value, error) -> None:
    with pytest.raises(ValueError, match=error):
        private_actor.build_model(pd.DataFrame(), differential_privacy={name: value})


@pytest.mark.parametrize(("private", "cap"), [(True, 1.0), (True, None), (False, None)])
def test_privacy_settings(private_actor, private, cap, caplog) -> None:
    params = {"max_epsilon": cap, "value_protection_epsilon": 0.05, "delta": 2e-6} if private else None
    model = private_actor.build_model(pd.DataFrame(), differential_privacy=params)

    assert private_actor.run_metadata.get("dp_accounting") == ("incomplete" if private else None)
    if private:
        assert vars(model.init_kwargs["differential_privacy"]).items() >= params.items()
        assert private_actor.run_metadata["dp_eps_limit"] == cap
        assert private_actor.run_metadata["value_protection_epsilon"] == 0.05
        assert "does not account for observed category support, raw metadata, or private validation" in caplog.text


@pytest.mark.parametrize(("params", "minutes"), [({}, 360.0), ({"max_training_time": 5.0}, 5.0)])
def test_training_time_uses_the_default_or_explicit_minutes(
    params: dict[str, float], minutes: float, mocker: Mock
) -> None:
    actor = MostlyAIActor("argn")
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = actor.build_model(pd.DataFrame({"x": [1.0, 2.0]}), **params)

    assert model.init_kwargs["max_training_time"] == minutes
