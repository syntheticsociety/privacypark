from __future__ import annotations

import logging

from pathlib import Path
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
    """Return a model whose workspace holds the given progress file."""
    if progress is not None:
        path = workspace / PROGRESS_MESSAGES_PATH
        path.parent.mkdir(parents=True)
        progress.to_csv(path, index=False)
    return Mock(workspace_path_=str(workspace))


def test_fit_records_the_last_epoch_and_epsilon(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actor = MostlyAIActor("argn")
    actor._max_epsilon = 1.0
    model = fitted_model(tmp_path, pd.DataFrame({"epoch": [1.0, 2.0], "dp_eps": [0.5, 0.9]}))

    actor.fit(model, pd.DataFrame())

    assert actor.run_metadata == {"epoch": 2.0, "dp_eps": 0.9}
    assert "exceeds" not in caplog.text


def test_fit_warns_when_epsilon_exceeds_the_budget(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actor = MostlyAIActor("argn")
    actor._max_epsilon = 1.0
    model = fitted_model(tmp_path, pd.DataFrame({"epoch": [1.0], "dp_eps": [1.2]}))

    with caplog.at_level(logging.WARNING):
        actor.fit(model, pd.DataFrame())

    assert actor.run_metadata == {"epoch": 1.0, "dp_eps": 1.2}
    assert "exceeds max_epsilon" in caplog.text


def test_fit_without_differential_privacy_records_no_epsilon(tmp_path: Path) -> None:
    actor = MostlyAIActor("argn")
    model = fitted_model(tmp_path, pd.DataFrame({"epoch": [3.0], "dp_eps": [None]}))

    actor.fit(model, pd.DataFrame())

    assert actor.run_metadata == {"epoch": 3.0, "dp_eps": None}


def test_fit_warns_when_progress_messages_are_missing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actor = MostlyAIActor("argn")

    with caplog.at_level(logging.WARNING):
        actor.fit(fitted_model(tmp_path, None), pd.DataFrame())

    assert actor.run_metadata == {}
    assert "No progress file" in caplog.text
