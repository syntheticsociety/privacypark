from __future__ import annotations

import logging

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.mostlyai import PROGRESS_MESSAGES_PATH, MostlyAIActor


def fitted_model(workspace: Path, progress: pd.DataFrame | None) -> Mock:
    """Return a model whose workspace holds the given progress file."""
    if progress is not None:
        path = workspace / PROGRESS_MESSAGES_PATH
        path.parent.mkdir(parents=True)
        progress.to_csv(path, index=False)
    return Mock(workspace_path_=str(workspace))


def test_fit_records_the_last_epoch_and_epsilon(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actor = MostlyAIActor("argn")
    actor._max_epsilon = 1.0  # noqa: SLF001
    model = fitted_model(tmp_path, pd.DataFrame({"epoch": [1.0, 2.0], "dp_eps": [0.5, 0.9]}))

    actor.fit(model, pd.DataFrame())

    assert actor.run_metadata == {"epoch": 2.0, "dp_eps": 0.9}
    assert "exceeds" not in caplog.text


def test_fit_warns_when_epsilon_exceeds_the_budget(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actor = MostlyAIActor("argn")
    actor._max_epsilon = 1.0  # noqa: SLF001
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
