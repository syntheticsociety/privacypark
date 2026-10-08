from __future__ import annotations

import logging

from pathlib import Path

import pytest

from .helpers import dataset, make_actor, skip_unless_active
from tests.generators.actor.helpers import model_instance


pytestmark = skip_unless_active("synthcity")


@pytest.mark.parametrize(
    ("model_name", "model_params", "target", "expected"),
    [
        ("aim", {"epsilon": 2.0, "delta": 3e-6}, None, {"epsilon": 2.0, "delta": 3e-6}),
        ("dpgan", {"epsilon": 2.0, "delta": 3e-6, "n_iter": 1}, None, {"dp_epsilon": 2.0, "dp_delta": 3e-6}),
        ("pategan", {"epsilon": 2.0, "delta": 3e-6, "n_iter": 1}, "model", {"epsilon": 2.0}),
        ("privbayes", {"epsilon": 2.0}, None, {"epsilon": 2.0}),
    ],
)
def test_models_store_privacy_parameters(model_name, model_params, target, expected, caplog):
    actor = make_actor("synthcity", model_name, model_params)

    with caplog.at_level(logging.WARNING):
        model = model_instance(actor)
    model = getattr(model, target) if target else model

    assert {name: getattr(model, name) for name in expected} == expected
    if model_name == "pategan":
        assert model.delta is None
        assert "PATEGAN ignores delta=3e-06" in caplog.text


class TestUnconfiguredPrivacyBudget:
    def test_a_private_plugin_without_a_budget_says_which_default_it_will_use(self, caplog) -> None:
        actor = make_actor("synthcity", "privbayes")

        with caplog.at_level(logging.WARNING):
            model_instance(actor)

        assert "takes a privacy budget and none is configured" in caplog.text
        assert "epsilon=1.0" in caplog.text

    def test_a_configured_budget_says_nothing(self, caplog) -> None:
        actor = make_actor("synthcity", "privbayes", {"epsilon": 0.5})

        with caplog.at_level(logging.WARNING):
            model_instance(actor)

        assert "takes a privacy budget" not in caplog.text

    def test_a_plugin_with_no_budget_to_configure_says_nothing(self, caplog) -> None:
        actor = make_actor("synthcity", "marginal_distributions")

        with caplog.at_level(logging.WARNING):
            model_instance(actor)

        assert "takes a privacy budget" not in caplog.text


def test_pategan_records_delta_actually_used():
    import numpy as np
    import pandas as pd

    data = pd.DataFrame({"x": np.arange(100.0)})
    actor = make_actor("synthcity", "pategan", {"epsilon": 1.0, "delta": 1e-5, "n_iter": 1})

    actor.build_model(data, **actor._model_params)

    assert actor.run_metadata["effective_delta"] == pytest.approx(1 / (100 * np.sqrt(100)))


def test_great_trainer_accepts_processing_class(tmp_path: Path) -> None:
    import torch

    from be_great.great_trainer import GReaTTrainer
    from transformers import TrainingArguments

    processing_class = object()
    trainer = GReaTTrainer(
        torch.nn.Linear(1, 1),
        TrainingArguments(str(tmp_path), report_to=[]),
        processing_class=processing_class,
        data_collator=list,
    )

    assert trainer.processing_class is processing_class


def test_great_generates_rows(tmp_path: Path) -> None:
    data = dataset("two_categorical").iloc[:32]
    actor = make_actor("synthcity", "great", {"n_iter": 1, "workspace": tmp_path})

    model = actor.fit_model(data)
    generated = actor.generate_data(model, 8)

    assert generated.shape == (8, len(data.columns))
    assert list(generated.columns) == list(data.columns)
    assert isinstance(model.model.device, str)
