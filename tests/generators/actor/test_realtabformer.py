from __future__ import annotations

from unittest.mock import Mock, patch

import pandas as pd
import pytest

from hypothesis import given
from hypothesis import strategies as st

from privacypark.generators.actors.realtabformer import N_CRITIC, REaLTabFormerActor
from privacypark.generators.columns import ensure_numpy_dtypes

from .helpers import MockModel, model_instance


@given(
    whole=st.none() | st.integers(-(10**12), 10**12),
    places=st.integers(0, 6),
    user_length=st.none() | st.integers(1, 30),
)
def test_number_length_follows_data_or_user_setting(whole, places, user_length) -> None:
    # These fractions can be stored exactly as floats.
    value = None if whole is None else whole + (2**-places if places else 0)
    expected = max(10, len(f"{value:.{places}f}")) if value is not None else 10
    params = {"numeric_precision": places}
    if user_length is not None:
        params["numeric_max_len"] = expected = user_length
    actor = REaLTabFormerActor("tabular")
    with patch.object(actor, "_get_model_cls", return_value=MockModel):
        model = actor.build_model(pd.DataFrame({"x": [value, None]}), **params)

    assert model.init_kwargs["numeric_max_len"] == expected


def fitted_model(trained_epoch: float, kept_epoch: float | None) -> Mock:
    """Return a mock with the given training and kept epochs."""
    trainer_state = None if kept_epoch is None else {"epoch": kept_epoch}
    model = Mock(trainer_state=trainer_state)
    model.fit.return_value = Mock(state=Mock(epoch=trained_epoch))
    return model


@pytest.mark.parametrize("labels", [["01", "+1", "-01"], ["01", None, "-01"], ["a", "b", "c"], [None] * 3])
def test_training_keeps_labels_and_numbers(labels: list[str | None]) -> None:
    data = ensure_numpy_dtypes(
        pd.DataFrame(
            {
                "passthrough__label": pd.Series(labels, dtype="string"),
                "ordinal__level": [0, 1, 2],
                "passthrough__integer": [1, 2, 3],
                "passthrough__mixed": ["a", 1, None],
                "passthrough_extra__value": [0.125, 1.5, 2.75],
            }
        )
    )
    actor = REaLTabFormerActor("tabular", fit_params={"n_critic": 0, "device": "cpu"})
    model = fitted_model(trained_epoch=1, kept_epoch=None)
    with patch.object(actor, "build_model", return_value=model):
        actor.fit_model(data)

    trained = model.fit.call_args.args[0]
    expected = data.astype({"passthrough__label": "string"})
    pd.testing.assert_frame_equal(trained, expected)
    assert data["passthrough__label"].dtype == object


@pytest.mark.parametrize(("rows", "batch"), [(1, 128), (3, 2), (5, 0)])
def test_output_keeps_available_rows(rows: int, batch: int) -> None:
    data = pd.DataFrame({"passthrough_extra__value": [1, 2, 3]})
    actor = REaLTabFormerActor(
        "tabular",
        fit_params={"n_critic": 0, "device": "cpu"},
        gen_params={"gen_batch": batch, "device": "cpu"},
    )
    model = fitted_model(trained_epoch=1, kept_epoch=None)
    model.sample.return_value = pd.DataFrame({"passthrough_extra__value": range(rows)}, index=range(10, 10 + rows))
    with patch.object(actor, "build_model", return_value=model):
        generated = actor.fit_and_generate(data, 3)

    pd.testing.assert_frame_equal(generated, pd.DataFrame({"passthrough_extra__value": range(min(rows, 3))}))
    model.sample.assert_called_once_with(n_samples=3, gen_batch=max(1, min(batch, 3)), device="cpu")


def test_fit_runs_the_critic_by_default_and_records_the_kept_epoch() -> None:
    actor = REaLTabFormerActor("tabular")
    model = fitted_model(trained_epoch=50.0, kept_epoch=40.0)

    actor.fit(model, pd.DataFrame({"a": [1, 2]}), device="cpu")

    kwargs = model.fit.call_args.kwargs
    assert kwargs["n_critic"] == N_CRITIC > 0
    assert kwargs["gen_kwargs"] == {}
    assert kwargs["save_full_every_epoch"] == 0
    assert actor.run_metadata == {"trained_epochs": 50.0, "kept_epoch": 40.0}


def test_fit_without_the_critic_keeps_the_last_epoch() -> None:
    actor = REaLTabFormerActor("tabular")
    model = fitted_model(trained_epoch=100.0, kept_epoch=None)

    actor.fit(model, pd.DataFrame({"a": [1, 2]}), n_critic=0, device="cpu")

    kwargs = model.fit.call_args.kwargs
    assert kwargs["n_critic"] == 0
    assert "gen_kwargs" not in kwargs
    assert "save_full_every_epoch" not in kwargs
    assert actor.run_metadata == {"trained_epochs": 100.0, "kept_epoch": 100.0}


def test_fit_preserves_explicit_generation_and_save_options() -> None:
    actor = REaLTabFormerActor("tabular")
    model = fitted_model(trained_epoch=10.0, kept_epoch=10.0)

    actor.fit(model, pd.DataFrame({"a": [1]}), device="cpu", gen_kwargs={"gen_batch": 64}, save_full_every_epoch=10)

    kwargs = model.fit.call_args.kwargs
    assert kwargs["gen_kwargs"] == {"gen_batch": 64}
    assert kwargs["save_full_every_epoch"] == 10


@pytest.mark.parametrize(
    ("model_params", "fit_params", "save_strategy"),
    [
        ({}, {}, None),
        ({}, {"n_critic": 0}, "no"),
        ({"train_size": 0.8}, {"n_critic": 0}, None),
        ({"save_strategy": "epoch"}, {"n_critic": 0}, "epoch"),
    ],
)
def test_checkpoints_disabled_without_critic_or_validation_split(
    model_params: dict, fit_params: dict, save_strategy: str | None, mocker: Mock
) -> None:
    actor = REaLTabFormerActor("tabular", model_params=model_params, fit_params=fit_params)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    assert model_instance(actor).init_kwargs.get("save_strategy") == save_strategy
