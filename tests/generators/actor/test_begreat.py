import json

from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.begreat import DEFAULT_SAMPLE_BATCH, MAX_SAMPLE_ATTEMPTS, BeGreatActor


@pytest.mark.parametrize("options", [{}, {"max_length": 200}])
def test_generation_options(options: dict) -> None:
    model = Mock()
    model.sample.return_value = pd.DataFrame({"a": [0]})
    actor = BeGreatActor("great")
    actor.fit(model, pd.DataFrame({"a": [0]}))

    actor.generate(model, 1, **options)

    assert model.sample.call_args.kwargs == {
        "n_samples": DEFAULT_SAMPLE_BATCH,
        "k": DEFAULT_SAMPLE_BATCH,
        "device": "auto",
        **options,
    }


@pytest.mark.parametrize("batch", [None, 25])
def test_retries_unknown_categories(batch: int | None) -> None:
    data = pd.DataFrame(
        {
            "passthrough__bit": ["0", "1"],
            "ordinal_manual__level": [0, 2],
            "ordinal_auto__grade": [0, 1],
            "passthrough_extra__count": [10, 20],
        }
    )
    first = pd.DataFrame(
        {
            "passthrough__bit": ["0", "no", "1", "0", None],
            "ordinal_manual__level": [0.0, 0.0, 1.0, 2.0, 9.0],
            "ordinal_auto__grade": [1.0, 0.0, 1.0, 0.5, 9.0],
            "passthrough_extra__count": [15.5] * 5,
        }
    )
    second = data.iloc[[1]].astype({"ordinal_manual__level": float, "ordinal_auto__grade": float})
    model = Mock()
    model.sample.side_effect = [first, second]
    actor = BeGreatActor("great")
    actor.fit(model, data)

    generated = actor.generate(model, 2, **({"k": batch} if batch is not None else {}))

    pd.testing.assert_frame_equal(generated, pd.concat([first.iloc[[0]], second], ignore_index=True))
    assert json.loads(json.dumps(actor.run_metadata))["rejected_rows"] == 4
    assert [call.kwargs["n_samples"] for call in model.sample.call_args_list] == [2, 1]
    assert all(call.kwargs["k"] == (batch or DEFAULT_SAMPLE_BATCH) for call in model.sample.call_args_list)


def test_stops_after_repeated_unknown_categories() -> None:
    model = Mock()
    model.sample.return_value = pd.DataFrame({"passthrough__bit": ["no"]})
    actor = BeGreatActor("great")
    actor.fit(model, pd.DataFrame({"passthrough__bit": ["0", "1"]}))

    with pytest.raises(RuntimeError, match=f"returned 0 of 1 rows after {MAX_SAMPLE_ATTEMPTS} attempts"):
        actor.generate(model, 1)

    assert model.sample.call_count == MAX_SAMPLE_ATTEMPTS
    assert actor.run_metadata["rejected_rows"] == MAX_SAMPLE_ATTEMPTS


def test_keeps_missing_values_only_in_columns_with_missing_values() -> None:
    data = pd.DataFrame({"passthrough__sex": ["F", None, "M"], "passthrough__race": ["a", "b", "a"]})
    model = Mock()
    actor = BeGreatActor("great")
    actor.fit(model, data)
    names = model.fit.call_args.args[0].columns
    model.sample.return_value = pd.DataFrame([[None, "a"], ["F", None], ["M", "b"]], columns=names)

    generated = actor.generate(model, 2)

    assert generated["passthrough__sex"].isna().tolist() == [True, False]
    assert generated["passthrough__race"].tolist() == ["a", "b"]
    assert actor.run_metadata["rejected_rows"] == 1


def test_allows_labels_from_population_domain() -> None:
    data = pd.DataFrame({"passthrough__race": ["a", "b"], "ordinal_auto__grade": [0, -1]})
    model = Mock()
    actor = BeGreatActor("great")
    actor.set_bounds(
        {"passthrough__race": {"categories": ["a", "b", "c"]}, "ordinal_auto__grade": {"categories": [0, 1, 2]}}
    )
    actor.fit(model, data)
    names = model.fit.call_args.args[0].columns
    rows = [["c", 2.0], ["d", 0.0], ["a", -1.0], ["b", 3.0]]
    model.sample.return_value = pd.DataFrame(rows, columns=names)

    generated = actor.generate(model, 2)

    assert generated.to_numpy().tolist() == [["c", 2.0], ["a", -1.0]]
    assert actor.run_metadata["rejected_rows"] == 2


def test_distinguishes_none_from_missing_values() -> None:
    data = pd.DataFrame({"passthrough__label": ["None", "%4Eone", None]})
    model = Mock()
    actor = BeGreatActor("great")
    actor.fit(model, data)
    escaped = model.fit.call_args.args[0]
    assert escaped.iloc[:2, 0].tolist() == ["%4Eone", "%254Eone"]
    assert pd.isna(escaped.iloc[2, 0])
    # Apply the missing-value replacement used by be-great's text parser.
    model.sample.return_value = escaped.replace("None", None)

    generated = actor.generate(model, 3)

    assert generated.iloc[:2, 0].tolist() == ["None", "%4Eone"]
    assert pd.isna(generated.iloc[2, 0])
