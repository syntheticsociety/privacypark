import json

from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.begreat import DEFAULT_SAMPLE_BATCH, BeGreatActor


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
def test_filters_unknown_categories_in_one_call(batch: int | None) -> None:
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
    model = Mock()
    model.sample.return_value = first
    actor = BeGreatActor("great")
    actor.fit(model, data)

    generated = actor.generate(model, 2, **({"k": batch} if batch is not None else {}))

    pd.testing.assert_frame_equal(generated, first.iloc[[0]])
    assert json.loads(json.dumps(actor.run_metadata))["rejected_rows"] == 4
    model.sample.assert_called_once_with(
        n_samples=batch or DEFAULT_SAMPLE_BATCH, k=batch or DEFAULT_SAMPLE_BATCH, device="auto"
    )


@pytest.mark.parametrize("labels", [[], ["no"]])
def test_empty_dataset_without_retrying(labels: list[str]) -> None:
    model = Mock()
    model.sample.return_value = pd.DataFrame({"bit": labels})
    actor = BeGreatActor("great")
    actor.fit(model, pd.DataFrame({"passthrough__bit": ["0", "1"]}))

    generated = actor.generate(model, 1)

    assert generated.empty
    assert generated.columns.tolist() == ["passthrough__bit"]
    model.sample.assert_called_once()
    assert actor.run_metadata["rejected_rows"] == len(labels)


@pytest.mark.parametrize("kept", [20, 75])
def test_output_row_count(kept: int) -> None:
    model = Mock()
    model.sample.return_value = pd.DataFrame({"bit": ["0"] * kept + ["no"] * 25})
    actor = BeGreatActor("great", gen_params={"k": 10})
    actor.fit(model, pd.DataFrame({"passthrough__bit": ["0", "1"]}))

    generated = actor.generate_data(model, 50)

    assert generated["passthrough__bit"].tolist() == ["0"] * min(kept, 50)
    assert generated.index.tolist() == list(range(min(kept, 50)))
    assert actor.run_metadata["rejected_rows"] == 25
    model.sample.assert_called_once_with(n_samples=50, k=10, device="auto")


@pytest.mark.parametrize(("guided", "asked"), [(False, DEFAULT_SAMPLE_BATCH), (True, 3)])
def test_asks_for_a_whole_batch_unless_sampling_is_guided(guided: bool, asked: int) -> None:
    model = Mock()
    model.sample.return_value = pd.DataFrame({"passthrough__bit": ["0"] * asked})
    actor = BeGreatActor("great")
    actor.fit(model, pd.DataFrame({"passthrough__bit": ["0", "1"]}))

    actor.generate(model, 3, guided_sampling=guided)

    assert model.sample.call_args.kwargs["n_samples"] == asked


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
