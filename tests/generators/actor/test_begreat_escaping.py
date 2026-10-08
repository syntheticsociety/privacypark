from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.begreat import BeGreatActor, _escape, _unescape


def test_strips_prefixes_and_escapes_names_and_labels() -> None:
    data = pd.DataFrame(
        {
            "passthrough__first name": ["Bob, Jr.", "a, b, c", "x is y"],
            "passthrough__café": ["50%", "%2C", "é"],
            "passthrough_extra__a,b": [0.25, 0.5, 0.75],
            "ordinal_manual__a is b": [0, 1, 2],
        }
    )
    original = data.copy()
    model = Mock()
    actor = BeGreatActor("great")

    actor.fit(model, data, conditional_col="passthrough__first name")
    encoded = model.fit.call_args.args[0]
    assert model.fit.call_args.kwargs["conditional_col"] == "first name"
    assert list(encoded.columns) == ["first name", "café", "a%2Cb", "a%20is b"]
    assert list(encoded["first name"]) == ["Bob%2C Jr.", "a%2C b%2C c", "x%20is y"]
    assert list(encoded["café"]) == ["50%25", "%252C", "é"]
    assert list(encoded["a%2Cb"]) == [0.25, 0.5, 0.75]
    model.sample.return_value = encoded

    generated = actor.generate(model, len(data))

    pd.testing.assert_frame_equal(generated, original)
    pd.testing.assert_frame_equal(data, original)
    assert actor.run_metadata["rejected_rows"] == 0


@pytest.mark.parametrize(
    "text",
    ["Bob, Jr.", "x is y", "a  is  b", "this is", "is it", " lead", "trail ", "\t", "two\nlines", "%2C", "café"],
)
def test_escaped_text_survives_be_great_parsing(text: str) -> None:
    escaped = _escape(text)
    # be-great 0.0.14 writes "name is value, ...", splits on "," and then on " is " (great_utils.py)
    feature = f"{escaped} is {escaped}, other is 1".split(",")[0].strip().split(" is ")

    assert feature == [escaped, escaped]
    assert _unescape(escaped) == text


@pytest.mark.parametrize(
    ("column", "distribution", "expected"),
    [
        ("passthrough__a,b", {"x is y": 0.5, "%2C": 0.5}, {"x%20is y": 0.5, "%252C": 0.5}),
        ("ordinal_manual__a,b", {0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}),
        ("passthrough_extra__a,b", [0.5, 1.5], [0.5, 1.5]),
    ],
)
def test_escapes_sample_options(column, distribution, expected) -> None:
    data = pd.DataFrame({column: list(distribution)})
    model = Mock()
    actor = BeGreatActor("great")
    actor.fit(model, data)
    model.sample.return_value = model.fit.call_args.args[0]

    actor.generate(model, 2, start_col=column, start_col_dist=distribution)

    assert model.sample.call_args.kwargs["start_col"] == "a%2Cb"
    assert model.sample.call_args.kwargs["start_col_dist"] == expected
