"""Tests for the three built-in baseline models."""

import numpy as np
import pandas as pd
import pytest

from privacypark.generators.builtin.models import HeadModel, IndHistModel, ResampleModel


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [31.0, 47.0, 58.0, 22.0, np.nan],
            "sex": ["M", "F", "F", "M", "F"],
        }
    )


class TestIndHist:
    def test_it_returns_the_requested_number_of_rows_and_the_same_columns(self, frame) -> None:
        model = IndHistModel()
        model.fit(frame)

        sample = model.sample(11)

        assert len(sample) == 11
        assert list(sample.columns) == list(frame.columns)

    def test_every_value_it_returns_came_from_the_column_it_is_in(self, frame) -> None:
        model = IndHistModel()
        model.fit(frame)

        sample = model.sample(50)

        for column in frame.columns:
            seen = set(sample[column].dropna())
            assert seen <= set(frame[column].dropna()), column

    def test_it_breaks_the_link_between_columns(self, frame) -> None:
        model = IndHistModel()
        model.fit(pd.DataFrame({"a": [0, 1], "b": [0, 1]}))

        pairs = {tuple(row) for row in model.sample(200)[["a", "b"]].to_numpy()}

        assert pairs - {(0, 0), (1, 1)}, "independent sampling never produced a crossed pair"


class TestResample:
    def test_it_returns_rows_that_existed(self, frame) -> None:
        model = ResampleModel()
        model.fit(frame)

        sample = model.sample(3)

        assert len(sample) == 3
        for row in sample.itertuples(index=False):
            assert ((frame["sex"] == row.sex) & ((frame["age"] == row.age) | frame["age"].isna())).any()

    def test_without_replacement_it_cannot_return_more_rows_than_it_saw(self, frame) -> None:
        model = ResampleModel()
        model.fit(frame)

        with pytest.raises(ValueError, match="larger sample than population"):
            model.sample(len(frame) + 1)

    def test_with_replacement_it_can(self, frame) -> None:
        model = ResampleModel()
        model.fit(frame)

        assert len(model.sample(len(frame) + 7, replace=True)) == len(frame) + 7


class TestHead:
    def test_it_returns_the_first_rows_unchanged(self, frame) -> None:
        model = HeadModel()
        model.fit(frame)

        pd.testing.assert_frame_equal(model.sample(3), frame.head(3))

    def test_it_refuses_to_return_more_rows_than_it_saw(self, frame) -> None:
        model = HeadModel()
        model.fit(frame)

        with pytest.raises(ValueError, match=r"Cannot generate 6 rows \(5 rows max\)"):
            model.sample(len(frame) + 1)
