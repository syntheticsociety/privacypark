"""This module tests edge cases, error conditions, and integration for privacypark.preprocessing."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pytest_mock import MockerFixture
from sklearn.exceptions import NotFittedError

from privacypark.datatypes import DomainConfig
from privacypark.generators.columns import ensure_numpy_dtypes, ensure_parquet_dtypes
from privacypark.generators.preprocessing import (
    inverse_transform_data,
    make_preprocessor_from_domain_config,
    transform_data,
)

from tests.generators.preprocessing.factories import DataFrameFactory, DomainConfigFactory


class TestEdgeCases:
    """Tests for edge cases and error conditions in data preprocessing."""

    @pytest.mark.parametrize(
        ("case_type", "should_raise"),
        [
            ("empty", True),
            ("single_row", False),
            ("single_category", False),
            ("all_unique", False),
            ("mixed_types", True),  # Mixed types should fail
            ("extreme_values", True),  # Extreme values should fail with sklearn
        ],
    )
    def test_edge_cases(self, case_type: str, should_raise: bool) -> None:
        """Test edge cases in data preprocessing."""
        test_data = DataFrameFactory.edge_case(case_type)

        if should_raise:
            # Configure domain based on the specific edge case
            if case_type == "empty":
                config = DomainConfigFactory.create({"a": "continuous"})
            elif case_type == "mixed_types":
                config = DomainConfigFactory.create({"mixed_cat": "nominal"})
            elif case_type == "extreme_values":
                config = DomainConfigFactory.create({"extreme_vals": "continuous"})
            else:
                config = DomainConfigFactory.create({"a": "continuous"})

            with pytest.raises((ValueError, TypeError)):
                transform_data(test_data, config, "OneHotEncoder", "minmax")
        else:
            # Auto-detect appropriate feature types for non-failing cases
            if case_type in ["single_category", "all_unique", "mixed_types"]:
                features = dict.fromkeys(test_data.columns, "nominal")
            else:
                features = {
                    col: "continuous" if test_data[col].dtype in [np.float64, np.int64] else "nominal"
                    for col in test_data.columns
                }

            config = DomainConfigFactory.create(features)
            _, _ = transform_data(test_data, config, "OneHotEncoder", "minmax")

    def test_unfitted_processors(self) -> None:
        """Test error handling when using processors before fitting."""
        config = DomainConfigFactory.create({"column": "nominal"})
        processor = make_preprocessor_from_domain_config(config, "OneHotEncoder", "minmax")

        test_data = pd.DataFrame({"column": ["a", "b", "c"]})

        # Should raise error when trying to transform without fitting
        with pytest.raises((ValueError, NotFittedError)):
            processor.transform(test_data)

        # Should work after fitting
        processor.fit(test_data)
        transformed = processor.transform(test_data)
        assert isinstance(transformed, pd.DataFrame | np.ndarray)

    def test_mock_error_handling(self, mocker: MockerFixture) -> None:
        """Test error handling with mocked preprocessor components."""
        mock_processor = Mock()
        mock_processor.fit_transform.side_effect = ValueError("Mocked error")
        mock_processor.transformers = []  # Prevent iteration errors

        mocker.patch(
            "privacypark.generators.preprocessing.make_preprocessor_from_domain_config", return_value=mock_processor
        )

        config = DomainConfigFactory.mixed()
        test_data = DataFrameFactory.mixed()

        with pytest.raises(ValueError, match="Mocked error"):
            transform_data(test_data, config, "OneHotEncoder", "minmax")

    def test_ensure_numpy_dtypes_preserves_string_extension_columns(self) -> None:
        """Pandas StringDtype has no numpy_dtype; passthrough labels must survive worker normalization."""
        test_data = pd.DataFrame({"cat": ["alpha", "beta", "alpha"]}).convert_dtypes()

        normalized = ensure_numpy_dtypes(test_data)

        assert normalized["cat"].dtype == object
        assert normalized["cat"].tolist() == ["alpha", "beta", "alpha"]

    def test_passthrough_string_columns_survive_worker_dtype_normalization(self) -> None:
        """String labels remain unchanged when preparing worker input."""
        test_data = pd.DataFrame({"cat": ["alpha", "beta", "alpha"], "value": [0.0, 1.0, np.nan]})
        config = DomainConfigFactory.create({"cat": "nominal", "value": "continuous"})
        transformed, _ = transform_data(test_data, config, "passthrough", "minmax")

        normalized = ensure_numpy_dtypes(transformed)

        assert normalized["passthrough__cat"].dtype == object
        assert normalized["passthrough__cat"].tolist() == ["alpha", "beta", "alpha"]
        assert transformed["minmax__value"].dtype == np.dtype("float64")
        assert pd.api.types.is_float_dtype(normalized["minmax__value"])
        assert normalized["minmax__value"].isna().sum() == 1


def create_mock_processor(mocker: Mock, transform_result: pd.DataFrame | None = None) -> Mock:
    """Create a mock processor for testing purposes."""
    result = transform_result if transform_result is not None else pd.DataFrame({"transformed": [1, 2, 3, 4]})
    mock = Mock()
    mock.fit_transform.return_value = mock.transform.return_value = result
    mock.transformers = mock.transformers_ = []
    mocker.patch("privacypark.generators.preprocessing.make_preprocessor_from_domain_config", return_value=mock)
    return mock


class TestIntegrationWithMocks:
    """Integration tests using mocked sklearn components."""

    def test_transformation_with_mocks(self, mocker: MockerFixture) -> None:
        """Test data transformation pipeline with mocked processors."""
        mock_result = pd.DataFrame({"transformed": [1, 2, 3, 4]})
        mock_processor = create_mock_processor(mocker, mock_result)

        config = DomainConfigFactory.mixed()
        test_data = DataFrameFactory.mixed()

        _, processor = transform_data(test_data, config, "OneHotEncoder", "minmax")

        mock_processor.fit_transform.assert_called_once()
        assert processor is mock_processor

    def test_preprocessor_creation_with_mocks(self, mocker: MockerFixture) -> None:
        """Test preprocessor factory with mocked sklearn components."""
        mock_minmax = mocker.patch("privacypark.generators.preprocessing._CheckedMinMaxScaler")
        mock_onehot = mocker.patch("privacypark.generators.preprocessing._ReversibleOneHotEncoder")

        config = DomainConfigFactory.create({"cont": "continuous", "cat": "nominal"})
        make_preprocessor_from_domain_config(config, "OneHotEncoder", "minmax")

        mock_minmax.assert_called()
        mock_onehot.assert_called()


class TestGeneratorOutputThatIsNotNumbers:
    @staticmethod
    def _fitted(nominal_encoder="OrdinalEncoder", continuous_encoder="minmax"):
        data = pd.DataFrame({"value": [1.0, 2.0, 3.0], "label": ["x", "y", "x"]})
        config = DomainConfig.from_dict({"features": {"value": "continuous", "label": "nominal"}})
        return transform_data(data, config, nominal_encoder, continuous_encoder)

    def test_text_in_a_numeric_column_names_the_step_and_the_column(self) -> None:
        encoded, processor = self._fitted()
        broken = encoded.copy()
        broken["minmax__value"] = ["?", "?", "?"]

        with pytest.raises(ValueError, match=r"not numbers in the 'minmax' column\(s\) 'minmax__value'"):
            inverse_transform_data(broken, processor)

    def test_numbers_stored_as_objects_still_decode(self) -> None:
        """A generator writing a category column as pandas objects used to raise from np.isnan."""
        encoded, processor = self._fitted()
        boxed = encoded.astype(object)

        decoded = inverse_transform_data(boxed, processor)

        assert decoded["label"].tolist() == ["x", "y", "x"]

    def test_none_decodes_like_a_missing_value(self) -> None:
        encoded, processor = self._fitted()
        empty = encoded.astype(object)
        empty["nominal_as_ordinal_auto__label"] = [None, None, None]

        decoded = inverse_transform_data(empty, processor)

        assert decoded["label"].isna().all()

    def test_labels_in_a_passthrough_column_are_left_alone(self) -> None:
        encoded, processor = self._fitted(nominal_encoder="passthrough", continuous_encoder="passthrough")

        decoded = inverse_transform_data(encoded, processor)

        assert decoded["label"].tolist() == ["x", "y", "x"]

    @staticmethod
    def _fitted_ordinal():
        data = pd.DataFrame({"value": [1.0, 2.0, 3.0], "size": ["small", "medium", "large"]})
        config = DomainConfig.from_dict(
            {
                "features": {"value": "continuous", "size": "ordinal"},
                "features_categories": {"size": ["small", "medium", "large"]},
            }
        )
        return transform_data(data, config, "OrdinalEncoder", "minmax")

    @pytest.mark.parametrize("overshoot", [4.0, 1e18, 1e308, np.inf])
    def test_an_ordinal_code_far_above_the_range_lands_on_the_last_category(self, overshoot: float) -> None:
        """Casting 1e308 to int64 overflows to a negative number, which used to decode as missing."""
        encoded, processor = self._fitted_ordinal()
        overshooting = encoded.copy()
        overshooting["ordinal_manual__size"] = overshoot

        decoded = inverse_transform_data(overshooting, processor)

        assert decoded["size"].tolist() == ["large", "large", "large"]

    @pytest.mark.parametrize("code", [-1.0, -2.0, -1e308, np.nan])
    def test_a_negative_or_missing_ordinal_code_decodes_to_a_missing_value(self, code: float) -> None:
        encoded, processor = self._fitted_ordinal()
        negative = encoded.copy()
        negative["ordinal_manual__size"] = code

        assert inverse_transform_data(negative, processor)["size"].isna().all()

    def test_a_column_whose_range_overflows_float64_is_refused_by_minmax(self) -> None:
        data = pd.DataFrame({"value": [-1.5e308, 1.5e308, 0.0]})
        config = DomainConfig.from_dict({"features": {"value": "continuous"}})

        with pytest.raises(ValueError, match="range that overflows float64"):
            transform_data(data, config, "passthrough", "minmax")

    def test_a_fully_missing_column_still_scales(self) -> None:
        data = pd.DataFrame({"value": [np.nan, np.nan], "other": [1.0, 2.0]})
        config = DomainConfig.from_dict({"features": {"value": "continuous", "other": "continuous"}})

        encoded, processor = transform_data(data, config, "passthrough", "minmax")

        assert encoded["minmax__value"].isna().all()
        assert inverse_transform_data(encoded, processor)["value"].isna().all()


class TestParquetRoundTrip:
    @staticmethod
    def _round_trip(frame: pd.DataFrame, tmp_path) -> pd.DataFrame:
        path = tmp_path / "input.parquet"
        ensure_parquet_dtypes(frame).to_parquet(path, index=False)
        return ensure_numpy_dtypes(pd.read_parquet(path))

    def test_booleans_with_missings_keep_their_labels(self, tmp_path) -> None:
        """fastparquet writes an object column of booleans with missing values as 1.0/0.0."""
        frame = pd.DataFrame({"passthrough__flag": pd.Series([True, np.nan, False], dtype=object)})

        restored = self._round_trip(frame, tmp_path)

        assert restored["passthrough__flag"].tolist()[0] is True
        assert restored["passthrough__flag"].tolist()[2] is False
        assert pd.isna(restored["passthrough__flag"].tolist()[1])

    def test_booleans_without_missings_are_untouched(self, tmp_path) -> None:
        frame = pd.DataFrame({"passthrough__flag": [True, False, True]})

        restored = self._round_trip(frame, tmp_path)

        assert restored["passthrough__flag"].tolist() == [True, False, True]

    @pytest.mark.parametrize(
        "values",
        [
            pd.Series(["a", "b", "a"], dtype=object),
            pd.Series([1.0, np.nan, 2.0]),
            pd.Series([1, 2, 3]),
            pd.Series([1.0, True, "a"], dtype=object),  # mixed: not all booleans, left alone
        ],
    )
    def test_other_columns_keep_their_type(self, values, tmp_path) -> None:
        frame = pd.DataFrame({"passthrough__col": values})

        assert ensure_parquet_dtypes(frame)["passthrough__col"].dtype == values.dtype


class TestMissingMarkerAfterNormalisation:
    @pytest.mark.parametrize(
        "series",
        [
            pd.Series([True, None, False], dtype="boolean"),
            pd.Series(["a", None, "b"], dtype="string"),
            pd.Series(["a", None, "b"], dtype="category"),
        ],
        ids=["boolean", "string", "category"],
    )
    def test_a_pandas_missing_value_becomes_a_numpy_one(self, series: pd.Series) -> None:
        normalised = ensure_numpy_dtypes(pd.DataFrame({"passthrough__col": series}))

        value = normalised["passthrough__col"].iloc[1]
        assert pd.isna(value)
        assert not isinstance(value, type(pd.NA)), "pandas' NA reached a generator"
        assert np.isnan(np.asarray([value], dtype=float)).all()

    def test_values_that_are_present_are_left_alone(self) -> None:
        frame = pd.DataFrame({"passthrough__flag": pd.Series([True, None, False], dtype="boolean")})

        normalised = ensure_numpy_dtypes(frame)

        assert normalised["passthrough__flag"].iloc[0] is True
        assert normalised["passthrough__flag"].iloc[2] is False
