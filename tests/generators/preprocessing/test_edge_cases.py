"""This module tests edge cases, error conditions, and integration for privacypark.preprocessing."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pytest_mock import MockerFixture
from sklearn.exceptions import NotFittedError

from privacypark.generators.columns import ensure_numpy_dtypes
from privacypark.generators.preprocessing import (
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

    def test_ensure_numpy_dtypes_encodes_categorical_columns_when_requested(self) -> None:
        """Numeric-only providers can still request categorical integer codes."""
        test_data = pd.DataFrame({"cat": ["beta", "alpha", None]}).convert_dtypes()

        normalized = ensure_numpy_dtypes(test_data, encode_categorical=True)

        assert pd.api.types.is_integer_dtype(normalized["cat"])
        assert set(normalized["cat"].tolist()) == {-1, 0, 1}


def create_mock_processor(mocker: Mock, transform_result: pd.DataFrame | None = None) -> Mock:
    """Create a mock processor for testing purposes."""
    result = transform_result if transform_result is not None else pd.DataFrame({"transformed": [1, 2, 3, 4]})
    mock = Mock()
    mock.fit_transform.return_value = mock.transform.return_value = result
    # Prevent iteration errors: transform_data walks the configured transformers before
    # fitting and the fitted ones (transformers_) afterwards.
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
        mock_minmax = mocker.patch("privacypark.generators.preprocessing.MinMaxScaler")
        mock_onehot = mocker.patch("privacypark.generators.preprocessing.OneHotEncoder")

        config = DomainConfigFactory.create({"cont": "continuous", "cat": "nominal"})
        make_preprocessor_from_domain_config(config, "OneHotEncoder", "minmax")

        mock_minmax.assert_called()
        mock_onehot.assert_called()
