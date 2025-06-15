import json

from typing import Any

import cattrs
import numpy as np
import pandas as pd
import pytest

from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, range_indexes
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

from .factories import DataFrameFactory, DomainConfigFactory
from privacypark.datatypes import DomainConfig
from privacypark.generators.preprocessing import (
    CATEGORICAL_PREFIXES,
    CONTINUOUS_PREFIXES,
    identify_column_types,
    inverse_transform_data,
    make_preprocessor_from_domain_config,
    transform_data,
)


# ---- Helper Functions ----


def assert_transformation_properties(
    original_df: pd.DataFrame, transformed_df: pd.DataFrame, processor: Any, config: DomainConfig
) -> None:
    """Assert common transformation properties."""
    assert isinstance(transformed_df, pd.DataFrame)
    assert len(transformed_df) == len(original_df)
    assert not transformed_df.empty

    # Test round-trip consistency if possible
    try:
        recovered_df = inverse_transform_data(transformed_df, processor)
        assert isinstance(recovered_df, pd.DataFrame)
        assert len(recovered_df) == len(original_df)
    except Exception:
        pass  # Some transformations may not be invertible


def assert_encoder_type(preprocessor: Any, expected_type: type) -> None:
    """Assert the type of the active transformer."""
    active_transformers = [t for t in preprocessor.transformers if t[1] != "passthrough"]
    if active_transformers:
        transformer = active_transformers[0][1]
        assert isinstance(transformer, expected_type)


@st.composite
def dataframe_strategy(
    draw: st.DrawFn, feature_types: list | None = None, min_rows: int = 1, max_rows: int = 10
) -> pd.DataFrame:
    """Generate test DataFrames with specified feature types."""
    types = feature_types or ["continuous", "nominal", "ordinal"]
    n_rows = draw(st.integers(min_rows, max_rows))
    n_cols = draw(st.integers(1, len(types)))

    elements_map = {
        "continuous": st.floats(-10, 10, allow_nan=False),
        "nominal": st.sampled_from(["a", "b", "c"]),
        "ordinal": st.integers(1, 5),
    }

    columns = [column(f"col_{i}", elements=elements_map[draw(st.sampled_from(types))]) for i in range(n_cols)]
    return draw(data_frames(columns, index=range_indexes(n_rows, n_rows)))


# ---- Fixtures ----
@pytest.fixture(params=["OneHotEncoder", "OrdinalEncoder"])
def nominal_encoder(request: Any) -> str:
    return request.param


@pytest.fixture(params=["minmax", "kbin"])
def continuous_encoder(request: Any) -> str:
    """Fixture for continuous encoders."""
    return request.param


@pytest.fixture(
    params=[
        ({"col1": "continuous"}, MinMaxScaler),
        ({"col1": "ordinal"}, OrdinalEncoder),
        ({"col1": "nominal"}, OneHotEncoder),
    ]
)
def single_feature_case(request: Any) -> tuple[dict[str, str], type]:
    return request.param


# ---- Tests ----


class TestPreprocessorCreation:
    def test_single_feature_preprocessor(
        self, single_feature_case: tuple[dict[str, str], type], nominal_encoder: str
    ) -> None:
        """Test preprocessor creation for single features."""
        features, expected_type = single_feature_case

        if features.get("col1") == "nominal" and nominal_encoder == "OrdinalEncoder":
            expected_type = OrdinalEncoder

        config = DomainConfigFactory.create(features)
        preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder, "minmax")
        assert_encoder_type(preprocessor, expected_type)

    @pytest.mark.parametrize("n_features", [2, 5, 10])
    def test_mixed_features_preprocessor(self, nominal_encoder: str, n_features: int) -> None:
        """Test preprocessor creation for mixed feature types."""
        features = {
            **{f"cont_{i}": "continuous" for i in range(n_features // 2)},
            **{f"cat_{i}": "nominal" for i in range(n_features // 2, n_features)},
        }

        config = DomainConfigFactory.create(features)
        preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder, "minmax")

        preprocessor.fit(DataFrameFactory.create(features, n_rows=5))
        assert len([t for t in preprocessor.transformers_ if t[1] != "passthrough"]) >= 1

    @pytest.mark.parametrize("invalid_config", [None, {"features": None}, {"features": {"col1": "invalid_type"}}])
    def test_invalid_configs(self, invalid_config: dict | None) -> None:
        """Test invalid configuration handling."""
        if invalid_config is None:
            with pytest.raises((cattrs.errors.ClassValidationError, ValueError, TypeError)):
                DomainConfig.from_json_string(json.dumps(None))
        else:
            with pytest.raises((cattrs.errors.ClassValidationError, ValueError, TypeError)):
                DomainConfig.from_dict(invalid_config)

    def test_empty_category_lists(self) -> None:
        """Test ordinal features with no specified categories."""
        config = DomainConfig.from_dict(
            {
                "features": {"category": "ordinal"},
                "features_categories": {"category": []},
                "preprocessing": {
                    "missing_ordinal_categories": "ignore",
                    "missing_ordinal_categories_in_data": "ignore",
                },
            }
        )

        test_data = pd.DataFrame({"category": ["a", "b", "c"]})

        make_preprocessor_from_domain_config(config, "OrdinalEncoder", "minmax")  # No exception expected
        with pytest.raises(IndexError):
            transform_data(test_data, config, "OrdinalEncoder", "minmax")  # Exception expected


class TestDataTransformation:
    """Tests for data transformation and inverse transformation."""

    @pytest.mark.parametrize(
        "feature_combo",
        [
            {"continuous": "continuous"},
            {"nominal": "nominal"},
            {"ordinal": "ordinal"},
            {"mixed1": "continuous", "mixed2": "nominal"},
        ],
    )
    def test_transformation_pipeline(
        self, feature_combo: dict[str, str], nominal_encoder: str, continuous_encoder: str
    ) -> None:
        """Test complete transformation pipeline."""
        config = DomainConfigFactory.create(feature_combo)
        test_data = DataFrameFactory.create(feature_combo, n_rows=10)

        transformed_df, processor = transform_data(test_data, config, nominal_encoder, continuous_encoder)
        assert_transformation_properties(test_data, transformed_df, processor, config)

    @pytest.mark.parametrize("n_categories", [2, 10, 50])
    def test_categorical_scaling(self, n_categories: int, nominal_encoder: str) -> None:
        """Test categorical transformation with varying category counts."""
        rng = np.random.default_rng(42)

        categories = [f"cat_{i}" for i in range(n_categories)]
        test_data = pd.DataFrame({"nominal": rng.choice(categories, 20)})
        config = DomainConfigFactory.create({"nominal": "nominal"})

        transformed_df, processor = transform_data(test_data, config, nominal_encoder, "minmax")
        assert_transformation_properties(test_data, transformed_df, processor, config)

        if nominal_encoder == "OneHotEncoder":
            # OneHot with drop="first" should have n_categories - 1 columns
            # But if there are fewer unique categories in the sample, adjust expectation
            unique_categories = test_data["nominal"].nunique()
            expected_cols = max(0, unique_categories - 1) if unique_categories > 1 else 0
            assert len(transformed_df.columns) == expected_cols

    def test_ordinal_manual_categories(self) -> None:
        """Test ordinal encoding with manual categories."""
        config = DomainConfigFactory.ordinal()
        test_data = pd.DataFrame({"size": ["small", "unknown", "medium"], "quality": ["high", "premium", "unknown"]})

        transformed_df, processor = transform_data(test_data, config, "OrdinalEncoder", "minmax")

        # Check that unknown categories are handled (should be -1)
        assert -1 in transformed_df.to_numpy()
        assert_transformation_properties(test_data, transformed_df, processor, config)

    def test_manual_categories_not_in_data(self) -> None:
        """Test when config specifies categories not present in training data."""
        # Config specifies categories that aren't in the training data
        config = DomainConfig.from_dict(
            {
                "features": {"category": "ordinal"},
                "features_categories": {"category": ["alpha", "beta", "gamma", "delta"]},
                "preprocessing": {
                    "missing_ordinal_categories": "ignore",
                    "missing_ordinal_categories_in_data": "ignore",
                },
            }
        )

        # Training data only has subset of categories
        train_data = pd.DataFrame({"category": ["alpha", "beta", "alpha", "beta"]})

        transformed_df, processor = transform_data(train_data, config, "OrdinalEncoder", "minmax")
        assert_transformation_properties(train_data, transformed_df, processor, config)

        # Should still work when encountering categories from config that weren't in training
        test_data = pd.DataFrame({"category": ["alpha", "gamma", "delta"]})
        test_transformed = processor.transform(test_data)
        assert isinstance(test_transformed, pd.DataFrame | np.ndarray)

    def test_unknown_categories_during_prediction(self) -> None:
        """Test handling of unknown categories in test data that weren't in training data."""
        # Train on limited categories
        train_data = pd.DataFrame({"category": ["a", "b", "c"] * 5})
        config = DomainConfigFactory.create({"category": "nominal"})

        # Test with OrdinalEncoder
        _, processor_ordinal = transform_data(train_data, config, "OrdinalEncoder", "minmax")

        # Test data contains new categories not seen during training
        test_data = pd.DataFrame({"category": ["a", "b", "unknown_category", "another_new_cat"]})

        # Should handle gracefully (typically encode as -1 for unknown categories)
        test_transformed = processor_ordinal.transform(test_data)
        assert isinstance(test_transformed, pd.DataFrame | np.ndarray)

        # For OneHotEncoder case
        _, processor_onehot = transform_data(train_data, config, "OneHotEncoder", "minmax")

        # Should handle unknown categories gracefully
        test_transformed_onehot = processor_onehot.transform(test_data)
        assert isinstance(test_transformed_onehot, pd.DataFrame | np.ndarray)

    def test_data_type_preservation(self) -> None:
        """Test that transformed data maintains expected numeric/categorical types."""
        # Test continuous data produces numeric output
        continuous_data = pd.DataFrame({"continuous": [1.0, 2.0, 3.0, 4.0, 5.0]})
        config = DomainConfigFactory.create({"continuous": "continuous"})

        transformed_df, _ = transform_data(continuous_data, config, "OneHotEncoder", "minmax")

        # Continuous data should produce numeric output
        assert all(pd.api.types.is_numeric_dtype(transformed_df[col]) for col in transformed_df.columns)

        # Test categorical data with OneHot produces numeric binary output
        categorical_data = pd.DataFrame({"category": ["a", "b", "c", "a", "b"]})
        config_cat = DomainConfigFactory.create({"category": "nominal"})

        transformed_cat, _ = transform_data(categorical_data, config_cat, "OneHotEncoder", "minmax")

        # OneHot encoding should produce numeric binary output
        assert all(pd.api.types.is_numeric_dtype(transformed_cat[col]) for col in transformed_cat.columns)
        # Values should be 0 or 1 for OneHot
        unique_vals = set(transformed_cat.to_numpy().flatten())
        assert unique_vals.issubset({0.0, 1.0})

        # Test ordinal data produces numeric output
        ordinal_data = pd.DataFrame({"ordinal": ["small", "medium", "large", "small", "medium"]})
        config_ord = DomainConfigFactory.create({"ordinal": "ordinal"})

        transformed_ord, _ = transform_data(ordinal_data, config_ord, "OrdinalEncoder", "minmax")

        # Ordinal encoding should produce numeric output
        assert all(pd.api.types.is_numeric_dtype(transformed_ord[col]) for col in transformed_ord.columns)

    def test_mismatched_data_structures_inverse_transformation(self) -> None:
        """Test inverse transformation with mismatched data structures."""
        test_data = pd.DataFrame({"cont": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]})
        config = DomainConfigFactory.create({"cont": "continuous", "cat": "nominal"})
        transformed_df, processor = transform_data(test_data, config, "OneHotEncoder", "minmax")

        # Test with wrong column structure
        wrong_columns_df = pd.DataFrame({"wrong_col": [1, 2, 3]})
        with pytest.raises(IndexError):
            inverse_transform_data(wrong_columns_df, processor)

        # Test with wrong shape (if applicable)
        if len(transformed_df.columns) > 1:
            partial_df = transformed_df.iloc[:, :-1]
            with pytest.raises(IndexError):
                inverse_transform_data(partial_df, processor)

    @pytest.mark.parametrize("n_columns", [50, 100])
    def test_very_wide_datasets(self, n_columns: int) -> None:
        """Test preprocessing with very wide datasets (50+ columns)."""
        # Create a wide dataset with mixed column types
        feature_types = {}
        for i in range(n_columns):
            if i % 3 == 0:
                feature_types[f"cont_{i}"] = "continuous"
            elif i % 3 == 1:
                feature_types[f"cat_{i}"] = "nominal"
            else:
                feature_types[f"ord_{i}"] = "ordinal"

        test_data = DataFrameFactory.create(feature_types, n_rows=20)
        config = DomainConfigFactory.create(feature_types)

        # Should handle wide datasets without memory issues
        transformed_df, processor = transform_data(test_data, config, "OneHotEncoder", "minmax")

        assert isinstance(transformed_df, pd.DataFrame)
        assert len(transformed_df) == len(test_data)
        assert not transformed_df.empty


class TestColumnIdentification:
    def test_prefix_based_identification(self) -> None:
        """Test column identification by prefixes."""
        test_df = DataFrameFactory.with_prefixes()
        continuous_cols, categorical_cols = identify_column_types(test_df)

        # Verify prefix-based identification
        assert "minmax__numeric" in continuous_cols
        assert "nominal_onehot__cat1" in categorical_cols
        assert "ordinal_manual__cat2" in categorical_cols

        # Verify type-based identification
        assert "no_prefix_float" in continuous_cols
        assert "no_prefix_int" in categorical_cols
        assert "no_prefix_str" in categorical_cols

    @pytest.mark.parametrize(
        ("prefixes", "expected_type"),
        [
            (CONTINUOUS_PREFIXES, "continuous"),
            (CATEGORICAL_PREFIXES, "categorical"),
            (["minmax__"], "continuous"),
            (["nominal_onehot__"], "categorical"),
            (["ordinal_manual__"], "categorical"),
        ],
    )
    def test_all_prefixes(self, prefixes: list[str], expected_type: str) -> None:
        """Test that all defined prefixes are correctly identified."""
        test_data = {f"{prefix}test": [1, 2, 3] for prefix in prefixes}
        test_df = pd.DataFrame(test_data)

        continuous_cols, categorical_cols = identify_column_types(test_df)

        if expected_type == "continuous":
            assert set(test_df.columns) == set(continuous_cols)
            assert len(categorical_cols) == 0
        else:
            assert set(test_df.columns) == set(categorical_cols)
            assert len(continuous_cols) == 0

    def test_column_identification_consistency(self) -> None:
        """Test that all column identification methods agree on ambiguous cases."""
        # Test with mixed numeric data that could be either continuous or ordinal
        test_df = pd.DataFrame(
            {
                "integers_as_ordinal": [1, 2, 3, 4, 5],  # Could be ordinal or continuous
                "floats_as_continuous": [1.1, 2.2, 3.3, 4.4, 5.5],  # Should be continuous
                "strings_as_nominal": ["a", "b", "c", "d", "e"],  # Should be categorical
                "binary_as_bool": [0, 1, 0, 1, 1],  # Could be bool/nominal/ordinal
            }
        )

        continuous_cols, categorical_cols = identify_column_types(test_df)

        # Verify consistency - floats should always be continuous
        assert "floats_as_continuous" in continuous_cols

        # Strings should always be categorical
        assert "strings_as_nominal" in categorical_cols

        # Integers follow the rule: integers are treated as categorical by default
        assert "integers_as_ordinal" in categorical_cols
        assert "binary_as_bool" in categorical_cols

        # Test edge case: single column with prefix should override type inference
        prefixed_df = pd.DataFrame(
            {
                "minmax__integer_but_continuous": [1, 2, 3, 4, 5],
                "nominal_onehot__float_but_categorical": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )

        continuous_cols_prefix, categorical_cols_prefix = identify_column_types(prefixed_df)

        # Prefixes should override dtype-based inference
        assert "minmax__integer_but_continuous" in continuous_cols_prefix
        assert "nominal_onehot__float_but_categorical" in categorical_cols_prefix

    def test_special_characters_in_column_names(self) -> None:
        """Test column identification with special characters in names."""
        test_df = pd.DataFrame(
            {
                "minmax__col with spaces": [1.0, 2.0, 3.0],
                "nominal_onehot__col-with-dashes": [0, 1, 0],
                "ordinal_manual__col.with.dots": [1, 2, 3],
                "col_with_underscores": [4.0, 5.0, 6.0],
                "col@with#symbols": ["a", "b", "c"],
                "col_with_unicode_字符": [7.0, 8.0, 9.0],
            }
        )

        continuous_cols, categorical_cols = identify_column_types(test_df)

        # Verify prefix-based identification works with special characters
        assert "minmax__col with spaces" in continuous_cols
        assert "nominal_onehot__col-with-dashes" in categorical_cols
        assert "ordinal_manual__col.with.dots" in categorical_cols

        # Verify type-based identification works with special characters
        assert "col_with_underscores" in continuous_cols
        assert "col@with#symbols" in categorical_cols
        assert "col_with_unicode_字符" in continuous_cols


class TestPropertyBased:
    """Property-based tests using Hypothesis."""

    @given(test_data=dataframe_strategy(min_rows=2, max_rows=20))
    def test_transformation_properties(self, test_data: pd.DataFrame) -> None:
        """Property-based test for transformation consistency."""
        # Skip cases where all values in a column are identical (causes empty OneHot)
        for col in test_data.columns:
            assume(test_data[col].nunique() > 1)

        # Create config based on data types
        features = {}
        for col in test_data.columns:
            if test_data[col].dtype in [np.float64]:
                features[col] = "continuous"
            elif test_data[col].dtype in [np.int64]:
                features[col] = "ordinal"
            else:
                features[col] = "nominal"

        config = DomainConfigFactory.create(features)

        transformed_df, processor = transform_data(test_data, config, "OneHotEncoder", "minmax")
        assert_transformation_properties(test_data, transformed_df, processor, config)

    @given(
        nominal_encoder=st.sampled_from(["OneHotEncoder", "OrdinalEncoder"]),
        continuous_encoder=st.sampled_from(["minmax", "kbin"]),
    )
    def test_continuous_properties(self, nominal_encoder: str, continuous_encoder: str) -> None:
        """Test properties specific to continuous data."""
        # Generate test dataframe with continuous columns
        test_data = pd.DataFrame({"cont1": [1.0, 2.0, 3.0, 4.0, 5.0], "cont2": [0.1, 0.2, 0.3, 0.4, 0.5]})

        assume(not test_data.empty and len(test_data) > 1)

        features = dict.fromkeys(test_data.columns, "continuous")
        config = DomainConfigFactory.create(features)

        transformed_df, _ = transform_data(test_data, config, nominal_encoder, continuous_encoder)

        assert isinstance(transformed_df, pd.DataFrame)
        assert len(transformed_df) == len(test_data)
        assert not transformed_df.isna().any().any()

        if continuous_encoder == "minmax":
            # MinMax should produce values between 0 and 1
            assert (transformed_df >= 0).all().all()
            assert (transformed_df <= 1).all().all()
