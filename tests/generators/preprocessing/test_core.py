import json
import logging

from typing import Any

import cattrs
import numpy as np
import pandas as pd
import pytest

from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, range_indexes
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OrdinalEncoder

from privacypark.datatypes import DomainConfig, NominalEncoderType
from privacypark.datatypes.encoders import ContinuousEncoderType
from privacypark.generators.columns import PREFIX_KINDS, Prefixes, identify_column_types
from privacypark.generators.preprocessing import (
    domain_rows,
    domain_summary,
    get_bounds_from_preprocessor,
    get_domain_from_preprocessor,
    inverse_transform_data,
    make_preprocessor_from_domain_config,
    transform_data,
)

from tests.generators.preprocessing.factories import DataFrameFactory, DomainConfigFactory, encode


# ---- Helper Functions ----


def assert_transformation_properties(
    original_df: pd.DataFrame, transformed_df: pd.DataFrame, processor: Any, config: DomainConfig
) -> None:
    """Assert common transformation properties."""
    assert isinstance(transformed_df, pd.DataFrame)
    assert len(transformed_df) == len(original_df)
    assert not transformed_df.empty

    recovered_df = inverse_transform_data(transformed_df, processor)
    assert isinstance(recovered_df, pd.DataFrame)
    assert len(recovered_df) == len(original_df)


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
@pytest.fixture(params=["OrdinalEncoder", "passthrough"])
def nominal_encoder(request: Any) -> str:
    return request.param


@pytest.fixture(params=["minmax", "kbin", "passthrough"])
def continuous_encoder(request: Any) -> str:
    """Fixture for continuous encoders."""
    return request.param


@pytest.fixture(
    params=[
        ({"col1": "continuous"}, MinMaxScaler),
        ({"col1": "nominal"}, OrdinalEncoder),
    ]
)
def single_feature_case(request: Any) -> tuple[dict[str, str], type]:
    return request.param


# ---- Tests ----


class TestPreprocessorCreation:
    def test_single_feature_preprocessor(
        self, single_feature_case: tuple[dict[str, str], type], nominal_encoder: NominalEncoderType
    ) -> None:
        features, expected_type = single_feature_case

        if features.get("col1") == "nominal" and nominal_encoder == "passthrough":
            expected_type = FunctionTransformer

        config = DomainConfigFactory.create(features)
        preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder, "minmax")
        assert_encoder_type(preprocessor, expected_type)

    @pytest.mark.parametrize("n_features", [2, 5, 10])
    def test_mixed_features_preprocessor(self, nominal_encoder: NominalEncoderType, n_features: int) -> None:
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


class TestDataTransformation:
    """Tests for data transformation and inverse transformation."""

    @pytest.mark.parametrize(
        "feature_combo",
        [
            {"continuous": "continuous"},
            {"nominal": "nominal"},
            {"mixed1": "continuous", "mixed2": "nominal"},
        ],
    )
    def test_transformation_pipeline(
        self,
        feature_combo: dict[str, str],
        nominal_encoder: NominalEncoderType,
        continuous_encoder: ContinuousEncoderType,
    ) -> None:
        config = DomainConfigFactory.create(feature_combo)
        test_data = DataFrameFactory.create(feature_combo, n_rows=10)

        transformed_df, processor = encode(test_data, config, nominal_encoder, continuous_encoder)
        assert_transformation_properties(test_data, transformed_df, processor, config)

    @pytest.mark.parametrize("n_categories", [2, 10, 50])
    def test_nominal_category_counts(self, n_categories: int, nominal_encoder: NominalEncoderType) -> None:
        rng = np.random.default_rng(42)

        categories = [f"cat_{i}" for i in range(n_categories)]
        test_data = pd.DataFrame({"nominal": rng.choice(categories, 20)})
        config = DomainConfigFactory.create({"nominal": "nominal"})

        transformed_df, processor = encode(test_data, config, nominal_encoder, "minmax")
        assert_transformation_properties(test_data, transformed_df, processor, config)

    def test_ordinal_manual_categories(self) -> None:
        config = DomainConfigFactory.ordinal()
        test_data = pd.DataFrame({"size": ["small", "medium", "large"], "quality": ["high", "premium", "medium"]})

        transformed_df, processor = encode(test_data, config, "OrdinalEncoder", "minmax")

        assert_transformation_properties(test_data, transformed_df, processor, config)

    def test_ordinal_defaults_and_unknown_values(self) -> None:
        data = pd.DataFrame({"manual": ["low", "other"], "automatic": ["a", "b"]})
        config = DomainConfig.from_dict(
            {
                "features": {"manual": "ordinal", "automatic": "ordinal"},
                "features_categories": {"manual": ["low", "high"]},
                "preprocessing": {"missing_ordinal_categories_in_data": "ignore"},
            }
        )

        transformed, _ = encode(data, config, "OrdinalEncoder", "minmax")

        assert transformed.shape == data.shape
        assert -1 in transformed.to_numpy()

    def test_missing_nominal_labels_round_trip(self) -> None:
        data = pd.DataFrame({"cat": ["a", np.nan, "b", "a"]})
        config = DomainConfigFactory.create({"cat": "nominal"})

        transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")
        codes = transformed.iloc[:, 0].tolist()
        assert codes[1] == -1
        assert all(code >= 0 for i, code in enumerate(codes) if i != 1)

        recovered = inverse_transform_data(transformed, processor)
        assert recovered["cat"].isna().tolist() == [False, True, False, False]
        assert recovered["cat"][[0, 2, 3]].tolist() == ["a", "b", "a"]

    def test_unknown_ordinal_category_warns_and_decodes_to_nan(self, caplog: pytest.LogCaptureFixture) -> None:
        config = DomainConfig.from_dict(
            {
                "features": {"size": "ordinal"},
                "features_categories": {"size": ["small", "medium", "large"]},
                "preprocessing": {"missing_ordinal_categories_in_data": "warn"},
            }
        )
        data = pd.DataFrame({"size": ["small", "huge", "large"]})

        with caplog.at_level(logging.WARNING, logger="privacypark.datatypes.domain"):
            transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")
        assert any("Not declared in the configuration: ['huge']" in record.message for record in caplog.records)
        assert transformed.iloc[:, 0].tolist() == [0, -1, 2]

        recovered = inverse_transform_data(transformed, processor)
        assert recovered["size"].tolist()[0] == "small"
        assert pd.isna(recovered["size"].iloc[1])
        assert recovered["size"].iloc[2] == "large"

    def test_declared_categories_absent_from_data(self) -> None:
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

        train_data = pd.DataFrame({"category": ["alpha", "beta", "alpha", "beta"]})

        transformed_df, processor = encode(train_data, config, "OrdinalEncoder", "minmax")
        assert_transformation_properties(train_data, transformed_df, processor, config)

        test_data = pd.DataFrame({"category": ["alpha", "gamma", "delta"]})
        test_transformed = processor.transform(test_data)
        assert isinstance(test_transformed, pd.DataFrame | np.ndarray)

    def test_continuous_and_ordinal_encoders_return_numbers(self) -> None:
        continuous_data = pd.DataFrame({"continuous": [1.0, 2.0, 3.0, 4.0, 5.0]})
        config = DomainConfigFactory.create({"continuous": "continuous"})

        transformed_df, _ = encode(continuous_data, config, "OrdinalEncoder", "minmax")

        assert all(pd.api.types.is_numeric_dtype(transformed_df[col]) for col in transformed_df.columns)

        ordinal_data = pd.DataFrame({"ordinal": ["small", "medium", "large", "small", "medium"]})
        config_ord = DomainConfig.from_dict(
            {
                "features": {"ordinal": "ordinal"},
                "features_categories": {"ordinal": ["small", "medium", "large"]},
            }
        )

        transformed_ord, _ = encode(ordinal_data, config_ord, "OrdinalEncoder", "minmax")

        assert all(pd.api.types.is_numeric_dtype(transformed_ord[col]) for col in transformed_ord.columns)

    def test_decoding_rejects_wrong_columns(self) -> None:
        test_data = pd.DataFrame({"cont": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]})
        config = DomainConfigFactory.create({"cont": "continuous", "cat": "nominal"})
        transformed_df, processor = encode(test_data, config, "OrdinalEncoder", "minmax")

        # Wrong column names
        wrong_columns_df = pd.DataFrame({"wrong_col": [1, 2, 3]})
        with pytest.raises(ValueError, match="do not match the fitted encoder output"):
            inverse_transform_data(wrong_columns_df, processor)

        # Missing a column
        if len(transformed_df.columns) > 1:
            partial_df = transformed_df.iloc[:, :-1]
            with pytest.raises(ValueError, match="do not match the fitted encoder output"):
                inverse_transform_data(partial_df, processor)

    def test_continuous_columns_reject_non_numeric_values(self) -> None:
        test_data = pd.DataFrame({"cont": [1.0, 2.0, 3.0], "amount": ["1.5", "twelve", "3"]})
        config = DomainConfigFactory.create({"cont": "continuous", "amount": "continuous"})

        with pytest.raises(ValueError, match="twelve"):
            encode(test_data, config, "OrdinalEncoder", "minmax")

    def test_numeric_text_encodes_as_continuous(self) -> None:
        test_data = pd.DataFrame({"amount": ["1.5", "2", "3"]})
        config = DomainConfigFactory.create({"amount": "continuous"})

        encoded, _ = encode(test_data, config, "OrdinalEncoder", "minmax")

        assert encoded.shape == (3, 1)

    def test_missing_continuous_values_are_allowed(self) -> None:
        test_data = pd.DataFrame({"amount": [1.5, np.nan, 3.0]})
        config = DomainConfigFactory.create({"amount": "continuous"})

        encoded, _ = encode(test_data, config, "OrdinalEncoder", "minmax")

        assert encoded.shape == (3, 1)

    def test_decoding_empty_data_keeps_columns(self) -> None:
        test_data = pd.DataFrame({"cont": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]})
        config = DomainConfigFactory.create({"cont": "continuous", "cat": "nominal"})
        transformed_df, processor = encode(test_data, config, "OrdinalEncoder", "minmax")

        restored = inverse_transform_data(transformed_df.iloc[:0], processor)

        assert restored.empty
        assert list(restored.columns) == list(test_data.columns)

    def test_reordered_encoded_columns_are_rejected(self) -> None:
        test_data = pd.DataFrame({"cont": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]})
        config = DomainConfigFactory.create({"cont": "continuous", "cat": "nominal"})
        transformed_df, processor = encode(test_data, config, "OrdinalEncoder", "minmax")

        reordered = transformed_df[transformed_df.columns[::-1]]
        with pytest.raises(ValueError, match="do not match the fitted encoder output"):
            inverse_transform_data(reordered, processor)

    def test_kbin_bounds_and_inverse_use_each_columns_bin_count(self) -> None:
        data = pd.DataFrame({"varied": [0.0, 1.0, 2.0, 3.0], "binary": [0.0, 1.0, 0.0, 1.0]})
        processor = ColumnTransformer(
            [("kbin", KBinsDiscretizer(n_bins=[4, 2], encode="ordinal", strategy="uniform"), list(data.columns))]
        ).set_output(transform="pandas")
        transformed = processor.fit_transform(data)

        bounds = get_bounds_from_preprocessor(transformed, processor)
        assert bounds["kbin__varied"]["categories"] == [0, 1, 2, 3]
        assert bounds["kbin__binary"]["categories"] == [0, 1]

        generated = transformed.copy()
        generated.iloc[0] = [99, 99]
        generated.iloc[1] = [-99, -99]
        recovered = inverse_transform_data(generated, processor)
        transformer = processor.named_transformers_["kbin"]
        expected = transformer.inverse_transform([[3, 1], [0, 0]])
        assert recovered.iloc[:2].to_numpy().tolist() == expected.tolist()

    def test_kbin_constant_column_round_trips(self) -> None:
        data = pd.DataFrame({"constant": [2.0, 2.0, 2.0]})
        config = DomainConfigFactory.create({"constant": "continuous"})

        with pytest.warns(UserWarning, match="constant"):
            transformed, processor = encode(data, config, "passthrough", "kbin")

        recovered = inverse_transform_data(transformed, processor)
        pd.testing.assert_frame_equal(recovered, data)

    def test_minmax_preserves_constants_and_missing_values(self) -> None:
        data = pd.DataFrame({"constant": [4.0, 4.0]})
        config = DomainConfigFactory.create({"constant": "continuous"})
        _, processor = encode(data, config, "OrdinalEncoder", "minmax")
        generated = pd.DataFrame({"minmax__constant": [0.0, 0.5, 1.0, np.nan]})

        recovered = inverse_transform_data(generated, processor)

        np.testing.assert_array_equal(recovered["constant"], [4.0, 4.0, 4.0, np.nan])

    def test_minmax_records_share_clamped_values(self) -> None:
        data = pd.DataFrame({"x": [0.0, 10.0], "y": [5.0, 5.0]})
        _, processor = encode(
            data, DomainConfigFactory.create({"x": "continuous", "y": "continuous"}), "OrdinalEncoder", "minmax"
        )
        generated = pd.DataFrame({"minmax__x": [-0.5, 0.5, 1.5, np.nan], "minmax__y": [0.0, 0.2, 1.0, 0.3]})
        metadata: dict[str, Any] = {}

        recovered = inverse_transform_data(generated, processor, metadata=metadata)

        np.testing.assert_array_equal(recovered["x"], [0.0, 5.0, 10.0, np.nan])
        np.testing.assert_array_equal(recovered["y"], [5.0, 5.0, 5.0, 5.0])
        assert metadata["minmax_clamped_share"] == {"x": 2 / 3, "y": 3 / 4}

    @pytest.mark.parametrize(
        ("label", "values"),
        [
            ("subnormal", [-4.94065645841247e-324, 0.0]),
            ("adjacent doubles", [1.0, 1.0000000000000002]),
        ],
    )
    def test_kbin_uses_one_bin_for_near_equal_values(self, label: str, values: list[float]) -> None:
        data = pd.DataFrame({label: values})
        config = DomainConfigFactory.create({label: "continuous"})

        transformed, processor = encode(data, config, "passthrough", "kbin")
        reencoded = processor.transform(inverse_transform_data(transformed, processor))

        assert transformed.to_numpy().ravel().tolist() == [0.0, 0.0]
        pd.testing.assert_frame_equal(reencoded, transformed, check_dtype=False)

    def test_kbin_keeps_distinct_bins_in_small_ranges(self) -> None:
        data = pd.DataFrame({"narrow": [1.0, 1.0 + 1e-13]})
        config = DomainConfigFactory.create({"narrow": "continuous"})

        _, processor = encode(data, config, "passthrough", "kbin")

        assert processor.named_transformers_["kbin"].n_bins_.tolist() == [32]

    def test_kbin_decoding_spreads_values_within_bins(self) -> None:
        rng = np.random.default_rng(0)
        data = pd.DataFrame({"income": np.round(rng.lognormal(10, 1, 5_000))})
        config = DomainConfigFactory.create({"income": "continuous"})

        transformed, processor = encode(data, config, "passthrough", "kbin", seed=1)
        recovered = inverse_transform_data(transformed, processor)

        pd.testing.assert_frame_equal(processor.transform(recovered), transformed)
        assert recovered["income"].nunique() > 1_000
        pd.testing.assert_frame_equal(inverse_transform_data(transformed, processor), recovered)

    def test_ordinal_bounds_span_category_codes(self) -> None:
        data = pd.DataFrame({"cat": ["a", "b", "c"]})
        config = DomainConfigFactory.create({"cat": "nominal"})
        transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")

        bounds = get_bounds_from_preprocessor(transformed, processor)

        assert list(bounds.values()) == [{"categories": [0, 1, 2]}]

    def test_ordinal_bounds_reject_missing_codes(self) -> None:
        data = pd.DataFrame({"cat": ["a", np.nan, "b"]})
        config = DomainConfigFactory.create({"cat": "nominal"})
        transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")

        with pytest.raises(ValueError, match="impute or drop"):
            get_bounds_from_preprocessor(transformed, processor)

    def test_bounds_that_allow_missing_values_still_check_ranges(self) -> None:
        data = pd.DataFrame({"value": [10.0, np.nan, 30.0], "cat": ["a", np.nan, "b"]})
        config = DomainConfigFactory.create({"value": "continuous", "cat": "nominal"})
        transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")
        out_of_range = transformed.assign(minmax__value=[0.5, np.nan, 2.0])

        bounds = get_bounds_from_preprocessor(transformed, processor, allow_missing=True)

        assert bounds == {
            "minmax__value": {"min": 0.0, "max": 1.0},
            "nominal_as_ordinal_auto__cat": {"categories": [0, 1]},
        }
        with pytest.raises(ValueError, match=r"values \[2.0\] outside its bounds"):
            get_bounds_from_preprocessor(out_of_range, processor, allow_missing=True)

    def test_dpart_bounds_match_the_encoded_dataframe(self) -> None:
        data = pd.DataFrame({"value": [10.0, 20.0, 30.0], "cat": ["b", "a", "c"]})
        config = DomainConfigFactory.create({"value": "continuous", "cat": "nominal"})
        transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")

        bounds = get_bounds_from_preprocessor(transformed, processor)

        assert bounds == {
            "minmax__value": {"min": 0.0, "max": 1.0},
            "nominal_as_ordinal_auto__cat": {"categories": [0, 1, 2]},
        }

    def test_dpart_bounds_read_columns_by_name_not_by_position(self) -> None:
        data = pd.DataFrame({"value": [10.0, 20.0], "cat": ["a", "b"]})
        config = DomainConfigFactory.create({"value": "continuous", "cat": "nominal"})
        transformed, processor = encode(data, config, "OrdinalEncoder", "minmax")

        reordered = get_bounds_from_preprocessor(transformed[transformed.columns[::-1]], processor)

        assert reordered == get_bounds_from_preprocessor(transformed, processor)

    def test_dpart_bounds_use_fitted_passthrough_values(self) -> None:
        data = pd.DataFrame({"value": [5.0, 5.0], "flag": [True, False], "cat": ["b", "a"]})
        config = DomainConfigFactory.create({"value": "continuous", "flag": "nominal", "cat": "nominal"})
        transformed, processor = encode(data, config, "passthrough", "passthrough")

        bounds = get_bounds_from_preprocessor(transformed, processor)

        assert bounds == {
            "passthrough_extra__value": {"min": 5.0, "max": 5.0},
            "passthrough__flag": {"categories": ["False", "True"]},
            "passthrough__cat": {"categories": ["a", "b"]},
        }

    def test_dpart_bounds_use_the_minmax_transformers_feature_range(self) -> None:
        data = pd.DataFrame({"value": [10.0, 20.0, 30.0]})
        processor = ColumnTransformer([("scaled", MinMaxScaler(feature_range=(-2, 3)), ["value"])]).set_output(
            transform="pandas"
        )
        transformed = processor.fit_transform(data)

        assert get_bounds_from_preprocessor(transformed, processor) == {"scaled__value": {"min": -2.0, "max": 3.0}}

    @pytest.mark.parametrize(
        ("feature_type", "continuous_encoder", "expected"),
        [
            ("nominal", "minmax", {"categories": [0, 1, 2]}),
            ("continuous", "kbin", {"categories": list(range(32))}),
            ("continuous", "minmax", {"min": 0.0, "max": 1.0}),
        ],
    )
    def test_sample_constants_keep_full_bounds(
        self, feature_type: str, continuous_encoder: ContinuousEncoderType, expected: dict
    ) -> None:
        full = pd.DataFrame({"value": [1.0, 5.0, 9.0]})
        config = DomainConfigFactory.create({"value": feature_type})
        sample = pd.DataFrame({"value": [5.0, 5.0]})

        transformed, processor = transform_data(
            sample, config, "OrdinalEncoder", continuous_encoder, fit_on=domain_rows(domain_summary(full, config))
        )

        assert list(get_bounds_from_preprocessor(transformed, processor).values()) == [expected]

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_dpart_bounds_reject_values_dpart_cannot_fit(self, invalid: float) -> None:
        data = pd.DataFrame({"value": [0.0, 1.0]})
        processor = ColumnTransformer([("scaled", MinMaxScaler(), ["value"])]).set_output(transform="pandas")
        transformed = processor.fit_transform(data)
        transformed.iloc[0, 0] = invalid

        with pytest.raises(ValueError, match=r"missing values|non-finite values"):
            get_bounds_from_preprocessor(transformed, processor)

    @pytest.mark.parametrize("n_columns", [50, 100])
    def test_very_wide_datasets(self, n_columns: int) -> None:
        feature_types = {}
        for i in range(n_columns):
            if i % 2 == 0:
                feature_types[f"cont_{i}"] = "continuous"
            elif i % 2 == 1:
                feature_types[f"cat_{i}"] = "nominal"

        test_data = DataFrameFactory.create(feature_types, n_rows=20)
        config = DomainConfigFactory.create(feature_types)

        # Should handle wide datasets without memory issues
        transformed_df, _ = encode(test_data, config, "OrdinalEncoder", "minmax")

        assert isinstance(transformed_df, pd.DataFrame)
        assert len(transformed_df) == len(test_data)
        assert not transformed_df.empty


class TestColumnIdentification:
    def test_every_prefix_has_one_kind(self) -> None:
        assert set(PREFIX_KINDS) == set(Prefixes)

    def test_prefix_based_identification(self) -> None:
        test_df = DataFrameFactory.with_prefixes()
        continuous_cols, categorical_cols = identify_column_types(test_df)

        # Verify prefix-based identification
        assert "minmax__numeric" in continuous_cols
        assert "nominal_as_ordinal_auto__cat1" in categorical_cols
        assert "ordinal_manual__cat2" in categorical_cols

        # Verify type-based identification
        assert "no_prefix_float" in continuous_cols
        assert "no_prefix_int" in categorical_cols
        assert "no_prefix_str" in categorical_cols

    @pytest.mark.parametrize(
        ("prefixes", "expected_type"),
        [
            ([prefix.value for prefix, kind in PREFIX_KINDS.items() if kind == "continuous"], "continuous"),
            ([prefix.value for prefix, kind in PREFIX_KINDS.items() if kind == "categorical"], "categorical"),
            (["minmax__"], "continuous"),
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
                "nominal_as_ordinal_auto__float_but_categorical": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )

        continuous_cols_prefix, categorical_cols_prefix = identify_column_types(prefixed_df)

        # Prefixes should override dtype-based inference
        assert "minmax__integer_but_continuous" in continuous_cols_prefix
        assert "nominal_as_ordinal_auto__float_but_categorical" in categorical_cols_prefix

    def test_special_characters_in_column_names(self) -> None:
        test_df = pd.DataFrame(
            {
                "minmax__col with spaces": [1.0, 2.0, 3.0],
                "nominal_as_ordinal_auto__col-with-dashes": [0, 1, 0],
                "ordinal_manual__col.with.dots": [1, 2, 3],
                "col_with_underscores": [4.0, 5.0, 6.0],
                "col@with#symbols": ["a", "b", "c"],
                "col_with_unicode_字符": [7.0, 8.0, 9.0],
            }
        )

        continuous_cols, categorical_cols = identify_column_types(test_df)

        # Verify prefix-based identification works with special characters
        assert "minmax__col with spaces" in continuous_cols
        assert "nominal_as_ordinal_auto__col-with-dashes" in categorical_cols
        assert "ordinal_manual__col.with.dots" in categorical_cols

        # Verify type-based identification works with special characters
        assert "col_with_underscores" in continuous_cols
        assert "col@with#symbols" in categorical_cols
        assert "col_with_unicode_字符" in continuous_cols


class TestPropertyBased:
    """Property-based tests using Hypothesis."""

    @given(test_data=dataframe_strategy(min_rows=2, max_rows=20, feature_types=["continuous", "nominal"]))
    def test_transformation_properties(self, test_data: pd.DataFrame) -> None:
        features = {}
        for col in test_data.columns:
            if test_data[col].dtype in [np.float64]:
                features[col] = "continuous"
            else:
                features[col] = "nominal"

        config = DomainConfigFactory.create(features)

        transformed_df, processor = encode(test_data, config, "OrdinalEncoder", "minmax")
        assert_transformation_properties(test_data, transformed_df, processor, config)

    @pytest.mark.parametrize("nominal_encoder", ["OrdinalEncoder", "passthrough"])
    @pytest.mark.parametrize("continuous_encoder", ["minmax", "kbin", "passthrough"])
    @settings(max_examples=20, deadline=None)
    @given(test_data=dataframe_strategy(min_rows=2, max_rows=20, feature_types=["continuous", "nominal"]))
    def test_encoder_pairs_round_trip(
        self,
        test_data: pd.DataFrame,
        nominal_encoder: NominalEncoderType,
        continuous_encoder: ContinuousEncoderType,
    ) -> None:
        feature_types = {
            column: "continuous" if pd.api.types.is_float_dtype(test_data[column]) else "nominal"
            for column in test_data
        }
        config = DomainConfigFactory.create(feature_types)

        transformed, processor = encode(test_data, config, nominal_encoder, continuous_encoder)
        recovered = inverse_transform_data(transformed, processor)
        reencoded = processor.transform(recovered)

        pd.testing.assert_frame_equal(reencoded, transformed, check_dtype=False)
        for feature_column, feature_type in feature_types.items():
            if feature_type == "nominal":
                assert recovered[feature_column].tolist() == test_data[feature_column].tolist()
            elif continuous_encoder != "kbin":
                np.testing.assert_allclose(recovered[feature_column], test_data[feature_column], rtol=1e-12, atol=1e-12)

    @given(
        nominal_encoder=st.sampled_from(["OrdinalEncoder", "passthrough"]),
        continuous_encoder=st.sampled_from(["minmax", "kbin"]),
    )
    def test_continuous_properties(self, nominal_encoder: str, continuous_encoder: str) -> None:
        test_data = pd.DataFrame({"cont1": [1.0, 2.0, 3.0, 4.0, 5.0], "cont2": [0.1, 0.2, 0.3, 0.4, 0.5]})

        assume(not test_data.empty and len(test_data) > 1)

        features = dict.fromkeys(test_data.columns, "continuous")
        config = DomainConfigFactory.create(features)

        transformed_df, _ = encode(test_data, config, nominal_encoder, continuous_encoder)

        assert isinstance(transformed_df, pd.DataFrame)
        assert len(transformed_df) == len(test_data)
        assert not transformed_df.isna().any().any()

        if continuous_encoder == "minmax":
            # MinMax should produce values between 0 and 1
            assert (transformed_df >= 0).all().all()
            assert (transformed_df <= 1).all().all()


class TestDomainConfigValidation:
    @pytest.mark.parametrize("bins", [-1, 0, 1])
    def test_a_bin_count_below_two_is_rejected(self, bins: int) -> None:
        with pytest.raises(ValueError, match="continuous_binning' must be at least 2"):
            DomainConfig.from_dict({"features": {"a": "continuous"}, "preprocessing": {"continuous_binning": bins}})

    def test_two_bins_is_accepted(self) -> None:
        config = DomainConfig.from_dict({"features": {"a": "continuous"}, "preprocessing": {"continuous_binning": 2}})
        assert config.preprocessing.continuous_binning == 2

    def test_repeated_categories_are_rejected_and_name_the_feature(self) -> None:
        with pytest.raises(ValueError, match="categories for feature 'size' repeat"):
            DomainConfig.from_dict(
                {"features": {"size": "ordinal"}, "features_categories": {"size": ["small", "small", "big"]}}
            )

    def test_an_empty_category_list_counts_as_no_ordering(self) -> None:
        with pytest.raises(ValueError, match="Missing category ordering"):
            DomainConfig.from_dict(
                {
                    "features": {"size": "ordinal"},
                    "features_categories": {"size": []},
                    "preprocessing": {"missing_ordinal_categories": "error"},
                }
            )

    @pytest.mark.parametrize(("action", "warns"), [(None, True), ("ignore", False)])
    def test_an_ordinal_without_an_order_warns_by_default(self, action, warns, caplog) -> None:
        domain: dict = {"features": {"severity": "ordinal"}}
        if action:
            domain["preprocessing"] = {"missing_ordinal_categories": action}

        with caplog.at_level(logging.WARNING):
            DomainConfig.from_dict(domain)

        assert ("Missing category ordering" in caplog.text) is warns

    def test_an_ordinal_without_an_order_can_be_made_an_error(self) -> None:
        with pytest.raises(ValueError, match="Missing category ordering"):
            DomainConfig.from_dict(
                {"features": {"severity": "ordinal"}, "preprocessing": {"missing_ordinal_categories": "error"}}
            )


class TestCategoryMismatch:
    @staticmethod
    def _domain(action: str = "error") -> DomainConfig:
        return DomainConfig.from_dict(
            {
                "features": {"severity": "ordinal"},
                "features_categories": {"severity": ["mild", "moderate", "severe", "critical"]},
                "preprocessing": {"missing_ordinal_categories_in_data": action},
            }
        )

    def test_an_undeclared_value_fails_and_says_to_add_it(self) -> None:
        with pytest.raises(ValueError, match="Not declared") as caught:
            self._domain().validate_dataset(pd.DataFrame({"severity": ["mild", "fatal"]}))

        message = str(caught.value)
        assert "Not declared in the configuration: ['fatal']" in message
        assert "add them to 'features_categories'" in message
        assert "Declared but absent from this data" in message  # both directions in one report

    def test_a_declared_category_absent_from_a_sample_warns_rather_than_failing(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            self._domain().validate_dataset(pd.DataFrame({"severity": ["mild", "moderate"]}))

        assert "Declared but absent from this data: ['severe', 'critical']" in caplog.text
        assert "Not declared in the configuration" not in caplog.text

    def test_that_direction_can_still_be_silenced(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            self._domain(action="ignore").validate_dataset(pd.DataFrame({"severity": ["mild", "moderate"]}))

        assert not caplog.text


def test_domain_includes_absent_ordinal_categories() -> None:
    config = DomainConfig.from_dict(
        {"features": {"grade": "ordinal"}, "features_categories": {"grade": ["low", "mid", "high"]}}
    )
    sample = pd.DataFrame({"grade": ["low", "mid"]})  # "high" is declared but absent

    _, preprocessor = encode(sample, config, "OrdinalEncoder", "kbin")

    assert get_domain_from_preprocessor(preprocessor)["ordinal_manual__grade"] == 3


def test_domain_rejects_a_column_it_cannot_size() -> None:
    config = DomainConfig.from_dict({"features": {"score": "continuous"}})
    sample = pd.DataFrame({"score": [0.0, 5.0, 10.0]})

    _, preprocessor = encode(sample, config, "OrdinalEncoder", "minmax")

    with pytest.raises(ValueError, match="no discrete domain"):
        get_domain_from_preprocessor(preprocessor)
