from __future__ import annotations

import json
import logging

from typing import Any

import cattrs
import numpy as np
import pandas as pd
import pytest

from hypothesis import example, given, settings
from hypothesis import strategies as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OrdinalEncoder

from privacypark.datatypes import DomainConfig, NominalEncoderType
from privacypark.datatypes.encoders import ContinuousEncoderType
from privacypark.generators.columns import PREFIX_KINDS, Prefixes, identify_column_types
from privacypark.generators.preprocessing import (
    domain_summary,
    get_bounds_from_preprocessor,
    get_domain_from_preprocessor,
    inverse_transform_data,
    make_preprocessor_from_domain_config,
    transform_data,
)

from tests.generators.preprocessing.factories import DomainConfigFactory, encode, preprocessing_cases


class TestPreprocessorCreation:
    @pytest.mark.parametrize(
        ("feature", "nominal_encoder", "expected_type"),
        [
            ("continuous", "OrdinalEncoder", MinMaxScaler),
            ("continuous", "passthrough", MinMaxScaler),
            ("nominal", "OrdinalEncoder", OrdinalEncoder),
            ("nominal", "passthrough", FunctionTransformer),
        ],
    )
    def test_single_feature_preprocessor(
        self, feature: str, nominal_encoder: NominalEncoderType, expected_type: type
    ) -> None:
        config = DomainConfigFactory.create({"value": feature})
        preprocessor = make_preprocessor_from_domain_config(
            config, nominal_encoder, "minmax", summary=domain_summary(pd.DataFrame({"value": [0, 1]}), config)
        )

        assert len(preprocessor.transformers) == 1
        assert isinstance(preprocessor.transformers[0][1], expected_type)

    @pytest.mark.parametrize("invalid_config", [None, {"features": None}, {"features": {"col1": "invalid_type"}}])
    def test_invalid_configs(self, invalid_config: dict | None) -> None:
        if invalid_config is None:
            with pytest.raises((cattrs.errors.ClassValidationError, ValueError, TypeError)):
                DomainConfig.from_json_string(json.dumps(None))
        else:
            with pytest.raises((cattrs.errors.ClassValidationError, ValueError, TypeError)):
                DomainConfig.from_dict(invalid_config)


class TestDataTransformation:
    def test_ordinal_defaults_and_unknown_values(self) -> None:
        data = pd.DataFrame({"manual": ["low", "other"], "automatic": ["a", "b"]})
        config = DomainConfig.from_dict(
            {
                "features": {"manual": "ordinal", "automatic": "ordinal"},
                "features_categories": {"manual": ["low", "high"]},
                "preprocessing": {"ordinal": {"category_definition": "ignore", "unobserved_categories": "ignore"}},
            }
        )

        transformed, _ = encode(data, config, "OrdinalEncoder", "minmax")

        assert transformed.shape == data.shape
        assert -1 in transformed.to_numpy()

    def test_unknown_ordinal_category_warns_and_decodes_to_nan(self, caplog: pytest.LogCaptureFixture) -> None:
        config = DomainConfig.from_dict(
            {
                "features": {"size": "ordinal"},
                "features_categories": {"size": ["small", "medium", "large"]},
                "preprocessing": {"ordinal": {"category_definition": "warn"}},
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
                    "ordinal": {"unobserved_categories": "ignore"},
                },
            }
        )

        train_data = pd.DataFrame({"category": ["alpha", "beta", "alpha", "beta"]})

        transformed_df, processor = encode(train_data, config, "OrdinalEncoder", "minmax")
        pd.testing.assert_frame_equal(inverse_transform_data(transformed_df, processor), train_data, check_dtype=False)

        test_data = pd.DataFrame({"category": ["alpha", "gamma", "delta"]})
        test_transformed = processor.transform(test_data)
        assert isinstance(test_transformed, pd.DataFrame | np.ndarray)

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
            ("continuous", "kbin", {"categories": list(range(9))}),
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
            sample, config, "OrdinalEncoder", continuous_encoder, summary=domain_summary(full, config)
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
        data = pd.DataFrame({f"value_{i}": [0.0, 1.0] if i % 2 == 0 else ["a", "b"] for i in range(n_columns)})
        features = {column: "continuous" if i % 2 == 0 else "nominal" for i, column in enumerate(data)}
        config = DomainConfigFactory.create(features)

        encoded, processor = encode(data, config, "OrdinalEncoder", "minmax")

        pd.testing.assert_frame_equal(inverse_transform_data(encoded, processor), data, check_dtype=False)


class TestColumnIdentification:
    def test_every_prefix_has_one_kind(self) -> None:
        assert set(PREFIX_KINDS) == set(Prefixes)

    @pytest.mark.parametrize("dtype", ["float64", "Float64", "int64", "Int64", "bool", "boolean", "object", "string"])
    @given(suffix=st.text(max_size=40), values=st.lists(st.integers(0, 1), max_size=10))
    @example(suffix=" with spaces-.@#字符__é", values=[0, 1])
    def test_prefix_overrides_dtype(self, dtype: str, suffix: str, values: list[int]) -> None:
        prefixes = [
            "minmax",
            "ordinal_manual",
            "kbin",
            "nominal_as_ordinal_auto",
            "passthrough",
            "passthrough_extra",
            "ordinal_auto",
            "nominal_as_ordinal_manual",
        ]
        continuous = {"minmax", "kbin", "passthrough_extra"}
        frame = pd.DataFrame({f"{prefix}__{suffix}": pd.Series(values, dtype=dtype) for prefix in prefixes})

        assert identify_column_types(frame) == (
            [f"{prefix}__{suffix}" for prefix in prefixes if prefix in continuous],
            [f"{prefix}__{suffix}" for prefix in prefixes if prefix not in continuous],
        )

    @given(suffix=st.text(max_size=40), values=st.lists(st.integers(0, 1), max_size=10))
    @example(suffix=" with spaces-.@#字符__é", values=[])
    def test_unprefixed_columns_follow_dtype(self, suffix: str, values: list[int]) -> None:
        continuous = ["float64", "Float64"]
        categorical = ["int64", "Int64", "bool", "boolean", "object", "string"]
        frame = pd.DataFrame(
            {f"raw__{dtype}__{suffix}": pd.Series(values, dtype=dtype) for dtype in continuous + categorical}
        )

        assert identify_column_types(frame) == (
            [f"raw__{dtype}__{suffix}" for dtype in continuous],
            [f"raw__{dtype}__{suffix}" for dtype in categorical],
        )


class TestPropertyBased:
    @pytest.mark.parametrize("nominal_encoder", ["OrdinalEncoder", "passthrough"])
    @pytest.mark.parametrize("continuous_encoder", ["minmax", "kbin", "passthrough"])
    @settings(max_examples=30, deadline=None)
    @given(case=preprocessing_cases())
    @example(
        case=(
            pd.DataFrame(
                {
                    "value é": [-1e6, np.nan, 0.0, 1e6],
                    "constant": [7.0, 7.0, np.nan, 7.0],
                    "label__字符": ["001", "é", np.nan, "001"],
                    "size": ["small", np.nan, "large", "small"],
                    "flag": [True, False, np.nan, True],
                },
                index=pd.Index([4, 1, 8, 2], name="row"),
            ),
            DomainConfig.from_dict(
                {
                    "features": {
                        "size": "ordinal",
                        "flag": "nominal",
                        "constant": "continuous",
                        "label__字符": "nominal",
                        "value é": "continuous",
                    },
                    "features_categories": {"size": ["small", "medium", "large"]},
                    "preprocessing": {"ordinal": {"category_definition": "ignore", "unobserved_categories": "ignore"}},
                }
            ),
        )
    )
    @example(
        case=(
            pd.DataFrame({"label": [f"cat_{i}" for i in range(50)]}),
            DomainConfigFactory.create({"label": "nominal"}),
        )
    )
    @example(
        case=(
            pd.DataFrame({"label": ["same"] * 50}),
            DomainConfigFactory.create({"label": "nominal"}),
        )
    )
    @example(
        case=(
            pd.DataFrame({"value": [1.0], "label": ["x"]}),
            DomainConfigFactory.create({"value": "continuous", "label": "nominal"}),
        )
    )
    @example(
        case=(
            pd.DataFrame({"ordinary": [0.0, 1.0], "nullable": pd.Series([None, 2.0], dtype="Float64")}),
            DomainConfigFactory.create({"ordinary": "continuous", "nullable": "continuous"}),
        )
    )
    @example(
        case=(
            pd.DataFrame({"number": [0], "flag": [False]}),
            DomainConfigFactory.create({"number": "nominal", "flag": "nominal"}),
        )
    )
    def test_encoder_pairs_round_trip(
        self,
        case: tuple[pd.DataFrame, DomainConfig],
        nominal_encoder: NominalEncoderType,
        continuous_encoder: ContinuousEncoderType,
    ) -> None:
        test_data, config = case
        unchanged = test_data.copy(deep=True)
        transformed, processor = encode(test_data, config, nominal_encoder, continuous_encoder, seed=1)
        recovered = inverse_transform_data(transformed, processor)
        reencoded = processor.transform(recovered)

        assert transformed.shape == test_data.shape
        pd.testing.assert_index_equal(transformed.index, test_data.index)
        pd.testing.assert_frame_equal(recovered.isna(), test_data.isna())
        pd.testing.assert_frame_equal(test_data, unchanged)
        pd.testing.assert_frame_equal(reencoded.isna(), transformed.isna())
        for column in transformed:
            pd.testing.assert_series_equal(reencoded[column].dropna(), transformed[column].dropna(), check_dtype=False)
        for feature_column, feature_type in config.features.items():
            if feature_type != "continuous":
                pd.testing.assert_series_equal(
                    recovered[feature_column].dropna(), test_data[feature_column].dropna(), check_dtype=False
                )
            elif continuous_encoder != "kbin":
                expected = test_data[feature_column].to_numpy(dtype=float, na_value=np.nan)
                tolerance = 16 * np.finfo(float).eps * max(1.0, np.nanmax(np.abs(expected)))
                np.testing.assert_allclose(recovered[feature_column], expected, rtol=1e-12, atol=tolerance)
            else:
                observed = test_data[feature_column].dropna()
                decoded = recovered[feature_column].dropna()
                if domain_summary(test_data, config)[feature_column]["integer"]:
                    decoded = decoded.round()
                assert decoded.between(observed.min(), observed.max()).all()

    @pytest.mark.parametrize("nominal_encoder", ["OrdinalEncoder", "passthrough"])
    @pytest.mark.parametrize("continuous_encoder", ["minmax", "kbin", "passthrough"])
    @settings(max_examples=30, deadline=None)
    @given(case=preprocessing_cases())
    def test_encoded_values_follow_the_fitted_domain(
        self,
        case: tuple[pd.DataFrame, DomainConfig],
        nominal_encoder: NominalEncoderType,
        continuous_encoder: ContinuousEncoderType,
    ) -> None:
        data, config = case
        encoded, processor = encode(data, config, nominal_encoder, continuous_encoder, seed=1)

        for name, transformer, columns in processor.transformers_:
            for offset, column in enumerate(columns):
                values = encoded.iloc[:, processor.output_indices_[name]].iloc[:, offset]
                missing = data[column].isna()
                observed = values[~missing]
                if isinstance(transformer, OrdinalEncoder):
                    labels = config.features_categories.get(column, data[column].dropna().unique())
                    assert np.asarray(transformer.categories_[offset]).size == len(labels)
                    assert pd.api.types.is_numeric_dtype(values)
                    assert observed.between(0, len(labels) - 1).all()
                    assert (observed == np.floor(observed)).all()
                    assert (values[missing] == -1).all()
                else:
                    pd.testing.assert_series_equal(values.isna(), missing, check_names=False)
                    if isinstance(transformer, MinMaxScaler):
                        assert pd.api.types.is_numeric_dtype(values)
                        assert observed.between(-1e-12, 1 + 1e-12).all()
                    elif isinstance(transformer, KBinsDiscretizer):
                        assert pd.api.types.is_numeric_dtype(values)
                        assert observed.between(0, transformer.n_bins_[offset] - 1).all()
                        assert (observed == np.floor(observed)).all()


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
                    "preprocessing": {"ordinal": {"category_definition": "error"}},
                }
            )

    @pytest.mark.parametrize(("action", "warns"), [("warn", True), ("ignore", False)])
    def test_missing_order_can_fall_back_to_sorted_labels(self, action, warns, caplog) -> None:
        config = DomainConfig.from_dict({
            "features": {"severity": "ordinal"},
            "preprocessing": {"ordinal": {"category_definition": action}},
        })
        data = pd.DataFrame({"severity": ["z", "a"]})
        encoded, _ = encode(data, config, "OrdinalEncoder", "minmax")
        assert encoded.iloc[:, 0].tolist() == [1, 0]
        assert ("Missing category ordering" in caplog.text) is warns

    def test_missing_order_is_an_error_by_default(self) -> None:
        with pytest.raises(ValueError, match="Missing category ordering"):
            DomainConfig.from_dict({"features": {"severity": "ordinal"}})

    @pytest.mark.parametrize("declaration", [{}, {"x": []}])
    def test_missing_nominal_categories_are_inferred(self, declaration, caplog) -> None:
        config = DomainConfig.from_dict({"features": {"x": "nominal"}, "features_categories": declaration})
        frame = pd.DataFrame({"x": ["b", "a", None]})
        config.validate_dataset(frame)
        assert domain_summary(frame, config)["x"]["categories"] == ["b", "a"]
        assert not caplog.records


class TestCategoryMismatch:
    @pytest.mark.parametrize("preprocessing", [{}, {"nominal": {}}, {"nominal": {"unobserved_categories": "error"}}])
    def test_nominal_definition_warns_by_default(self, preprocessing, caplog) -> None:
        config = DomainConfig.from_dict({
            "features": {"x": "nominal"},
            "features_categories": {"x": ["a"]},
            "preprocessing": preprocessing,
        })
        config.validate_dataset(pd.DataFrame({"x": ["a", "b"]}))
        assert "Not declared in the configuration: ['b']" in caplog.text

    @pytest.mark.parametrize("feature", ["ordinal", "nominal"])
    @pytest.mark.parametrize("definition", ["error", "warn", "ignore"])
    @pytest.mark.parametrize("unobserved", ["error", "warn", "ignore"])
    def test_independent_actions(self, feature, definition, unobserved, caplog) -> None:
        config = DomainConfig.from_dict({
            "features": {"x": feature},
            "features_categories": {"x": ["poor", "fair", "good"]},
            "preprocessing": {feature: {"category_definition": definition, "unobserved_categories": unobserved}},
        })
        frame = pd.DataFrame({"x": ["poor", "good", "excellent", None]})
        error = ""
        if "error" in (definition, unobserved):
            with pytest.raises(ValueError) as caught:
                config.validate_dataset(frame)
            error = str(caught.value)
        else:
            config.validate_dataset(frame)
        for label, action in [("excellent", definition), ("fair", unobserved)]:
            assert (label in error) is (action == "error")
            assert (label in caplog.text) is (action == "warn")

    def test_settings_apply_only_to_the_selected_feature_type(self, caplog) -> None:
        config = DomainConfig.from_dict({
            "features": {"rank": "ordinal", "label": "nominal"},
            "features_categories": {"rank": ["low", "high"], "label": ["a", "b"]},
            "preprocessing": {"nominal": {"category_definition": "ignore", "unobserved_categories": "ignore"}},
        })
        with pytest.raises(ValueError, match="ordinal feature 'rank'") as caught:
            config.validate_dataset(pd.DataFrame({"rank": ["low", "other"], "label": ["a", "c"]}))
        assert "nominal" not in str(caught.value)
        assert "ordinal feature 'rank'" in caplog.text
        assert "nominal" not in caplog.text

    @pytest.mark.parametrize("feature", ["ordinal", "nominal"])
    def test_defaults_for_an_unobserved_label_and_missing_value(self, feature, caplog) -> None:
        config = DomainConfig.from_dict(
            {"features": {"x": feature}, "features_categories": {"x": ["a", "b"]}}
        )
        config.validate_dataset(pd.DataFrame({"x": ["a", None]}))
        assert "Declared but absent from this data: ['b']" in caplog.text
        assert "Not declared in the configuration" not in caplog.text

    @pytest.mark.parametrize("key", ["missing_ordinal_categories", "missing_ordinal_categories_in_data"])
    def test_rejects_old_category_settings(self, key) -> None:
        with pytest.raises(ValueError, match=key):
            DomainConfig.from_dict({"features": {"x": "nominal"}, "preprocessing": {key: "warn"}})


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
