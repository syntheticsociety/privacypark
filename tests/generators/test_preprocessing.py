from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

from privacypark.datatypes.domain_config import DomainConfig, NominalEncoderType
from privacypark.generators.preprocessing import (
    inverse_transform_data,
    make_preprocessor_from_domain_config,
    transform_data,
)


# ---- Fixtures ----

# Note: The 'preprocessing' now does not include a nominal_encoder key.
@pytest.fixture
def base_config() -> DomainConfig:
    return DomainConfig.model_validate({
        "features": {},
        "preprocessing": {}  # Removed nominal_encoder option.
    })

@pytest.fixture(params=["OneHotEncoder", "OrdinalEncoder"])
def encoder_type(request):
    """Fixture to parametrize tests with different encoder types."""
    return request.param

# Domain config now does not contain a nominal_encoder value.
@pytest.fixture
def mixed_data_config(encoder_type: str) -> DomainConfig:
    return DomainConfig.model_validate({
        "features": {
            "continuous": "continuous",
            "ordinal": "ordinal",
            "nominal": "nominal",
            "continuous_with_nan": "continuous"
        },
        "preprocessing": {}  # No nominal_encoder here.
    })

@pytest.fixture
def mixed_data_df() -> pd.DataFrame:
    return pd.DataFrame({
        "continuous": [0.0, 0.5, 1.0, -1.0],
        "ordinal": [1, 2, 3, 4],
        "nominal": ["a", "b", "c", "d"],
        "continuous_with_nan": [0.1, np.nan, 0.3, 0.4]
    })

# ---- Test Cases ----

@pytest.mark.parametrize(
    ("feature_type", "nominal_encoder", "expected_transformer"),
    [
        ({"col1": "continuous"}, NominalEncoderType.OneHotEncoder, MinMaxScaler),
        ({"col1": "ordinal"}, NominalEncoderType.OneHotEncoder, OrdinalEncoder),
        ({"col1": "nominal"}, NominalEncoderType.OneHotEncoder, OneHotEncoder),
        ({"col1": "nominal"}, NominalEncoderType.OrdinalEncoder, OrdinalEncoder),
    ]
)
def test_single_feature_preprocessor(base_config, feature_type, nominal_encoder, expected_transformer):
    config = base_config.copy(update={"features": feature_type})
    preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder)
    transformer = next(t for t in preprocessor.transformers if t[1] != "passthrough")[1]
    assert isinstance(transformer, expected_transformer)

@pytest.mark.parametrize("nominal_encoder", [NominalEncoderType.OneHotEncoder, NominalEncoderType.OrdinalEncoder])
def test_mixed_features_preprocessor(mixed_data_config, mixed_data_df, nominal_encoder):
    """Test that the correct transformers are created for mixed feature types."""
    preprocessor = make_preprocessor_from_domain_config(mixed_data_config, nominal_encoder)
    preprocessor.fit(mixed_data_df)

    # Count transformers (excluding passthrough)
    active_transformers = [t for t in preprocessor.transformers_ if t[1] != "passthrough"]
    assert len(active_transformers) == 3

@pytest.mark.parametrize("invalid_config", [
    None,
    {"features": None},
    {"features": {"col1": "invalid_type"}},
])
def test_invalid_preprocessor_config(invalid_config):
    """Test that invalid configurations raise exceptions."""
    with pytest.raises((ValueError, KeyError, TypeError, AttributeError)):  # noqa: PT012
        conf = DomainConfig.model_validate(invalid_config) if isinstance(invalid_config, dict) else invalid_config
        make_preprocessor_from_domain_config(conf, "OneHotEncoder")

@pytest.mark.parametrize("nominal_encoder", ["OneHotEncoder", "OrdinalEncoder"])
def test_nominal_encoder_switching(base_config, nominal_encoder):
    """Test that the nominal encoder can be switched between OneHotEncoder and OrdinalEncoder."""
    config = base_config.model_copy(
        update={
            "features": {"col1": "nominal"},
            "preprocessing": {}  # No encoder option in the config.
        }
    )
    preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder)
    preprocessor.fit(pd.DataFrame({"col1": ["a", "b", "c"]}))
    transformer_tuple = next(t for t in preprocessor.transformers_ if t[1] != "passthrough")

    expected_transformer = OneHotEncoder if nominal_encoder == "OneHotEncoder" else OrdinalEncoder
    assert isinstance(transformer_tuple[1], expected_transformer)

@pytest.mark.parametrize("invalid_config", [
    {},
    {"features": None},
    {"features": {"col": "invalid_type"}},
])
def test_invalid_configs(invalid_config, mixed_data_df):
    """Test that invalid configurations raise exceptions."""
    with pytest.raises(ValueError, match="(Mismatched columns|must be provided as a dictionary|validation error)"):  # noqa: PT012
        conf = DomainConfig.model_validate(invalid_config) if isinstance(invalid_config, dict) else invalid_config
        # Use a default nominal encoder.
        transform_data(mixed_data_df, conf, "OneHotEncoder")

def test_dtype_preservation(mixed_data_config, mixed_data_df):
    """Test that the transformed dataframe has the correct data types."""
    # Use a default nominal encoder for this test.
    transformed_df, _ = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder")

    for col in transformed_df.columns:
        if col.startswith(("nominal", "ordinal")):
            assert transformed_df[col].dtype == int
        else:
            assert transformed_df[col].dtype == np.float64

@pytest.mark.parametrize("n_categories", [2, 10, 100])
def test_large_category_sets(n_categories, base_config):
    # Test memory efficiency with large category sets.
    categories_df = pd.DataFrame({
        "nominal": [f"cat_{i}" for i in range(n_categories)]
    })
    config = base_config.copy(update={"features": {"nominal": "nominal"}})

    transformed_df, _ = transform_data(categories_df, config, "OneHotEncoder")

    # Verify the transformation.
    assert isinstance(transformed_df, pd.DataFrame)
    # OneHotEncoder with drop="first" creates n_categories - 1 columns.
    assert transformed_df.shape[0] == categories_df.shape[0]
    assert transformed_df.shape[1] == n_categories - 1
    assert not transformed_df.isna().any().any()

@pytest.mark.parametrize(("test_input", "expected"), [
    (pd.DataFrame({"a": []}), "empty_df"),
    (pd.DataFrame({"a": [1.0], "b": ["x"]}), "mixed_types"),
])
def test_edge_cases(test_input, expected, base_config):
    """Test edge cases for the transformation function."""
    if expected == "empty_df":
        with pytest.raises(ValueError, match="The provided DataFrame is empty"):
            transform_data(test_input, base_config, "OneHotEncoder")
    elif expected == "mixed_types":
        config = base_config.copy(update={"features": {"a": "continuous", "b": "nominal"}})
        transformed_df, _ = transform_data(test_input, config, "OneHotEncoder")
        assert isinstance(transformed_df, pd.DataFrame)

def test_unknown_categories(mixed_data_config, mixed_data_df):
    """Test handling of unknown categories during transformation."""
    # Use default encoder.
    _, processor = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder")

    # Add new category.
    test_df = mixed_data_df.copy()
    test_df.loc[0, "nominal"] = "unknown_category"

    new_transformed_df = processor.transform(test_df)
    assert isinstance(new_transformed_df, pd.DataFrame)

def test_round_trip_transformation(mixed_data_config, mixed_data_df):
    """Test that the transformation and inverse transformation are consistent."""
    transformed_df, processor = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder")
    recovered_df = inverse_transform_data(transformed_df, processor)

    # Handle NaN comparisons.
    pd.testing.assert_frame_equal(
        recovered_df.fillna(-999),
        mixed_data_df.fillna(-999),
        check_dtype=False  # Types might differ due to transformation.
    )

@pytest.mark.parametrize("invalid_input", [
    None,
    "string",
    123,
    np.array([1, 2, 3])
])
def test_invalid_inverse_transform_inputs(invalid_input, mixed_data_config, mixed_data_df):
    """Test that invalid inputs to the inverse transformation raise exceptions."""
    _, processor = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder")
    with pytest.raises(TypeError):
        inverse_transform_data(invalid_input, processor)

# Property-based tests.
@given(st.data())
@pytest.mark.filterwarnings("ignore:DomainConfig")
def test_property_based_transformation(data):
    """Property-based test for the transformation function."""
    # Generate random dataframe with supported types.
    n_samples = data.draw(st.integers(min_value=1, max_value=10))
    continuous_data = data.draw(st.lists(st.floats(min_value=-1, max_value=1), min_size=n_samples, max_size=n_samples))
    ordinal_data = data.draw(st.lists(st.integers(min_value=0, max_value=5), min_size=n_samples, max_size=n_samples))
    nominal_data = data.draw(st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=n_samples, max_size=n_samples))
    df_dict = {
        "continuous": continuous_data,
        "ordinal": ordinal_data,
        "nominal": nominal_data
    }
    test_features_df = pd.DataFrame(df_dict)

    config = DomainConfig(
        features={
            "continuous": "continuous",
            "ordinal": "ordinal",
            "nominal": "nominal"
        },
        preprocessing={}
    )

    transformed_df, _ = transform_data(test_features_df, config, "OneHotEncoder")
    assert isinstance(transformed_df, pd.DataFrame)
    assert not transformed_df.empty


# ---- Ordinal Encoding Tests ----

# Remove nominal_encoder from the configuration.
@pytest.fixture
def ordinal_data_config() -> DomainConfig:
    """Config with ordinal columns that specify manual categories."""
    return DomainConfig.model_validate({
        "features": {
            "size": "ordinal",
            "quality": "ordinal",
        },
        "features_categories": {
            "size": ["small", "medium", "large"],
            "quality": ["low", "medium", "high", "premium"]
        },
        "preprocessing": {
            "missing_ordinal_categories": "ignore",
            "missing_ordinal_categories_in_data": "ignore"
        }
    })

@pytest.fixture
def ordinal_data_df() -> pd.DataFrame:
    """DataFrame with valid ordinal categories, including some unknowns."""
    return pd.DataFrame({
        "size": ["small", "medium", "unknown", "large"],
        "quality": ["low", "medium", "premium", "unknown"]
    })

def test_ordinal_manual_categories(ordinal_data_config, ordinal_data_df):
    """Test that manual categories are used correctly for ordinal columns."""
    transformed_df, _ = transform_data(ordinal_data_df, ordinal_data_config, "OrdinalEncoder")
    # Check that all ordinal columns have int dtype.
    assert all(transformed_df[col].dtype == int for col in transformed_df.columns), "Not all ordinal columns are int."

    # Check that known categories are encoded consistently (unknown -> -1).
    unique_vals = np.unique(transformed_df.to_numpy())
    assert -1 in unique_vals, "Missing expected -1 for unknown categories."

def test_ordinal_handling_of_nans(ordinal_data_config):
    """Test the handling of NaNs in ordinal columns."""
    df_with_nans = pd.DataFrame({"size": ["small", None, "medium"], "quality": [None, "high", "premium"]})
    transformed_df, _ = transform_data(df_with_nans, ordinal_data_config, "OrdinalEncoder")
    # Ensure NaNs get encoded as -1.
    assert -1 in transformed_df["ordinal_manual__size"].unique()
    assert -1 in transformed_df["ordinal_manual__quality"].unique()
