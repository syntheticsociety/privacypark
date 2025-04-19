from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

from privacypark.datatypes import DomainConfig
from privacypark.generators.preprocessing import (
    CATEGORICAL_PREFIXES,
    CONTINUOUS_PREFIXES,
    identify_categorical,
    identify_column_types,
    identify_continuous,
    inverse_transform_data,
    make_preprocessor_from_domain_config,
    transform_data,
)


# ---- Fixtures ----

# Note: The 'preprocessing' now does not include a nominal_encoder key.
@pytest.fixture
def base_config() -> DomainConfig:
    return DomainConfig.from_json_string('''
        {
            "features": {},
            "preprocessing": {}
        }
    ''')

@pytest.fixture(params=["OneHotEncoder", "OrdinalEncoder"])
def encoder_type(request):
    """Fixture to parametrize tests with different encoder types."""
    return request.param

# Domain config now does not contain a nominal_encoder value.
@pytest.fixture
def mixed_data_config(encoder_type: str) -> DomainConfig:
    return DomainConfig.from_json_string('''
        {
            "features": {
                "continuous": "continuous",
                "ordinal": "ordinal",
                "nominal": "nominal",
                "continuous_with_nan": "continuous"
            },
            "preprocessing": {}
        }
    ''')

@pytest.fixture
def mixed_data_df() -> pd.DataFrame:
    return pd.DataFrame({
        "continuous": [0.0, 0.5, 1.0, -1.0],
        "ordinal": [1, 2, 3, 4],
        "nominal": ["a", "b", "c", "d"],
        "continuous_with_nan": [0.1, np.nan, 0.3, 0.4]
    })

# Helper function for updating domain config
def update_config(config, **kwargs):
    """Helper function to update domain config with new values."""
    # Create a new DomainConfig using the from_json_string method
    import json

    from cattrs.preconf.json import make_converter

    # Convert the existing config to a dict
    converter = make_converter()
    config_dict = converter.unstructure(config)

    # Update the dict with new values
    for key, value in kwargs.items():
        if key in config_dict:
            config_dict[key].update(value)
        else:
            config_dict[key] = value

    # Convert back to json and create a new DomainConfig
    config_json = json.dumps(config_dict)
    return DomainConfig.from_json_string(config_json)

# ---- Test Cases ----

@pytest.mark.parametrize(
    ("feature_type", "nominal_encoder", "expected_transformer"),
    [
        ({"col1": "continuous"}, "OneHotEncoder", MinMaxScaler),
        ({"col1": "ordinal"}, "OneHotEncoder", OrdinalEncoder),
        ({"col1": "nominal"}, "OneHotEncoder", OneHotEncoder),
        ({"col1": "nominal"}, "OrdinalEncoder", OrdinalEncoder),
    ]
)
def test_single_feature_preprocessor(base_config, feature_type, nominal_encoder, expected_transformer):
    config = update_config(base_config, features=feature_type)
    preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder, "minmax")
    transformer = next(t for t in preprocessor.transformers if t[1] != "passthrough")[1]
    assert isinstance(transformer, expected_transformer)

@pytest.mark.parametrize("nominal_encoder", ["OneHotEncoder", "OrdinalEncoder"])
def test_mixed_features_preprocessor(mixed_data_config, mixed_data_df, nominal_encoder):
    """Test that the correct transformers are created for mixed feature types."""
    preprocessor = make_preprocessor_from_domain_config(mixed_data_config, nominal_encoder, "minmax")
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
    with pytest.raises((ValueError, KeyError, TypeError, AttributeError)):
        conf = DomainConfig.model_validate(invalid_config) if isinstance(invalid_config, dict) else invalid_config
        make_preprocessor_from_domain_config(conf, "OneHotEncoder", "minmax")

@pytest.mark.parametrize("nominal_encoder", ["OneHotEncoder", "OrdinalEncoder"])
def test_nominal_encoder_switching(base_config, nominal_encoder):
    """Test that the nominal encoder can be switched between OneHotEncoder and OrdinalEncoder."""
    config = update_config(base_config, features={"col1": "nominal"})
    preprocessor = make_preprocessor_from_domain_config(config, nominal_encoder, "minmax")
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
    try:
        conf = DomainConfig.from_json_string(invalid_config) if isinstance(invalid_config, dict) else invalid_config
        # Use a default nominal encoder.
        transform_data(mixed_data_df, conf, "OneHotEncoder", "minmax")
        pytest.fail("Expected exception but none was raised")
    except (ValueError, KeyError, TypeError, AttributeError):
        pass

def test_dtype_preservation(mixed_data_config, mixed_data_df):
    """Test that the transformed dataframe has the correct data types."""
    # Use a default nominal encoder for this test.
    transformed_df, _ = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder", "minmax")

    for col in transformed_df.columns:
        if col.startswith(("nominal", "ordinal")):
            assert transformed_df[col].dtype == int, f"Column {col} should be int, but got {transformed_df[col].dtype}"
        else:
            assert transformed_df[col].dtype == np.float64, f"Column {col} should be float64, but got {transformed_df[col].dtype}"

@pytest.mark.parametrize("n_categories", [2, 10, 100])
def test_large_category_sets(n_categories, base_config):
    # Test memory efficiency with large category sets.
    categories_df = pd.DataFrame({
        "nominal": [f"cat_{i}" for i in range(n_categories)]
    })
    config = update_config(base_config, features={"nominal": "nominal"})

    transformed_df, _ = transform_data(categories_df, config, "OneHotEncoder", "minmax")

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
        try:
            transform_data(test_input, base_config, "OneHotEncoder", "minmax")
            pytest.fail("Expected ValueError but got none")
        except ValueError as e:
            assert "empty" in str(e)
    elif expected == "mixed_types":
        config = update_config(base_config, features={"a": "continuous", "b": "nominal"})
        transformed_df, _ = transform_data(test_input, config, "OneHotEncoder", "minmax")
        assert isinstance(transformed_df, pd.DataFrame)

def test_unknown_categories(mixed_data_config, mixed_data_df):
    """Test handling of unknown categories during transformation."""
    # Use default encoder.
    _, processor = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder", "minmax")

    # Add new category.
    test_df = mixed_data_df.copy()
    test_df.loc[0, "nominal"] = "unknown_category"

    new_transformed_df = processor.transform(test_df)
    assert isinstance(new_transformed_df, pd.DataFrame)

def test_round_trip_transformation(mixed_data_config, mixed_data_df):
    """Test that the transformation and inverse transformation are consistent."""
    transformed_df, processor = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder", "minmax")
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
    _, processor = transform_data(mixed_data_df, mixed_data_config, "OneHotEncoder", "minmax")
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

    config = DomainConfig.from_json_string('''
        {
            "features": {
                "continuous": "continuous",
                "ordinal": "ordinal",
                "nominal": "nominal"
            },
            "preprocessing": {
                "missing_ordinal_categories": "ignore",
                "missing_ordinal_categories_in_data": "ignore"
            }
        }
    ''')

    transformed_df, _ = transform_data(test_features_df, config, "OneHotEncoder", "minmax")
    assert isinstance(transformed_df, pd.DataFrame)
    assert not transformed_df.empty


# ---- Ordinal Encoding Tests ----

# Remove nominal_encoder from the configuration.
@pytest.fixture
def ordinal_data_config() -> DomainConfig:
    """Config with ordinal columns that specify manual categories."""
    return DomainConfig.from_json_string('''
        {
            "features": {
                "size": "ordinal",
                "quality": "ordinal"
            },
            "features_categories": {
                "size": ["small", "medium", "large"],
                "quality": ["low", "medium", "high", "premium"]
            },
            "preprocessing": {
                "missing_ordinal_categories": "ignore",
                "missing_ordinal_categories_in_data": "ignore"
            }
        }
    ''')

@pytest.fixture
def ordinal_data_df() -> pd.DataFrame:
    """DataFrame with valid ordinal categories, including some unknowns."""
    return pd.DataFrame({
        "size": ["small", "medium", "unknown", "large"],
        "quality": ["low", "medium", "premium", "unknown"]
    })

def test_ordinal_manual_categories(ordinal_data_config, ordinal_data_df):
    """Test that manual categories are used correctly for ordinal columns."""
    transformed_df, _ = transform_data(ordinal_data_df, ordinal_data_config, "OrdinalEncoder", "minmax")
    # Check that all ordinal columns have int dtype.
    assert all(transformed_df[col].dtype == int for col in transformed_df.columns), "Not all ordinal columns are int."

    # Check that known categories are encoded consistently (unknown -> -1).
    unique_vals = np.unique(transformed_df.to_numpy())
    assert -1 in unique_vals, "Missing expected -1 for unknown categories."

def test_ordinal_handling_of_nans(ordinal_data_config):
    """Test the handling of NaNs in ordinal columns."""
    df_with_nans = pd.DataFrame({"size": ["small", None, "medium"], "quality": [None, "high", "premium"]})
    transformed_df, _ = transform_data(df_with_nans, ordinal_data_config, "OrdinalEncoder", "minmax")
    # Ensure NaNs get encoded as -1.
    assert -1 in transformed_df["ordinal_manual__size"].unique()
    assert -1 in transformed_df["ordinal_manual__quality"].unique()

# ---- Tests for identify_column_types function ----

def test_identify_column_types_by_prefix():
    """Test that columns are correctly identified by their prefixes."""
    # Create test dataframe with various prefixed columns
    test_df = pd.DataFrame({
        "minmax__numeric": [0.1, 0.2, 0.3],
        "nominal_onehot__cat1": [0, 1, 0],
        "ordinal_manual__cat2": [1, 2, 3],
        "nominal_passthrough__cat3": ["a", "b", "c"],
        "no_prefix_float": [0.5, 0.6, 0.7],
        "no_prefix_int": [1, 2, 3],
        "no_prefix_str": ["x", "y", "z"]
    })

    # Call the function
    continuous_cols, categorical_cols = identify_column_types(test_df)

    # Verify results
    assert "minmax__numeric" in continuous_cols
    assert "nominal_onehot__cat1" in categorical_cols
    assert "ordinal_manual__cat2" in categorical_cols
    assert "nominal_passthrough__cat3" in categorical_cols

    # Check type-based identification
    assert "no_prefix_float" in continuous_cols
    assert "no_prefix_int" in categorical_cols
    assert "no_prefix_str" in categorical_cols

    # Verify no duplicates or missing columns
    all_identified = set(continuous_cols) | set(categorical_cols)
    assert len(all_identified) == test_df.shape[1]

def test_identify_column_types_mixed_types():
    """Test identification with mixed data types and edge cases."""
    # Create test dataframe with mixed types and edge cases
    test_df = pd.DataFrame({
        "bool_col": [True, False, True],
        "float_with_nan": [0.1, np.nan, 0.3],
        "passthrough_extra__mixed": ["a", "b", "c"]
    })

    # Call the function
    continuous_cols, categorical_cols = identify_column_types(test_df)

    # Verify results - bool should be categorical
    assert "bool_col" in categorical_cols

    # Float with NaN should be continuous
    assert "float_with_nan" in continuous_cols

    # passthrough_extra should be identified by its type (string = categorical)
    assert "passthrough_extra__mixed" in categorical_cols

def test_identify_column_types_empty_df():
    """Test with an empty dataframe."""
    empty_df = pd.DataFrame()
    continuous_cols, categorical_cols = identify_column_types(empty_df)
    assert len(continuous_cols) == 0
    assert len(categorical_cols) == 0

def test_identify_column_types_consistency():
    """Test consistency between identify_column_types and individual functions."""
    # Create test dataframe with mixed columns
    test_df = pd.DataFrame({
        "minmax__numeric": [0.1, 0.2, 0.3],
        "nominal_onehot__cat": [0, 1, 0],
        "float_col": [0.5, 0.6, 0.7],
        "int_col": [1, 2, 3],
        "str_col": ["x", "y", "z"]
    })

    # Get results from unified function
    continuous_unified, categorical_unified = identify_column_types(test_df)

    # Get results from individual functions
    continuous_individual = identify_continuous(test_df)
    categorical_individual = identify_categorical(test_df)

    # Verify consistency
    assert set(continuous_unified) == set(continuous_individual)
    assert set(categorical_unified) == set(categorical_individual)

@pytest.mark.parametrize("prefixes,expected_type", [
    (CONTINUOUS_PREFIXES, "continuous"),
    (CATEGORICAL_PREFIXES, "categorical")
])
def test_identify_column_types_all_prefixes(prefixes, expected_type):
    """Test that all defined prefixes are correctly identified."""
    # Create a test column for each prefix
    test_data = {}
    for prefix in prefixes:
        col_name = f"{prefix}test"
        test_data[col_name] = [1, 2, 3]  # Content doesn't matter for prefix tests

    test_df = pd.DataFrame(test_data)

    continuous_cols, categorical_cols = identify_column_types(test_df)

    if expected_type == "continuous":
        # All columns should be in continuous_cols
        assert set(test_df.columns) == set(continuous_cols)
        assert len(categorical_cols) == 0
    else:
        # All columns should be in categorical_cols
        assert set(test_df.columns) == set(categorical_cols)
        assert len(continuous_cols) == 0
