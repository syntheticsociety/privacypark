import io
import sys
import typing
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# Import the actors and AbstractActor
from privacypark.generators.actor import (
    AbstractActor,
    BuiltinActor,
    CTABGANActor,
    DPartActor,
    ModelNotFoundError,
    ModelProtocol,
    PrivatePGMActor,
    RAPActor,
    SDVActor,
    SynthCityActor,
    TableDiffusionActor,
    TabPFNActor,
)


# Define a mock model adhering to the protocol
class MockModel(ModelProtocol):
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.fit_mock = MagicMock(return_value=self)
        self.sample_mock = MagicMock()


    def fit(self, data: pd.DataFrame, **kwargs) -> "MockModel":
        return self.fit_mock(data, **kwargs)

    def sample(self, count: int, **kwargs) -> pd.DataFrame:
        # Return a dummy dataframe matching the expected output type
        return self.sample_mock(count, **kwargs)

# Concrete implementation for testing AbstractActor directly
class ConcreteTestActor(AbstractActor):
    MODEL_PARAMS: typing.ClassVar = {"model_base": "default"}
    FIT_PARAMS: typing.ClassVar = {"fit_base": "default"}
    GEN_PARAMS: typing.ClassVar  = {"gen_base": "default"}

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        if model_name == "mock_model":
            return MockModel
        raise ModelNotFoundError(model_name)

# --- Test Data ---
@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({"col1": [1, 2, 3], "col2": ["A", "B", "A"]})

@pytest.fixture
def sample_csv_path(tmp_path, sample_dataframe):
    p = tmp_path / "test_data.csv"
    sample_dataframe.to_csv(p, index=False)
    return p

@pytest.fixture
def sample_csv_string(sample_dataframe):
    buffer = io.StringIO()
    sample_dataframe.to_csv(buffer, index=False)
    return buffer.getvalue()


# --- Tests for AbstractActor (via ConcreteTestActor) ---

def test_abstract_actor_init_params():
    """Verify parameters are stored correctly during initialization."""
    model_params = {"model_p1": 1}
    fit_params = {"fit_p1": 2}
    gen_params = {"gen_p1": 3}
    actor = ConcreteTestActor(
        "mock_model",
        model_params=model_params,
        fit_params=fit_params,
        gen_params=gen_params,
    )
    assert actor._model_name == "mock_model"
    # Check that base params are merged with provided params
    assert actor._model_params == {"model_base": "default", "model_p1": 1}
    assert actor._fit_params == {"fit_base": "default", "fit_p1": 2}
    assert actor._gen_params == {"gen_base": "default", "gen_p1": 3}

def test_abstract_actor_get_model_instance():
    """Verify get_model_instance creates the model with correct params."""
    actor = ConcreteTestActor("mock_model", model_params={"extra_model": "val"})
    model_instance = actor.get_model_instance(runtime_arg="runtime_val")
    assert isinstance(model_instance, MockModel)
    # Check that base, init, and runtime params are passed
    expected_params = {"model_base": "default", "extra_model": "val", "runtime_arg": "runtime_val"}
    assert model_instance.init_kwargs == expected_params

def test_abstract_actor_fit_model(sample_dataframe):
    """Verify fit_model calls model.fit with correct data and params."""
    actor = ConcreteTestActor("mock_model", fit_params={"extra_fit": "val"})
    # Mock get_model_instance to control the mock model returned
    mock_model_instance = MockModel()
    actor.get_model_instance = MagicMock(return_value=mock_model_instance)

    returned_model = actor.fit_model(sample_dataframe)

    actor.get_model_instance.assert_called_once_with() # No runtime args passed here
    mock_model_instance.fit_mock.assert_called_once()
    # Check args passed to fit_mock
    args, kwargs = mock_model_instance.fit_mock.call_args
    pd.testing.assert_frame_equal(args[0], sample_dataframe)
    assert kwargs == {"fit_base": "default", "extra_fit": "val"} # Merged fit params
    assert returned_model is mock_model_instance # Should return the fitted model

def test_abstract_actor_generate_data():
    """Verify generate_data calls model.sample with correct count and params."""
    actor = ConcreteTestActor("mock_model", gen_params={"extra_gen": "val"})
    mock_model_instance = MockModel()
    count = 100

    actor.generate_data(mock_model_instance, count)

    mock_model_instance.sample_mock.assert_called_once_with(
        count, gen_base="default", extra_gen="val", # Merged gen params
    )

def test_abstract_actor_fit_and_generate_df(sample_dataframe):
    """Verify fit_and_generate calls fit and generate with df input."""
    actor = ConcreteTestActor("mock_model")
    mock_model_instance = MockModel()
    # Mock the methods that call the model
    actor.fit_model = MagicMock(return_value=mock_model_instance)
    actor.generate_data = MagicMock()
    count = 50

    actor.fit_and_generate(sample_dataframe, count)

    actor.fit_model.assert_called_once_with(sample_dataframe)
    actor.generate_data.assert_called_once_with(mock_model_instance, count)

def test_abstract_actor_fit_and_generate_path(sample_csv_path, sample_dataframe):
    """Verify fit_and_generate calls fit and generate with path input."""
    actor = ConcreteTestActor("mock_model")
    mock_model_instance = MockModel()
    actor.fit_model = MagicMock(return_value=mock_model_instance)
    actor.generate_data = MagicMock()
    count = 50

    actor.fit_and_generate(sample_csv_path, count)

    # Assert fit_model was called with the dataframe read from the path
    actor.fit_model.assert_called_once()
    call_args, _ = actor.fit_model.call_args
    pd.testing.assert_frame_equal(call_args[0], sample_dataframe)
    # Assert generate_data was called correctly
    actor.generate_data.assert_called_once_with(mock_model_instance, count)

def test_abstract_actor_fit_and_generate_default_count(sample_dataframe):
    """Verify fit_and_generate uses data shape[0] as default count."""
    actor = ConcreteTestActor("mock_model")
    mock_model_instance = MockModel()
    actor.fit_model = MagicMock(return_value=mock_model_instance)
    actor.generate_data = MagicMock()

    actor.fit_and_generate(sample_dataframe) # count=None

    actor.fit_model.assert_called_once_with(sample_dataframe)
    actor.generate_data.assert_called_once_with(mock_model_instance, sample_dataframe.shape[0])

def test_abstract_actor_fit_and_generate_csv_string(sample_csv_string, sample_dataframe):
    """Verify fit_and_generate_csv_string works correctly."""
    actor = ConcreteTestActor("mock_model")
    mock_model_instance = MockModel()
    # Mock fit_and_generate to check its inputs and control output
    dummy_synth_df = pd.DataFrame({"synth_col": [4, 5]})
    actor.fit_and_generate = MagicMock(return_value=dummy_synth_df)
    count = 10

    result_csv_string = actor.fit_and_generate_csv_string(sample_csv_string, count)

    # Check fit_and_generate was called correctly
    actor.fit_and_generate.assert_called_once()
    call_args, call_kwargs = actor.fit_and_generate.call_args
    pd.testing.assert_frame_equal(call_args[0], sample_dataframe) # Check data arg
    assert call_args[1] == count # Check count arg
    assert call_kwargs == {"_random_seed_offset": 0} # Check default offset

    # Check the output CSV string
    expected_csv_buffer = io.StringIO()
    dummy_synth_df.to_csv(expected_csv_buffer, index=False)
    assert result_csv_string == expected_csv_buffer.getvalue()


# --- Parameterized Tests for Concrete Actor Subclasses ---

# List of concrete actor classes (excluding AbstractActor)
# We access the original class before the @ray.remote decorator
ACTOR_CLASSES = [
    actor_cls.__ray_actor_class__ for actor_cls in [
        BuiltinActor,
        SDVActor,
        SynthCityActor,
        DPartActor,
        RAPActor,
        CTABGANActor,
        PrivatePGMActor,
        TableDiffusionActor,
        # TabPFNActor,  # TODO: Uncomment when TabPFNActor is easier to test
    ]
]


@pytest.mark.parametrize("actor_cls", ACTOR_CLASSES)
def test_concrete_actor_get_model_instance(actor_cls):
    """Verify get_model_instance creates the model with correct params."""

    actor = actor_cls("mock_model", model_params={"extra_model": "val"})

    actor._get_model_cls = MagicMock(return_value=MockModel)  # Mock the model class retrieval

    model_instance = actor.get_model_instance()

    assert isinstance(model_instance, MockModel)
    # Check that base, init, and runtime params are passed
    expected_params = {"extra_model": "val"}
    expected_params.update(actor_cls.MODEL_PARAMS)
    assert model_instance.init_kwargs == expected_params
