"""Tests for the unified checkpoint decorator in privacypark.utils.decorators."""

import asyncio
import json
import pickle

import pandas as pd
import pytest

from privacypark.utils.decorators import (
    CheckpointManager,
    _format_path_with_params,
    checkpoint,
)


class OutputPathHolder:
    """Simple class that holds an output_path attribute for testing."""

    def __init__(self, output_path):
        self.output_path = output_path


# Test the _format_path_with_params function
def test_format_path_with_params():
    """Test that _format_path_with_params correctly formats template strings."""

    class TestClass:
        def test_method(self, arg1, arg2, kwarg1=None, kwarg2=None):
            pass

    instance = TestClass()

    # Test with positional args
    path_template = "{arg1}/{arg2}.txt"
    result = _format_path_with_params(TestClass.test_method, instance, ["value1", "value2"], {}, path_template)
    assert result == "value1/value2.txt"

    # Test with kwargs (need to provide required positional args too)
    path_template = "{kwarg1}/{kwarg2}.txt"
    result = _format_path_with_params(
        TestClass.test_method,
        instance,
        ["dummy1", "dummy2"],  # Required positional args
        {"kwarg1": "key1", "kwarg2": "key2"},
        path_template,
    )
    assert result == "key1/key2.txt"

    # Test with mixed args and kwargs
    path_template = "{arg1}/{kwarg2}.txt"
    result = _format_path_with_params(
        TestClass.test_method, instance, ["value1", "dummy2"], {"kwarg2": "key2"}, path_template
    )
    assert result == "value1/key2.txt"

    # Test with missing parameter
    path_template = "{missing}.txt"
    with pytest.raises(ValueError, match="Missing parameter in path template"):
        _format_path_with_params(TestClass.test_method, instance, ["dummy1", "dummy2"], {}, path_template)


# Test the CheckpointManager class
def test_checkpoint_manager_detect_format(tmp_path):
    """Test that CheckpointManager correctly detects file formats."""
    # Test explicit format
    assert CheckpointManager.detect_format(tmp_path / "file.txt", file_format="json") == "json"

    # Test detection from extension
    assert CheckpointManager.detect_format(tmp_path / "file.csv") == "csv"
    assert CheckpointManager.detect_format(tmp_path / "file.json") == "json"
    assert CheckpointManager.detect_format(tmp_path / "file.pkl") == "pickle"
    assert CheckpointManager.detect_format(tmp_path / "file.pickle") == "pickle"

    # Test default format
    assert CheckpointManager.detect_format(tmp_path / "file.txt") == "pickle"


def test_checkpoint_manager_save_load(tmp_path):
    """Test saving and loading data with CheckpointManager."""
    # Test CSV
    csv_path = tmp_path / "data.csv"
    csv_data = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    CheckpointManager.save(csv_data, csv_path)
    loaded_csv = CheckpointManager.load(csv_path)
    pd.testing.assert_frame_equal(csv_data, loaded_csv)

    # Test JSON
    json_path = tmp_path / "data.json"
    json_data = {"name": "test", "values": [1, 2, 3]}
    CheckpointManager.save(json_data, json_path)
    loaded_json = CheckpointManager.load(json_path)
    assert json_data == loaded_json

    # Test pickle
    pickle_path = tmp_path / "data.pkl"
    pickle_data = {"complex": (1, 2, 3), "nested": {"a": [1, 2]}}
    CheckpointManager.save(pickle_data, pickle_path)
    loaded_pickle = CheckpointManager.load(pickle_path)
    assert pickle_data == loaded_pickle

    # Test explicit format override
    override_path = tmp_path / "data.txt"
    CheckpointManager.save(json_data, override_path, file_format="json")
    loaded_override = CheckpointManager.load(override_path, file_format="json")
    assert json_data == loaded_override

    # Test unsupported format
    with pytest.raises(ValueError, match="Unsupported format"):
        CheckpointManager.load(tmp_path / "data.csv", file_format="unsupported")


# Test the core checkpoint decorator
def test_checkpoint_path_parameter(tmp_path):
    """Test the path parameter of checkpoint decorator."""

    call_count = 0
    result_data = {"key": "value"}

    # Create a class with output_path attribute
    holder = OutputPathHolder(tmp_path)

    # Define a function with the decorator
    @checkpoint(relative_path="result.json", no_reload=True)
    def sample_function(self):
        nonlocal call_count
        call_count += 1
        return result_data

    # First call, should execute and save result
    result = sample_function(holder)
    assert result is None  # Checkpoint decorator returns None now
    assert call_count == 1

    # Check that file was created
    result_path = tmp_path / "result.json"
    assert result_path.exists()

    # Check file content
    with result_path.open() as f:
        assert json.load(f) == result_data

    # Second call, should load from file but return None
    result = sample_function(holder)
    assert result is None  # Returns None
    assert call_count == 1  # Shouldn't increment


def test_checkpoint_relative_path_parameter(tmp_path):
    """Test the relative_path parameter of checkpoint decorator."""

    call_count = 0

    # Create a class with output_path attribute
    holder = OutputPathHolder(tmp_path)

    # Define a function with the decorator
    @checkpoint(relative_path="checkpoints/test_{name}.chk")
    def sample_function(self, name):
        nonlocal call_count
        call_count += 1
        return f"Result for {name}"

    # First call, should execute and create checkpoint
    result = sample_function(holder, "example")
    assert result is None  # Decorator now returns None
    assert call_count == 1

    # Check that checkpoint file was created
    checkpoint_path = tmp_path / "checkpoints" / "test_example.chk"
    assert checkpoint_path.exists()

    # Second call, should skip execution
    result = sample_function(holder, "example")
    assert result is None  # Results not stored in .chk files
    assert call_count == 1  # Shouldn't increment

    # Different parameter, should execute again
    result = sample_function(holder, "different")
    assert result is None  # Decorator returns None
    assert call_count == 2


def test_checkpoint_absolute_path_parameter(tmp_path):
    """Test the absolute_path parameter of checkpoint decorator."""

    call_count = 0

    # Define a function with the decorator
    @checkpoint(absolute_path=str(tmp_path / "absolute_checkpoint_{value}.chk"))
    def sample_function(self, value):
        nonlocal call_count
        call_count += 1
        return f"Result for {value}"

    # Create a dummy instance
    holder = OutputPathHolder("not_used")

    # First call, should execute and create checkpoint
    result = sample_function(holder, "test")
    assert result is None  # Decorator now returns None
    assert call_count == 1

    # Check that checkpoint file was created
    checkpoint_path = tmp_path / "absolute_checkpoint_test.chk"
    assert checkpoint_path.exists()

    # Second call, should skip execution
    result = sample_function(holder, "test")
    assert result is None  # Results not stored in .chk files
    assert call_count == 1  # Shouldn't increment


def test_checkpoint_no_reload_parameter(tmp_path):
    """Test the no_reload parameter of checkpoint decorator."""

    call_count = 0
    result_data = {"key": "value"}

    # Create a class with output_path attribute
    holder = OutputPathHolder(tmp_path)

    # Define a function with the decorator
    @checkpoint(relative_path="no_reload_test.json", no_reload=True)
    def sample_function(self):
        nonlocal call_count
        call_count += 1
        return result_data

    # First call, should execute and save result
    result = sample_function(holder)
    assert result is None  # Decorator returns None
    assert call_count == 1

    # Check that file was created
    result_path = tmp_path / "no_reload_test.json"
    assert result_path.exists()

    # Check file content
    with open(result_path) as f:
        assert json.load(f) == result_data

    # Second call, should not execute but also not return loaded data
    result = sample_function(holder)
    assert result is None  # Should return None since no_reload=True
    assert call_count == 1  # Shouldn't increment


def test_checkpoint_file_format_parameter(tmp_path):
    """Test the file_format parameter of checkpoint decorator."""

    result_data = {"complex": (1, 2, 3), "nested": {"a": [1, 2]}}

    # Create a class with output_path attribute
    holder = OutputPathHolder(tmp_path)

    # Define a function with the decorator (force pickle format for complex data)
    @checkpoint(relative_path="format_test.json", file_format="pickle")
    def sample_function(self):
        return result_data

    # Call function, should save as pickle despite .json extension
    result = sample_function(holder)
    assert result is None  # Decorator returns None now

    # Check that file was created
    result_path = tmp_path / "format_test.json"
    assert result_path.exists()

    # Verify it's pickle format by loading manually
    with open(result_path, "rb") as f:
        loaded_data = pickle.load(f)
    assert loaded_data == result_data


# Test async functions
@pytest.mark.asyncio
async def test_checkpoint_with_async_function(tmp_path):
    """Test that checkpoint decorator works with async functions."""

    call_count = 0
    result_data = {"async": "result"}

    # Create a class with output_path attribute
    holder = OutputPathHolder(tmp_path)
    print("Holder output path:", holder.output_path)

    # Define an async function with the decorator
    @checkpoint(relative_path="async_test.json", no_reload=True)
    async def sample_async_function(self):
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.01)  # Small delay
        return result_data

    # First call, should execute and save result
    result = await sample_async_function(holder)
    assert result is None  # Decorator returns None now
    assert call_count == 1

    # Check that file was created
    result_path = tmp_path / "async_test.json"
    assert result_path.exists()

    # Second call, should load from file but return None
    result = await sample_async_function(holder)
    assert result is None
    assert call_count == 1  # Shouldn't increment


# Test error cases
def test_checkpoint_error_multiple_path_params():
    """Test that specifying multiple path parameters raises an error."""

    with pytest.raises(ValueError, match="Only one of path, relative_path, or absolute_path can be provided"):

        @checkpoint(relative_path="test.json", absolute_path="test")
        def sample_function(self):
            return "result"
