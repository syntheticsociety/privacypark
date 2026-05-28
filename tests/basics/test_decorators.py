"""Tests for the unified checkpoint decorator in privacypark.utils.decorators."""

import asyncio
import json
import pickle

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.utils.decorators import (
    CheckpointManager,
    _format_path_with_params,
    checkpoint,
)


@pytest.fixture
def output_holder(tmp_path: Path) -> Mock:
    """Create a mock object with output_path attribute."""
    holder = Mock()
    holder.output_path = tmp_path
    return holder


class TestFormatPathWithParams:
    """Test the _format_path_with_params function."""

    @pytest.fixture
    def test_method(self) -> Callable:
        """Create a test method for parameter binding."""

        def method(self: Any, arg1: str, arg2: str, kwarg1: str | None = None, kwarg2: str | None = None) -> None:
            pass

        return method

    def test_positional_args(self, test_method: Callable) -> None:
        """Test formatting with positional arguments."""
        instance = Mock()
        result = _format_path_with_params(test_method, instance, ["value1", "value2"], {}, "{arg1}/{arg2}.txt")
        assert result == "value1/value2.txt"

    def test_kwargs_only(self, test_method: Callable) -> None:
        """Test formatting with keyword arguments."""
        instance = Mock()
        result = _format_path_with_params(
            test_method,
            instance,
            ["dummy1", "dummy2"],
            {"kwarg1": "key1", "kwarg2": "key2"},
            "{kwarg1}/{kwarg2}.txt",
        )
        assert result == "key1/key2.txt"

    def test_mixed_args_kwargs(self, test_method: Callable) -> None:
        """Test formatting with mixed positional and keyword arguments."""
        instance = Mock()
        result = _format_path_with_params(
            test_method, instance, ["value1", "dummy2"], {"kwarg2": "key2"}, "{arg1}/{kwarg2}.txt"
        )
        assert result == "value1/key2.txt"

    def test_missing_parameter_raises_error(self, test_method: Callable) -> None:
        """Test that missing parameters raise ValueError."""
        instance = Mock()
        with pytest.raises(ValueError, match="Missing parameter in path template"):
            _format_path_with_params(test_method, instance, ["dummy1", "dummy2"], {}, "{missing}.txt")


class TestCheckpointManager:
    """Test the CheckpointManager class."""

    @pytest.mark.parametrize(
        ("path", "format_arg", "expected"),
        [
            ("file.csv", None, "csv"),
            ("file.json", None, "json"),
            ("file.parquet", None, "parquet"),
            ("file.pq", None, "parquet"),
            ("file.pkl", None, "pickle"),
            ("file.pickle", None, "pickle"),
            ("file.txt", None, "pickle"),  # default
            ("file.txt", "json", "json"),  # explicit override
        ],
    )
    def test_detect_format(self, tmp_path: Path, path: str, format_arg: str | None, expected: str) -> None:
        """Test format detection from file extensions and explicit parameters."""
        result = CheckpointManager.detect_format(tmp_path / path, file_format=format_arg)
        assert result == expected

    @pytest.mark.parametrize(
        ("file_format", "data", "extension"),
        [
            ("csv", pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}), "csv"),
            ("json", {"name": "test", "values": [1, 2, 3]}, "json"),
            ("parquet", pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]}), "parquet"),
            ("pickle", {"complex": (1, 2, 3), "nested": {"a": [1, 2]}}, "pkl"),
        ],
    )
    def test_save_load_roundtrip(
        self, tmp_path: Path, file_format: str, data: dict | pd.DataFrame, extension: str
    ) -> None:
        """Test saving and loading data preserves content."""
        file_path = tmp_path / f"data.{extension}"
        CheckpointManager.save(data, file_path)
        loaded_data = CheckpointManager.load(file_path)

        if isinstance(data, pd.DataFrame):
            pd.testing.assert_frame_equal(data, loaded_data)
        else:
            assert data == loaded_data

    def test_parquet_checkpoint_is_real_parquet(self, tmp_path: Path) -> None:
        """A .parquet checkpoint is a genuine parquet file, not a pickle with a misleading extension."""
        data = pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]})
        file_path = tmp_path / "data.parquet"

        CheckpointManager.save(data, file_path)

        # Parquet files start with the magic bytes "PAR1"; a pickle would not.
        assert file_path.read_bytes()[:4] == b"PAR1"
        pd.testing.assert_frame_equal(pd.read_parquet(file_path), data)

    def test_explicit_format_override(self, tmp_path: Path) -> None:
        """Test that explicit format parameter overrides file extension."""
        data = {"test": "data"}
        file_path = tmp_path / "data.txt"

        CheckpointManager.save(data, file_path, file_format="json")
        loaded_data = CheckpointManager.load(file_path, file_format="json")

        assert data == loaded_data

    def test_unsupported_format_raises_error(self, tmp_path: Path) -> None:
        """Test that unsupported formats raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported format"):
            CheckpointManager.load(tmp_path / "data.csv", file_format="unsupported")


class TestCheckpointDecorator:
    """Test the checkpoint decorator functionality."""

    def test_saves_result_and_skips_subsequent_calls(self, output_holder: Mock, tmp_path: Path) -> None:
        """Test that decorator saves results and skips execution on subsequent calls."""
        call_count = 0
        result_data = {"key": "value"}

        @checkpoint(relative_path="result.json", no_reload=True)
        def sample_function(self: Any) -> dict:
            nonlocal call_count
            call_count += 1
            return result_data

        # First call should execute and save
        result = sample_function(output_holder)
        assert result is None
        assert call_count == 1

        result_path = tmp_path / "result.json"
        assert result_path.exists()
        assert json.loads(result_path.read_text()) == result_data

        # Second call should skip execution
        sample_function(output_holder)
        assert call_count == 1

    @pytest.mark.parametrize("name", ["abc", "def", "123"])
    def test_parametrized_paths(self, output_holder: Mock, tmp_path: Path, name: str) -> None:
        """Test that paths are correctly parametrized with function arguments."""

        @checkpoint(relative_path="checkpoints/test_{name}.chk")
        def sample_function(self: Any, name: str) -> str:
            return f"Result for {name}"

        sample_function(output_holder, name)

        checkpoint_path = tmp_path / "checkpoints" / f"test_{name}.chk"
        assert checkpoint_path.exists()

    def test_absolute_path_ignores_output_path(self, output_holder: Mock, tmp_path: Path) -> None:
        """Test that absolute_path parameter ignores the output_path attribute."""
        call_count = 0

        @checkpoint(absolute_path=str(tmp_path / "absolute_checkpoint_{value}.chk"))
        def sample_function(self: Any, value: str) -> str:
            nonlocal call_count
            call_count += 1
            return f"Result for {value}"

        sample_function(output_holder, "test")
        assert call_count == 1
        assert (tmp_path / "absolute_checkpoint_test.chk").exists()

        # Second call should skip
        sample_function(output_holder, "test")
        assert call_count == 1

    def test_file_format_override(self, output_holder: Mock, tmp_path: Path) -> None:
        """Test that file_format parameter overrides extension-based detection."""
        result_data = {"complex": (1, 2, 3), "nested": {"a": [1, 2]}}

        @checkpoint(relative_path="format_test.json", file_format="pickle")
        def sample_function(self: Any) -> dict:
            return result_data

        sample_function(output_holder)

        result_path = tmp_path / "format_test.json"
        assert result_path.exists()

        # Verify it's pickle format (suppressing security warning for test)
        with result_path.open("rb") as f:
            loaded_data = pickle.load(f)  # noqa: S301
        assert loaded_data == result_data

    def test_multiple_path_params_raises_error(self) -> None:
        """Test that specifying multiple path parameters raises ValueError."""
        with pytest.raises(ValueError, match="Only one of path, relative_path, or absolute_path can be provided"):

            @checkpoint(relative_path="test.json", absolute_path="test")
            def sample_function(self: Any) -> str:
                return "result"


class TestAsyncCheckpoint:
    """Test checkpoint decorator with async functions."""

    @pytest.mark.asyncio
    async def test_async_function_support(self, output_holder: Mock, tmp_path: Path) -> None:
        """Test that checkpoint decorator works with async functions."""
        call_count = 0
        result_data = {"async": "result"}

        @checkpoint(relative_path="async_test.json", no_reload=True)
        async def sample_async_function(self: Any) -> dict:
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.01)
            return result_data

        # First call should execute and save
        result = await sample_async_function(output_holder)
        assert result is None
        assert call_count == 1

        result_path = tmp_path / "async_test.json"
        assert result_path.exists()

        # Second call should skip execution
        await sample_async_function(output_holder)
        assert call_count == 1
