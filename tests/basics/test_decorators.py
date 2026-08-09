"""Tests for the unified checkpoint decorator in privacypark.utils.decorators."""

import asyncio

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
        ("path", "expected"),
        [
            ("file.csv", "csv"),
            ("file.CSV", "csv"),
            ("file.parquet", "parquet"),
        ],
    )
    def test_detect_format(self, tmp_path: Path, path: str, expected: str) -> None:
        """Test format detection from file extensions."""
        assert CheckpointManager.detect_format(tmp_path / path) == expected

    @pytest.mark.parametrize(
        ("data", "extension"),
        [
            (pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}), "csv"),
            (pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]}), "parquet"),
        ],
    )
    def test_save_load_roundtrip(self, tmp_path: Path, data: pd.DataFrame, extension: str) -> None:
        """Test saving and loading data preserves content."""
        file_path = tmp_path / f"data.{extension}"
        CheckpointManager.save(data, file_path)

        pd.testing.assert_frame_equal(data, CheckpointManager.load(file_path))

    def test_parquet_checkpoint_is_real_parquet(self, tmp_path: Path) -> None:
        """A .parquet checkpoint is a genuine parquet file, not a CSV with a misleading extension."""
        data = pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]})
        file_path = tmp_path / "data.parquet"

        CheckpointManager.save(data, file_path)

        # Parquet files start with the magic bytes "PAR1"; any other format would not.
        assert file_path.read_bytes()[:4] == b"PAR1"
        pd.testing.assert_frame_equal(pd.read_parquet(file_path), data)

    @pytest.mark.parametrize("extension", ["json", "pkl", "txt"])
    def test_unsupported_extension_raises_error(self, tmp_path: Path, extension: str) -> None:
        """Test that an extension without a serializer raises ValueError instead of silently picking one."""
        file_path = tmp_path / f"data.{extension}"

        with pytest.raises(ValueError, match="Unsupported checkpoint extension"):
            CheckpointManager.save(pd.DataFrame({"a": [1]}), file_path)
        with pytest.raises(ValueError, match="Unsupported checkpoint extension"):
            CheckpointManager.load(file_path)

    @pytest.mark.parametrize("extension", ["csv", "parquet"])
    def test_interrupted_save_leaves_no_checkpoint(self, tmp_path: Path, extension: str) -> None:

        class FailsToWrite(pd.DataFrame):
            def to_csv(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("no space left on device")

            def to_parquet(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("no space left on device")

        with pytest.raises(RuntimeError, match="no space left on device"):
            CheckpointManager.save(FailsToWrite({"a": [1, 2, 3]}), tmp_path / f"result.{extension}")

        assert list(tmp_path.iterdir()) == []

    def test_save_replaces_an_existing_checkpoint(self, tmp_path: Path) -> None:
        file_path = tmp_path / "result.csv"

        CheckpointManager.save(pd.DataFrame({"a": [1]}), file_path)
        CheckpointManager.save(pd.DataFrame({"a": [2, 3]}), file_path)

        assert CheckpointManager.load(file_path)["a"].tolist() == [2, 3]
        assert [path.name for path in tmp_path.iterdir()] == ["result.csv"]

    def test_damaged_checkpoint_names_the_file(self, tmp_path: Path) -> None:
        file_path = tmp_path / "result.parquet"
        CheckpointManager.save(pd.DataFrame({"a": range(2000)}), file_path)
        content = file_path.read_bytes()
        file_path.write_bytes(content[: len(content) // 2])

        with pytest.raises(ValueError, match=f"Checkpoint {file_path} cannot be read"):
            CheckpointManager.load(file_path)

    @pytest.mark.parametrize("keep", [0.1, 0.5, 0.9])
    def test_a_checkpoint_truncated_anywhere_names_the_file(self, tmp_path: Path, keep: float) -> None:
        file_path = tmp_path / "result.parquet"
        CheckpointManager.save(pd.DataFrame({"a": range(2000), "b": list("xy") * 1000}), file_path)
        content = file_path.read_bytes()
        file_path.write_bytes(content[: int(len(content) * keep)])

        with pytest.raises(ValueError, match=f"Checkpoint {file_path} cannot be read"):
            CheckpointManager.load(file_path)

    def test_missing_checkpoint_is_not_called_damaged(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            CheckpointManager.load(tmp_path / "absent.parquet")


class TestCheckpointDecorator:
    """Test the checkpoint decorator functionality."""

    def test_saves_result_and_skips_subsequent_calls(self, output_holder: Mock, tmp_path: Path) -> None:
        """Test that decorator saves results and skips execution on subsequent calls."""
        call_count = 0
        result_data = pd.DataFrame({"a": [1, 2, 3]})

        @checkpoint(relative_path="result.csv", no_reload=True)
        def sample_function(self: Any) -> pd.DataFrame:
            nonlocal call_count
            call_count += 1
            return result_data

        # First call should execute and save
        assert sample_function(output_holder) is None
        assert call_count == 1
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "result.csv"), result_data)

        # Second call should skip execution
        sample_function(output_holder)
        assert call_count == 1

    @pytest.mark.parametrize("name", ["abc", "def", "123"])
    def test_marker_checkpoint_skips_subsequent_calls(self, output_holder: Mock, tmp_path: Path, name: str) -> None:
        """Test that a templated ".chk" marker is created once and drops the result."""
        call_count = 0

        @checkpoint(relative_path="checkpoints/test_{name}.chk")
        def sample_function(self: Any, name: str) -> str:
            nonlocal call_count
            call_count += 1
            return f"Result for {name}"

        assert sample_function(output_holder, name) is None
        assert call_count == 1
        assert (tmp_path / "checkpoints" / f"test_{name}.chk").exists()

        # Second call should skip execution
        sample_function(output_holder, name)
        assert call_count == 1

    def test_reloads_saved_result(self, output_holder: Mock) -> None:
        """Test that a second call reloads the checkpoint instead of running the function again."""
        call_count = 0
        result_data = pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]})

        @checkpoint(relative_path="reload_test.parquet")
        def sample_function(self: Any) -> pd.DataFrame:
            nonlocal call_count
            call_count += 1
            return result_data

        pd.testing.assert_frame_equal(sample_function(output_holder), result_data)
        pd.testing.assert_frame_equal(sample_function(output_holder), result_data)
        assert call_count == 1

    def test_plain_function_raises_error(self) -> None:
        """Test that decorating something other than an instance method raises ValueError."""
        with pytest.raises(ValueError, match="only supported for instance methods"):

            @checkpoint(relative_path="test.csv")
            def sample_function(value: str) -> str:
                return f"Result for {value}"


class TestAsyncCheckpoint:
    """Test checkpoint decorator with async functions."""

    @pytest.mark.asyncio
    async def test_async_function_support(self, output_holder: Mock, tmp_path: Path) -> None:
        """Test that checkpoint decorator works with async functions."""
        call_count = 0
        result_data = pd.DataFrame({"a": [1, 2, 3]})

        @checkpoint(relative_path="async_test.parquet", no_reload=True)
        async def sample_async_function(self: Any) -> pd.DataFrame:
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.01)
            return result_data

        # First call should execute and save
        assert await sample_async_function(output_holder) is None
        assert call_count == 1
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "async_test.parquet"), result_data)

        # Second call should skip execution
        await sample_async_function(output_holder)
        assert call_count == 1
