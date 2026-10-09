"""Saving and reusing checkpoints."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from privacypark.utils.decorators import CheckpointManager, checkpoint


@pytest.mark.parametrize("extension", ["csv", "CSV", "parquet"])
def test_roundtrip(tmp_path: Path, extension: str) -> None:
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5] if extension == "parquet" else ["x", "y", "z"]})
    path = tmp_path / f"data.{extension}"
    CheckpointManager.save(frame, path)
    pd.testing.assert_frame_equal(CheckpointManager.load(path), frame)
    read = pd.read_parquet if extension == "parquet" else pd.read_csv
    pd.testing.assert_frame_equal(read(path), frame)


@pytest.mark.parametrize("extension", ["json", "pkl", "txt"])
def test_unsupported_format(tmp_path: Path, extension: str) -> None:
    path = tmp_path / f"data.{extension}"
    with pytest.raises(ValueError, match="Unsupported checkpoint extension"):
        CheckpointManager.save(pd.DataFrame({"a": [1]}), path)
    with pytest.raises(ValueError, match="Unsupported checkpoint extension"):
        CheckpointManager.load(path)


@pytest.mark.parametrize("extension", ["csv", "parquet"])
@pytest.mark.parametrize("existing", [False, True], ids=["new", "replacement"])
def test_failed_write(tmp_path: Path, monkeypatch, extension: str, existing: bool) -> None:
    path = tmp_path / f"result.{extension}"
    frame = pd.DataFrame({"a": [1, 2]})
    if existing:
        CheckpointManager.save(frame, path)
    original = path.read_bytes() if existing else None

    def fail(self, target, **kwargs) -> None:
        Path(target).write_bytes(b"partial data")
        raise RuntimeError("disk full")

    monkeypatch.setattr(pd.DataFrame, f"to_{extension}", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        CheckpointManager.save(frame, path)

    assert set(tmp_path.iterdir()) == ({path} if existing else set())
    if existing:
        assert path.read_bytes() == original
        pd.testing.assert_frame_equal(CheckpointManager.load(path), frame)


def test_replace_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "result.csv"
    CheckpointManager.save(pd.DataFrame({"a": [1]}), path)
    CheckpointManager.save(pd.DataFrame({"a": [2, 3]}), path)
    assert CheckpointManager.load(path)["a"].tolist() == [2, 3]
    assert list(tmp_path.iterdir()) == [path]


def test_corrupt_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "result.parquet"
    CheckpointManager.save(pd.DataFrame({"a": range(20)}), path)
    content = path.read_bytes()
    path.write_bytes(content[: len(content) // 2])
    with pytest.raises(ValueError, match=f"Checkpoint {path} cannot be read"):
        CheckpointManager.load(path)


def test_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CheckpointManager.load(tmp_path / "absent.parquet")


@pytest.mark.parametrize(
    ("args", "kwargs", "name"),
    [
        (("a", "b"), {}, "a-b"),
        ((), {"first": "a", "second": "b"}, "a-b"),
        (("a",), {"second": "b"}, "a-b"),
        (("a",), {}, "a-default"),
    ],
    ids=["positional", "keyword", "mixed", "default"],
)
async def test_checkpoint_path(tmp_path: Path, args, kwargs, name: str) -> None:
    calls = []

    @checkpoint(relative_path="nested/{first}-{second}.chk")
    async def run(self, first, second="default") -> str:
        calls.append((first, second))
        return "ignored"

    holder = SimpleNamespace(output_path=tmp_path)
    assert await run(holder, *args, **kwargs) is None
    assert await run(holder, *args, **kwargs) is None
    assert len(calls) == 1
    assert (tmp_path / f"nested/{name}.chk").exists()


async def test_missing_path_field(tmp_path: Path) -> None:
    calls = []

    @checkpoint(relative_path="{missing}.chk")
    async def run(self) -> None:
        calls.append(True)

    with pytest.raises(ValueError, match="Missing parameter in path template"):
        await run(SimpleNamespace(output_path=tmp_path))
    assert calls == []
    assert list(tmp_path.iterdir()) == []  # noqa: ASYNC240 - inspect test output


async def test_marker_reuse(tmp_path: Path) -> None:
    calls = []

    @checkpoint(relative_path="{name}.chk")
    async def run(self, name) -> str:
        calls.append(name)
        return "ignored"

    holder = SimpleNamespace(output_path=tmp_path)
    for name in ("a", "b", "a"):
        assert await run(holder, name) is None
    assert calls == ["a", "b"]
    assert {path.name for path in tmp_path.iterdir()} == {"a.chk", "b.chk"}  # noqa: ASYNC240 - inspect test output


@pytest.mark.parametrize("no_reload", [False, True], ids=["reload", "skip"])
async def test_data_reuse(tmp_path: Path, no_reload: bool) -> None:
    calls = []
    frame = pd.DataFrame({"a": [1, 2], "b": [1.5, 2.5]})

    @checkpoint(relative_path="result.parquet", no_reload=no_reload)
    async def run(self):
        calls.append(True)
        return frame

    holder = SimpleNamespace(output_path=tmp_path)
    for _ in range(2):
        result = await run(holder)
        if no_reload:
            assert result is None
        else:
            pd.testing.assert_frame_equal(result, frame)
    assert calls == [True]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "result.parquet"), frame)


def test_reject_function() -> None:
    with pytest.raises(ValueError, match="only supported for instance methods"):

        @checkpoint(relative_path="test.csv")
        async def run(value):
            return value


def test_reject_sync_method() -> None:
    with pytest.raises(TypeError, match="only supported for async methods"):

        @checkpoint(relative_path="test.csv")
        def run(self):
            return "result"
