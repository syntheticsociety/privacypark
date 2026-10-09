"""Stream parsing and complete worker logs."""

import logging

from itertools import pairwise
from pathlib import Path

import pytest

from hypothesis import given
from hypothesis import strategies as st

from privacypark.utils.stream_pipe import OutputReader


class _Reader:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    async def read(self, _n):
        return next(self.chunks, b"")


async def _collect(data: bytes, *, chunk_size=4):
    chunks = [data[index : index + chunk_size] for index in range(0, len(data), chunk_size)]
    return list(await OutputReader("test", "stdout").read(_Reader(chunks)))


@pytest.mark.parametrize(
    ("data", "chunk_size", "expected"),
    [
        (b"old\rnew", 4, ["new"]),
        (b"old\rnew\n", 4, ["new"]),
        (b"old\r", 4, ["old"]),
        (b"a\rb\rc", 4, ["c"]),
        (b"progress\r\n", 4, ["progress"]),
        (b"progress\r\n", 1, ["progress"]),
        ("café\n".encode(), 1, ["café"]),
        (b"\nfirst\n\nsecond\n", 4, ["first", "second"]),
        (b"\xc3", 1, ["�"]),
        (b"\x1b[1mdone\x1b[0m\n", 4, ["done"]),
    ],
    ids=["overwrite", "newline", "trailing-cr", "updates", "crlf", "split-crlf", "utf8", "empty", "invalid", "ansi"],
)
async def test_parse(data, chunk_size, expected) -> None:
    assert await _collect(data, chunk_size=chunk_size) == expected


async def test_long_line_utf8() -> None:
    reader = OutputReader("test", "stdout")
    reader.MAX_LINE_BYTES = 2
    assert list(await reader.read(_Reader([b"a\xc3", b"\xa9"]))) == ["a", "é"]


@st.composite
def _chunked_text(draw):
    data = draw(
        st.text(alphabet=st.one_of(st.sampled_from("\r\n"), st.characters(exclude_categories=("Cs",))), max_size=200)
    ).encode()
    cuts = sorted(draw(st.sets(st.integers(1, len(data) - 1), max_size=30))) if len(data) > 1 else []
    edges = [0, *cuts, len(data)]
    chunks = [data[a:b] for a, b in pairwise(edges) if a < b]
    return data, chunks


@given(_chunked_text())
async def test_chunk_invariance(case) -> None:
    # Keep examples below the long-line and saved-line limits.
    data, chunks = case
    whole = list(await OutputReader("test", "stdout").read(_Reader([data] if data else [])))
    split = list(await OutputReader("test", "stdout").read(_Reader(chunks)))
    assert split == whole


async def test_log_throttling(tmp_path: Path, caplog) -> None:
    path = tmp_path / "worker.log"
    data = b"boom\n" * 205 + b"ok\n"
    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = list(await OutputReader("test", "stdout", log_path=path).read(_Reader([data])))
    assert lines == ["boom"] * 199 + ["ok"]
    assert path.read_text().splitlines() == ["boom"] * 205 + ["ok"]
    logged = [record.getMessage() for record in caplog.records]
    assert sum(message.endswith(" boom") for message in logged) == 1
    assert any(message.endswith(" ok") for message in logged)
    assert [message for message in logged if "repeated" in message] == [
        "[test][stdout] boom [repeated 100x]",
        "[test][stdout] boom [repeated 200x]",
    ]
    assert any("suppressed 202 repeat(s) of 1 recurring line(s)" in message for message in logged)


@pytest.mark.parametrize(
    "lines",
    [
        [
            "Batches: 1107, agg_loss=tensor([0.4461], device='cuda:0')",
            "Batches: 1200, agg_loss=tensor([0.1234], device='cuda:1')",
        ],
        ["[Training] 12.5% (3/24) [2s]", "[Training] 99.0% (24/24) [4s]"],
        ["08/09/2026 23:20:19:WARNING:same event", "08/09/2026 23:20:20:WARNING:same event"],
        ["WARNING:sums to 1. Differ by: 1.1e-16.", "WARNING:sums to 2. Differ by: -2.3e-12."],
        [
            "[2026-08-11T01:59:47.002773+0100][1332976][CRITICAL] no dgl",
            "[2026-08-12T02:00:01.123456+0100][1234567][CRITICAL] no dgl",
        ],
    ],
    ids=["loss", "progress", "timestamp", "scientific", "pid"],
)
async def test_similar_lines(lines, caplog) -> None:
    data = ("\n".join(lines) + "\n").encode()
    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        assert await _collect(data) == lines
    logged = [record.getMessage() for record in caplog.records]
    assert f"[test][stdout] {lines[0]}" in logged
    assert f"[test][stdout] {lines[1]}" not in logged
    assert any("suppressed 1 repeat(s)" in message for message in logged)


async def test_distinct_lines(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        assert await _collect(b"a\nb\nc\n") == ["a", "b", "c"]
    logged = [record.getMessage() for record in caplog.records]
    assert sum(message.startswith("[test][stdout]") for message in logged) == 3
    assert not any("suppressed" in message for message in logged)
