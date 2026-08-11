import logging

import pytest

from privacypark.utils.stream_pipe import OutputReader, _dedup_key


class _FakeReader:
    def __init__(self, data: bytes, chunk_size: int = 4) -> None:
        self._data = data
        self._chunk_size = chunk_size
        self._pos = 0

    async def read(self, _n: int) -> bytes:
        if self._pos >= len(self._data):
            return b""
        chunk = self._data[self._pos : self._pos + self._chunk_size]
        self._pos += self._chunk_size
        return chunk


async def _collect(data: bytes, *, chunk_size: int = 4) -> list[str]:
    reader = OutputReader(run_id="test", stream_name="stdout")
    return list(await reader.read(_FakeReader(data, chunk_size=chunk_size)))


@pytest.mark.asyncio
async def test_text_after_carriage_return_replaces_old_text() -> None:
    assert await _collect(b"old\rnew") == ["new"]


@pytest.mark.asyncio
async def test_newline_keeps_text_after_carriage_return() -> None:
    assert await _collect(b"old\rnew\n") == ["new"]


@pytest.mark.asyncio
async def test_carriage_return_at_end_keeps_last_line() -> None:
    assert await _collect(b"old\r") == ["old"]


@pytest.mark.asyncio
async def test_multiple_carriage_returns_keep_last_line() -> None:
    assert await _collect(b"a\rb\rc") == ["c"]


@pytest.mark.asyncio
async def test_newline_after_carriage_return_keeps_line() -> None:
    assert await _collect(b"progress\r\n") == ["progress"]


@pytest.mark.asyncio
async def test_carriage_return_and_newline_can_span_reads() -> None:
    assert await _collect(b"progress\r\n", chunk_size=1) == ["progress"]


@pytest.mark.asyncio
async def test_utf8_character_split_across_chunks() -> None:
    assert await _collect("café\n".encode(), chunk_size=1) == ["café"]


@pytest.mark.asyncio
async def test_empty_lines_are_dropped() -> None:
    assert await _collect(b"\nfirst\n\nsecond\n") == ["first", "second"]


@pytest.mark.asyncio
async def test_split_character_in_long_line_is_replaced() -> None:
    reader = OutputReader(run_id="test", stream_name="stdout")
    reader.MAX_LINE_BYTES = 1

    assert list(await reader.read(_FakeReader(b"\xc3", chunk_size=1))) == ["�"]


@pytest.mark.asyncio
async def test_repeated_lines_throttled_in_log_kept_in_lines(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = await _collect(b"boom\n" * 5 + b"ok\n")

    assert lines == ["boom", "boom", "boom", "boom", "boom", "ok"]
    logged = [r.getMessage() for r in caplog.records]
    assert sum(message.endswith(" boom") for message in logged) == 1
    assert any(message.endswith(" ok") for message in logged)
    assert any("suppressed 4 repeat(s) of 1 recurring line(s)" in message for message in logged)


@pytest.mark.asyncio
async def test_repeated_line_relogged_every_log_every_occurrences(caplog) -> None:
    reader = OutputReader(run_id="test", stream_name="stderr")
    reader.LOG_EVERY = 3

    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = list(await reader.read(_FakeReader(b"x\n" * 7)))

    assert lines == ["x"] * 7
    logged = [r.getMessage() for r in caplog.records]
    # occurrence 1 is logged as-is; 3 and 6 carry a running count; 2, 4, 5 and 7 are suppressed
    assert sum(message.endswith(" x") for message in logged) == 1
    assert [message for message in logged if "repeated" in message] == [
        "[test][stderr] x [repeated 3x]",
        "[test][stderr] x [repeated 6x]",
    ]
    assert any("suppressed 4 repeat(s) of 1 recurring line(s)" in message for message in logged)


@pytest.mark.asyncio
async def test_timestamp_prefix_ignored_for_duplicate_detection(caplog) -> None:
    data = b"08/09/2026 23:20:19:WARNING:same event\n08/09/2026 23:20:20:WARNING:same event\n"

    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = await _collect(data)

    assert lines == [
        "08/09/2026 23:20:19:WARNING:same event",
        "08/09/2026 23:20:20:WARNING:same event",
    ]
    logged = [r.getMessage() for r in caplog.records]
    assert sum("same event" in message for message in logged) == 1


@pytest.mark.asyncio
async def test_unique_lines_are_not_suppressed(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = await _collect(b"a\nb\nc\n")

    assert lines == ["a", "b", "c"]
    logged = [r.getMessage() for r in caplog.records]
    assert not any("suppressed" in message for message in logged)


@pytest.mark.parametrize(
    ("line", "key"),
    [
        (
            "Batches: 1107, agg_loss=tensor([0.4461], device='cuda:0')",
            "Batches: <N>, agg_loss=tensor([<N>], device='cuda:<N>')",
        ),
        ("[Training] 12.5% (3/24) [2s]", "[Training] <N>% (<N>/<N>) [<N>s]"),
        ("[Training] 99.0% (24/24) [4s]", "[Training] <N>% (<N>/<N>) [<N>s]"),
        ("08/09/2026 23:20:19:WARNING:sums to 1. Differ by: 1.1e-16.", "WARNING:sums to <N>. Differ by: <N>."),
        ("[2026-08-11T01:59:47.002773+0100][1332976][CRITICAL] no dgl", "[<N>][CRITICAL] no dgl"),
    ],
)
def test_dedup_key_collapses_what_varies_between_repeats(line: str, key: str) -> None:
    """Step counters, losses, durations and library timestamps must not make a line look new."""
    assert _dedup_key(line) == key


@pytest.mark.asyncio
async def test_ansi_escapes_are_stripped() -> None:
    assert await _collect(b"\x1b[1mComputing statistic:\x1b[0m done! (0.33).\n") == [
        "Computing statistic: done! (0.33)."
    ]
