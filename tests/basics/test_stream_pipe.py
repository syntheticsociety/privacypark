import logging

import pytest

from privacypark.utils.stream_pipe import OutputReader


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
    return await reader.read(_FakeReader(data, chunk_size=chunk_size))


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

    assert await reader.read(_FakeReader(b"\xc3", chunk_size=1)) == ["�"]


@pytest.mark.asyncio
async def test_repeated_lines_throttled_in_log_kept_in_lines(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = await _collect(b"boom\n" * 5 + b"ok\n")

    assert lines == ["boom", "boom", "boom", "boom", "boom", "ok"]
    logged = [r.getMessage() for r in caplog.records]
    assert sum(message.endswith(" boom") for message in logged) == 1
    assert any(message.endswith(" ok") for message in logged)
    assert any("suppressed 4 duplicate line(s)" in message for message in logged)


@pytest.mark.asyncio
async def test_repeated_line_relogged_every_log_every_occurrences(caplog) -> None:
    reader = OutputReader(run_id="test", stream_name="stderr")
    reader.LOG_EVERY = 3

    with caplog.at_level(logging.DEBUG, logger="privacypark.process"):
        lines = await reader.read(_FakeReader(b"x\n" * 7))

    assert lines == ["x"] * 7
    logged = [r.getMessage() for r in caplog.records]
    # occurrences 1, 3 and 6 are logged; 2, 4, 5 and 7 are suppressed
    assert sum(message.endswith(" x") for message in logged) == 3
    assert any("suppressed 4 duplicate line(s)" in message for message in logged)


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
