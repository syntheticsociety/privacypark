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
