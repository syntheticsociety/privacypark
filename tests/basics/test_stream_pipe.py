import asyncio

import pytest

from privacypark.utils.stream_pipe import StreamPipe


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


async def _collect(data: bytes) -> list[str]:
    pipe = StreamPipe(run_id="test", stream_name="stdout")
    return await pipe.stream(_FakeReader(data))


@pytest.mark.asyncio
async def test_cr_then_final_text_drops_pending_cr() -> None:
    assert await _collect(b"old\rnew") == ["new"]


@pytest.mark.asyncio
async def test_cr_then_newline_commits_pending_cr() -> None:
    assert await _collect(b"old\rnew\n") == ["new"]


@pytest.mark.asyncio
async def test_cr_only_publishes_last_progress_line() -> None:
    assert await _collect(b"old\r") == ["old"]


@pytest.mark.asyncio
async def test_multiple_cr_updates_then_eof() -> None:
    assert await _collect(b"a\rb\rc") == ["c"]


@pytest.mark.asyncio
async def test_newline_with_empty_text_publishes_pending_cr() -> None:
    assert await _collect(b"progress\r\n") == ["progress"]
