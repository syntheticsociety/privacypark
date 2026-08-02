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


async def _collect(data: bytes, *, chunk_size: int = 4) -> list[str]:
    pipe = StreamPipe(run_id="test", stream_name="stdout")
    return await pipe.stream(_FakeReader(data, chunk_size=chunk_size))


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


@pytest.mark.asyncio
async def test_crlf_split_across_chunks() -> None:
    assert await _collect(b"progress\r\n", chunk_size=1) == ["progress"]


@pytest.mark.asyncio
async def test_utf8_character_split_across_chunks() -> None:
    assert await _collect("café\n".encode(), chunk_size=1) == ["café"]


@pytest.mark.asyncio
async def test_empty_records_are_dropped() -> None:
    assert await _collect(b"\nfirst\n\nsecond\n") == ["first", "second"]


@pytest.mark.asyncio
async def test_incomplete_oversized_utf8_record_is_flushed() -> None:
    pipe = StreamPipe(run_id="test", stream_name="stdout")
    pipe.MAX_RECORD_BYTES = 1

    assert await pipe.stream(_FakeReader(b"\xc3", chunk_size=1)) == ["�"]


@pytest.mark.asyncio
async def test_published_lines_are_forwarded_to_monitor(mocker) -> None:
    monitor = mocker.Mock()
    pipe = StreamPipe(run_id="run", stream_name="stderr", monitor=monitor)

    assert await pipe.stream(_FakeReader(b"failure\n")) == ["failure"]
    monitor.append_process_log.assert_called_once_with(run_id="run", stream="stderr", line="failure")
