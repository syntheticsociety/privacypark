"""Read and split process output."""

from __future__ import annotations

import codecs
import logging
import re

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import asyncio


process_log = logging.getLogger("privacypark.process")
_LINE_BREAKS = re.compile(rb"([\r\n])")


class OutputReader:
    """Split output into lines and keep the latest carriage-return update."""

    READ_SIZE = 64 * 1024
    MAX_LINE_BYTES = 1024 * 1024

    def __init__(self, run_id: str, stream_name: str) -> None:
        self.run_id = run_id
        self.stream_name = stream_name
        self.lines: list[str] = []
        self._buffer = b""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending_line: str | None = None

    def _add_line(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return

        self.lines.append(line)

        process_log.debug("[%s][%s] %s", self.run_id, self.stream_name, line)

    def _decode(self, raw: bytes, *, final: bool = False) -> str:
        return self._decoder.decode(raw, final=final)

    def _flush_long_line(self, data: bytes) -> None:
        text = self._decode(data).rstrip()
        if text:
            self._add_line(text)
        self._pending_line = None

    def _handle_separator(self, separator: bytes, data: bytes) -> None:
        text = self._decode(data).rstrip()

        if separator == b"\r":
            self._pending_line = text or None
        else:
            if text:
                self._add_line(text)
            elif self._pending_line is not None:
                self._add_line(self._pending_line)
            self._pending_line = None

    def _flush_buffer(self) -> None:
        text = self._decode(self._buffer, final=True).rstrip()
        if text:
            self._add_line(text)
            self._pending_line = None

    async def read(self, output: asyncio.StreamReader | None) -> list[str]:
        if output is None:
            return self.lines

        while True:
            chunk = await output.read(self.READ_SIZE)

            if not chunk:
                break

            parts = _LINE_BREAKS.split(self._buffer + chunk)
            self._buffer = parts.pop()
            for data, separator in zip(parts[::2], parts[1::2], strict=True):
                self._handle_separator(separator, data)

            # Limit memory when output has no line breaks.
            if len(self._buffer) >= self.MAX_LINE_BYTES:
                data, self._buffer = self._buffer, b""
                self._flush_long_line(data)

        self._flush_buffer()

        if self._pending_line is not None:
            self._add_line(self._pending_line)

        return self.lines
