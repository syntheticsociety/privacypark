"""Streaming pipe utilities for processing subprocess output."""

from __future__ import annotations

import codecs
import logging
import re

from typing import TYPE_CHECKING

from privacypark.utils.resources import NULL_RUNTIME_MONITOR, NullRuntimeMonitor


if TYPE_CHECKING:
    import asyncio

    from privacypark.ui.runtime import RuntimeMonitor


process_log = logging.getLogger("privacypark.process")
_SEPARATORS = re.compile(rb"([\r\n])")


class StreamPipe:
    """Handles streaming output from a subprocess, including progress bar handling.

    Progress bars use `\r` (carriage return) to update the same terminal line.
    This class tracks pending `\r` lines and publishes them when a newline is
    encountered or when the stream ends.
    """

    CHUNK_SIZE = 64 * 1024
    MAX_RECORD_BYTES = 1024 * 1024

    def __init__(
        self,
        run_id: str,
        stream_name: str,
        monitor: RuntimeMonitor | NullRuntimeMonitor | None = None,
    ) -> None:
        self.run_id = run_id
        self.stream_name = stream_name
        self.monitor = monitor if monitor is not None else NULL_RUNTIME_MONITOR
        self.lines: list[str] = []
        self._buffer = b""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending_cr_line: str | None = None

    def _publish(self, line: str) -> None:
        """Add a line to output, notify monitor, and log it."""
        line = line.rstrip()
        if not line:
            return

        self.lines.append(line)

        self.monitor.append_process_log(run_id=self.run_id, stream=self.stream_name, line=line)

        process_log.debug("[%s][%s] %s", self.run_id, self.stream_name, line)

    def _decode(self, raw: bytes, *, final: bool = False) -> str:
        """Decode bytes to string using the incremental UTF-8 decoder."""
        return self._decoder.decode(raw, final=final)

    def _flush_unterminated_record(self, raw: bytes) -> None:
        """Publish an oversized record that has no newline or carriage return."""
        text = self._decode(raw).rstrip()
        if text:
            self._publish(text)
        self._pending_cr_line = None

    def _handle_separator(self, separator: bytes, raw_record: bytes) -> None:
        """Handle a separator character, updating pending state or publishing."""
        text = self._decode(raw_record).rstrip()

        if separator == b"\r":
            # Carriage return replaces the current terminal line.
            self._pending_cr_line = text or None
        else:
            # Newline commits the current visible line.
            if text:
                self._publish(text)
            elif self._pending_cr_line is not None:
                self._publish(self._pending_cr_line)
            self._pending_cr_line = None

    def _flush_remaining(self) -> None:
        """Flush any remaining buffered data at end of stream."""
        text = self._decode(self._buffer, final=True).rstrip()
        if text:
            self._publish(text)
            self._pending_cr_line = None

    async def stream(self, pipe: asyncio.StreamReader | None) -> list[str]:
        """Stream all output from the pipe.

        Args:
            pipe: The asyncio StreamReader to read from, or None.

        Returns:
            List of decoded log lines.
        """
        if pipe is None:
            return self.lines

        while True:
            chunk = await pipe.read(self.CHUNK_SIZE)

            if not chunk:
                break

            records = _SEPARATORS.split(self._buffer + chunk)
            self._buffer = records.pop()
            for raw_record, separator in zip(records[::2], records[1::2], strict=True):
                self._handle_separator(separator, raw_record)

            # Hard guard against unbounded output with no separators.
            if len(self._buffer) >= self.MAX_RECORD_BYTES:
                raw_record, self._buffer = self._buffer, b""
                self._flush_unterminated_record(raw_record)

        self._flush_remaining()

        # If the process ended after CR-only updates, preserve final visible state.
        if self._pending_cr_line is not None:
            self._publish(self._pending_cr_line)

        return self.lines
