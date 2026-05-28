"""Streaming pipe utilities for processing subprocess output."""

from __future__ import annotations

import codecs
import logging

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import asyncio

    from privacypark.utils.resources import ResourcePool


process_log = logging.getLogger("privacypark.process")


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
        resource_pool: ResourcePool | None = None,
    ) -> None:
        self.run_id = run_id
        self.stream_name = stream_name
        self.resource_pool = resource_pool
        self.lines: list[str] = []
        self._buffer = bytearray()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending_cr_line: str | None = None

    def _publish(self, line: str) -> None:
        """Add a line to output, notify monitor, and log it."""
        line = line.rstrip()
        if not line:
            return

        self.lines.append(line)

        if self.resource_pool is not None and self.resource_pool.monitor is not None:
            self.resource_pool.monitor.append_process_log(
                run_id=self.run_id,
                stream=self.stream_name,
                line=line,
            )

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

    def _find_separator(self) -> tuple[int, int] | None:
        """Find the next newline or carriage return in the buffer.

        Returns:
            Tuple of (position, separator_byte) or None if no separator found.
        """
        nl_pos = self._buffer.find(b"\n")
        cr_pos = self._buffer.find(b"\r")

        if nl_pos == -1 and cr_pos == -1:
            return None
        if nl_pos == -1:
            return (cr_pos, b"\r"[0])
        if cr_pos == -1:
            return (nl_pos, b"\n"[0])
        return (cr_pos, b"\r"[0]) if cr_pos < nl_pos else (nl_pos, b"\n"[0])

    def _handle_separator(self, sep: int, raw_record: bytes) -> None:
        """Handle a separator character, updating pending state or publishing."""
        text = self._decode(raw_record).rstrip()

        if sep == b"\r"[0]:
            # Carriage return replaces the current terminal line.
            self._pending_cr_line = text or None
        elif sep == b"\n"[0]:
            # Newline commits the current visible line.
            if text:
                self._publish(text)
            elif self._pending_cr_line is not None:
                self._publish(self._pending_cr_line)
            self._pending_cr_line = None

    def _flush_remaining(self) -> None:
        """Flush any remaining buffered data at end of stream."""
        if self._buffer:
            text = self._decode(bytes(self._buffer), final=True).rstrip()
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

            self._buffer.extend(chunk)

            while True:
                sep_info = self._find_separator()
                if sep_info is None:
                    break

                split_pos, sep = sep_info
                raw_record = bytes(self._buffer[:split_pos])
                del self._buffer[: split_pos + 1]
                self._handle_separator(sep, raw_record)

            # Hard guard against unbounded output with no separators.
            if len(self._buffer) >= self.MAX_RECORD_BYTES:
                raw_record = bytes(self._buffer)
                self._buffer.clear()
                self._flush_unterminated_record(raw_record)

        self._flush_remaining()

        # If the process ended after CR-only updates, preserve final visible state.
        if self._pending_cr_line is not None:
            self._publish(self._pending_cr_line)

        return self.lines
