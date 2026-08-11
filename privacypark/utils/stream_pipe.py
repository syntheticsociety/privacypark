"""Read and split process output."""

from __future__ import annotations

import codecs
import logging
import re

from collections import deque
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import asyncio

    from pathlib import Path
    from typing import TextIO


process_log = logging.getLogger("privacypark.process")

_LINE_BREAKS = re.compile(rb"([\r\n])")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# Broad regex for common timestamps
_TIMESTAMP_PREFIX = re.compile(r"^(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}:|\[\d{4}-\d{2}-\d{2}T[\d:.+-]+\])")
# Anything that varies from a run to another (step counters, losses, durations, pids, etc.).
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:0[xX][0-9a-fA-F]+|\d[\d_]*(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def _dedup_key(line: str) -> str:
    return _NUMBER.sub("<N>", _TIMESTAMP_PREFIX.sub("", line))


class OutputReader:
    """Split output into lines and keep the latest carriage-return update."""

    READ_SIZE = 64 * 1024
    MAX_LINE_BYTES = 1024 * 1024
    LOG_EVERY = 100  # A repeated line is re-logged every this many occurrences
    KEEP_LINES = 200  # Keep only the last 200 lines in memory

    def __init__(
        self,
        run_id: str,
        stream_name: str,
        *,
        log_path: Path | None = None,
        mark_prefix: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.stream_name = stream_name
        self.lines: deque[str] = deque(maxlen=self.KEEP_LINES)
        self.marked: list[str] = []
        self._mark_prefix = mark_prefix
        self._log_path = log_path
        self._log_file: TextIO | None = None
        self._buffer = b""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending_line: str | None = None
        self._seen: dict[str, int] = {}
        self._suppressed = 0

    def _add_line(self, line: str) -> None:
        line = _ANSI.sub("", line).rstrip()
        if not line:
            return

        if self._log_file is not None:
            self._log_file.write(f"{line}\n")
        self.lines.append(line)
        if self._mark_prefix is not None and line.startswith(self._mark_prefix):
            self.marked.append(line)

        # Deduplicate similar lines to avoid spamming the log with repeated messages
        key = _dedup_key(line)
        count = self._seen[key] = self._seen.get(key, 0) + 1
        if count == 1:
            process_log.debug("[%s][%s] %s", self.run_id, self.stream_name, line)
        elif count % self.LOG_EVERY == 0:
            process_log.debug("[%s][%s] %s [repeated %dx]", self.run_id, self.stream_name, line, count)
        else:
            self._suppressed += 1

    def _summarize(self) -> None:
        if self._suppressed:
            process_log.debug(
                "[%s][%s] suppressed %d repeat(s) of %d recurring line(s); see the worker log for all of them",
                self.run_id,
                self.stream_name,
                self._suppressed,
                sum(1 for count in self._seen.values() if count > 1),
            )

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

    async def read(self, output: asyncio.StreamReader | None) -> deque[str]:
        if output is None:
            return self.lines

        if self._log_path is not None:
            self._log_file = self._log_path.open("a", encoding="utf-8", buffering=1)
        try:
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

            self._summarize()
        finally:
            if self._log_file is not None:
                self._log_file.close()

        return self.lines
