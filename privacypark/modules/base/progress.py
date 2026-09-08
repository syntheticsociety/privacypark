"""Progress tracking dataclasses for modules."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass
class TaskProgress:
    """Task progress tracking."""

    _ICONS: ClassVar[tuple[tuple[str, str, str], ...]] = (
        ("success", "✓", "green"),
        ("failure", "✗", "red"),
        ("running", "⋯", "yellow"),
    )

    success: int
    failure: int
    running: int
    total: int

    def format_status(self, *, rich: bool = True) -> str:
        """Format status string with icons; `rich=True` wraps each count in Rich color markup."""
        parts = []
        for attr, icon, color in self._ICONS:
            count = getattr(self, attr)
            if count > 0:
                parts.append(f"[{color}]{icon}{count}[/{color}]" if rich else f"{icon}{count}")
        return " ".join(parts)

    @property
    def is_complete(self) -> bool:
        return self.success + self.failure == self.total

    @property
    def has_failures(self) -> bool:
        return self.failure > 0
