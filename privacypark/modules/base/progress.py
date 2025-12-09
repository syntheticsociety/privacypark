"""Progress tracking dataclasses for modules."""

from dataclasses import dataclass


@dataclass
class TaskProgress:
    """Task progress tracking."""

    success: int
    failure: int
    running: int
    total: int

    def format_status(self) -> str:
        """Format status string with colored icons."""
        parts = []
        if self.success > 0:
            parts.append(f"[green]✓{self.success}[/green]")
        if self.failure > 0:
            parts.append(f"[red]✗{self.failure}[/red]")
        if self.running > 0:
            parts.append(f"[yellow]⋯{self.running}[/yellow]")
        return " ".join(parts)

    def format_status_plain(self) -> str:
        """Format status string with plain text icons (no markup)."""
        parts = []
        if self.success > 0:
            parts.append(f"✓{self.success}")
        if self.failure > 0:
            parts.append(f"✗{self.failure}")
        if self.running > 0:
            parts.append(f"⋯{self.running}")
        return " ".join(parts)

    @property
    def is_complete(self) -> bool:
        return self.success + self.failure == self.total

    @property
    def has_failures(self) -> bool:
        return self.failure > 0
