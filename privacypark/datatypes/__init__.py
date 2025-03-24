"""Data types for privacypark."""

# Import domain configuration
from .domain import DomainConfig

# Import workflow configuration
from .workflow import Generator, WorkflowConfig


__all__ = ["DomainConfig", "Generator", "WorkflowConfig"]
