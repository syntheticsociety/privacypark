import pytest

from privacypark.datatypes import WorkflowConfig


@pytest.fixture
def workflow_config() -> WorkflowConfig:
    """Create a test workflow configuration."""
    cfg = WorkflowConfig()
    cfg.settings.modules = ["test.module"]
    cfg.settings.seed = 42
    return cfg
