import os

import pytest
import ray

from privacypark.datatypes import WorkflowConfig


@pytest.fixture
def workflow_config() -> WorkflowConfig:
    """Create a test workflow configuration."""
    cfg = WorkflowConfig()
    cfg.settings.modules = ["test.module"]
    cfg.settings.seed = 42
    return cfg


@pytest.fixture(scope="session")
def ray_init() -> None:
    """Initialize Ray for tests."""
    if not ray.is_initialized():
        os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'
        ray.init(local_mode=True, num_cpus=1)
    yield
    if ray.is_initialized():
        ray.shutdown()
