import os

import numpy as np
import pandas as pd
import pytest
import ray


@pytest.fixture(scope="session")
def ray_session():
    """Initialize Ray once per test session."""
    if not ray.is_initialized():
        os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'
        ray.init(ignore_reinit_error=True)
    yield
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Generate deterministic sample DataFrame for testing."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({col: rng.integers(0, 10, size=100) for col in "abcd"})


@pytest.fixture
def sample_domain() -> dict[str, dict[str, str]]:
    """Generate sample domain configuration for testing."""
    return {
        "features": {
            "a": "continuous",
            "b": "ordinal",
            "c": "nominal",
            "d": "ordinal",
        }
    }
