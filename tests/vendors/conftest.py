import os

import numpy as np
import pandas as pd
import pytest
import ray


N_SAMPLES = 200


@pytest.fixture(scope="session")
def ray_session():
    """Initialize Ray once per test session."""
    if not ray.is_initialized():
        os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'
        os.environ["TQDM_DISABLE"] = "1"
        ray.init(ignore_reinit_error=True, logging_level="ERROR")
    yield
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture
def data_two_continuous() -> pd.DataFrame:
    """Two continuous float features in [0, 1] (simulates post-minmax scaling)."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({"X": rng.uniform(0, 1, N_SAMPLES), "Y": rng.uniform(0, 1, N_SAMPLES)})


@pytest.fixture
def data_two_categorical() -> pd.DataFrame:
    """Two categorical integer features (simulates post-ordinal encoding)."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({"A": rng.integers(0, 5, N_SAMPLES), "B": rng.integers(0, 3, N_SAMPLES)})


@pytest.fixture
def data_mixed_types() -> pd.DataFrame:
    """One continuous [0,1] and one categorical integer feature."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({"continuous": rng.uniform(0, 1, N_SAMPLES), "categorical": rng.integers(0, 5, N_SAMPLES)})


@pytest.fixture
def data_continuous_with_mode() -> pd.DataFrame:
    """Two continuous features in [0, 1] with ~20% values at mode -1 (mixed-type column)."""
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1, N_SAMPLES)
    y = rng.uniform(0, 1, N_SAMPLES)
    mode_mask = rng.random(N_SAMPLES) < 0.2
    x[mode_mask] = -1
    y[mode_mask] = -1
    return pd.DataFrame({"X": x, "Y": y})


@pytest.fixture
def data_many_categories() -> pd.DataFrame:
    """Two categorical features with many categories (simulates post-ordinal encoding)."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({"A": rng.integers(0, 20, N_SAMPLES), "B": rng.integers(0, 15, N_SAMPLES)})
