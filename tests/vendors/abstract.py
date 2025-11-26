from abc import ABC, abstractmethod
from io import StringIO
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pytest
import ray

from privacypark.core.exceptions import ModelNotFoundError


def convert_df_to_csvstring(data: pd.DataFrame) -> str:
    """Convert DataFrame to CSV string."""
    buffer = StringIO()
    data.to_csv(buffer, index=False)
    return buffer.getvalue()


def convert_csvstring_to_df(csv_string: str) -> pd.DataFrame:
    """Convert CSV string to DataFrame."""
    return pd.read_csv(StringIO(csv_string))


class ActorProtocol(Protocol):
    """Protocol for actor classes."""

    def fit_and_generate(self, data: pd.DataFrame, count: int | None = None) -> pd.DataFrame: ...
    def fit_and_generate_csv_string(self, csv_string: str, count: int | None = None) -> str: ...
    def get_model_instance(self) -> Any: ...


@pytest.fixture(scope="session")
def ray_session():
    """Initialize Ray once per test session."""
    import os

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


class AbstractActorTest(ABC):
    """Abstract base class for testing actors."""

    runtime_env: dict[str, Any] = {}
    num_gpus: float = 0.5
    generator_method: str = "fit_and_generate"

    @property
    @abstractmethod
    def actor_class(self) -> type: ...

    @pytest.fixture
    @abstractmethod
    def actor(self, ray_session) -> ActorProtocol: ...

    def create_actor(
        self, model_name: str, model_params: dict[str, Any] | None = None, fit_params: dict[str, Any] | None = None
    ) -> ActorProtocol:
        """Create actor instance with specified parameters."""
        return self.actor_class.options(num_gpus=self.num_gpus, runtime_env=self.runtime_env).remote(
            model_name, model_params=model_params or {}, fit_params=fit_params or {}
        )

    def _get_generated_data(
        self, actor: ActorProtocol, sample_data: pd.DataFrame, count: int | None = None
    ) -> pd.DataFrame:
        """Helper to get generated data using the configured method."""
        if self.generator_method == "fit_and_generate":
            return ray.get(actor.fit_and_generate.remote(sample_data, count=count))

        csv_string = ray.get(
            actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=count)
        )
        return convert_csvstring_to_df(csv_string)

    def test_sampling_preserves_structure(self, actor: ActorProtocol, sample_data: pd.DataFrame):
        """Test that generated data preserves original structure but differs in content."""
        generated_data = self._get_generated_data(actor, sample_data)

        assert isinstance(generated_data, pd.DataFrame)
        assert generated_data.shape == sample_data.shape
        assert list(generated_data.columns) == list(sample_data.columns)
        assert not generated_data.equals(sample_data)

    @pytest.mark.parametrize("count", [1, 10, 100, 1000])
    def test_custom_count_generation(self, actor: ActorProtocol, sample_data: pd.DataFrame, count: int):
        """Test generation with custom row counts."""
        generated_data = self._get_generated_data(actor, sample_data, count=count)

        assert isinstance(generated_data, pd.DataFrame)
        assert generated_data.shape[0] == count
        assert list(generated_data.columns) == list(sample_data.columns)

    def test_invalid_model_raises_error(self, ray_session):
        """Test that invalid model names raise appropriate errors."""
        invalid_actor = self.create_actor("nonexistent_model")

        with pytest.raises(ModelNotFoundError, match="Model not found: nonexistent_model"):
            ray.get(invalid_actor.get_model_instance.remote())
