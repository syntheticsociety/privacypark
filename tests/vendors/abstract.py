from abc import ABC, abstractmethod
from io import StringIO
from typing import Any, Protocol

import pandas as pd
import pytest
import ray


def convert_df_to_csvstring(data: pd.DataFrame) -> str:
    """Convert DataFrame to CSV string."""
    return data.to_csv(index=False)


def convert_csvstring_to_df(csv_string: str) -> pd.DataFrame:
    """Convert CSV string to DataFrame."""
    return pd.read_csv(StringIO(csv_string))


class ActorProtocol(Protocol):
    """Protocol for actor classes."""

    def fit_and_generate(self, data: pd.DataFrame, count: int | None = None) -> pd.DataFrame: ...
    def fit_and_generate_csv_string(self, csv_string: str, count: int | None = None) -> str: ...
    def get_model_instance(self) -> Any: ...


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

        csv_string = ray.get(actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=count))
        return convert_csvstring_to_df(csv_string)

    def assert_valid_generation(
        self, generated_data: pd.DataFrame, expected_rows: int, expected_columns: list[str]
    ) -> None:
        """Assert that generated data has the expected structure."""
        assert len(generated_data) == expected_rows
        assert generated_data.columns.tolist() == expected_columns

    def assert_structure_preserved(self, original_data: pd.DataFrame, generated_data: pd.DataFrame) -> None:
        """Assert that generated data preserves the structure of original data."""
        assert generated_data.shape == original_data.shape
        gen_cols, orig_cols = generated_data.columns.tolist(), original_data.columns.tolist()
        assert gen_cols == orig_cols
        assert not generated_data.equals(original_data)

    def test_sampling_preserves_structure(self, actor: ActorProtocol, sample_data: pd.DataFrame):
        """Test that generated data preserves original structure but differs in content."""
        generated_data = self._get_generated_data(actor, sample_data)
        self.assert_structure_preserved(sample_data, generated_data)

    @pytest.mark.parametrize("count", [1, 10, 100, 1000])
    def test_custom_count_generation(self, actor: ActorProtocol, sample_data: pd.DataFrame, count: int):
        """Test generation with custom row counts."""
        generated_data = self._get_generated_data(actor, sample_data, count=count)
        self.assert_valid_generation(generated_data, count, sample_data.columns.tolist())

    def test_invalid_model_raises_error(self, ray_session):
        """Test that invalid model names raise appropriate errors."""
        invalid_actor = self.create_actor("nonexistent_model")

        with pytest.raises(ray.exceptions.RayTaskError, match="ModelNotFoundError"):
            ray.get(invalid_actor.get_model_instance.remote())
