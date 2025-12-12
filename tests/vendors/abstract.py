from abc import ABC, abstractmethod
from io import StringIO
from typing import Any, Protocol

import pandas as pd
import pytest
import ray

from privacypark.generators.registry import GeneratorRegistry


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


# Edge-case dataset fixture names for parametrization
# All datasets use numeric data to match post-preprocessing format
EDGE_CASE_DATASETS = [
    "data_two_continuous",
    "data_two_categorical",
    "data_mixed_types",
    "data_continuous_with_mode",
    "data_many_categories",
]


class AbstractActorTest(ABC):
    """Abstract base class for testing actors with edge-case datasets."""

    generator_method: str = "fit_and_generate"

    @property
    @abstractmethod
    def provider(self) -> str:
        """Return the provider name (e.g., 'sdv', 'synthcity')."""
        ...

    @pytest.fixture
    @abstractmethod
    def actor(self, ray_session) -> ActorProtocol: ...

    def create_actor(
        self, model_name: str, model_params: dict[str, Any] | None = None, fit_params: dict[str, Any] | None = None
    ) -> ActorProtocol:
        """Create actor instance with specified parameters."""
        full_model_name = f"{self.provider}:{model_name}"
        return GeneratorRegistry.get_model(
            full_model_name,
            model_params=model_params or {},
            fit_params=fit_params or {},
        )

    def _get_generated_data(self, actor: ActorProtocol, data: pd.DataFrame, count: int | None = None) -> pd.DataFrame:
        """Helper to get generated data using the configured method."""
        if self.generator_method == "fit_and_generate":
            return ray.get(actor.fit_and_generate.remote(data, count=count))

        csv_string = ray.get(actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(data), count=count))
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

    @pytest.mark.parametrize("dataset_name", EDGE_CASE_DATASETS)
    def test_edge_case_datasets(self, actor: ActorProtocol, dataset_name: str, request: pytest.FixtureRequest) -> None:
        """Test generation on each edge-case dataset."""
        data = request.getfixturevalue(dataset_name)
        generated_data = self._get_generated_data(actor, data)
        self.assert_structure_preserved(data, generated_data)

    @pytest.mark.parametrize("count", [10, 100, 500])
    def test_custom_count_generation(self, actor: ActorProtocol, data_two_continuous: pd.DataFrame, count: int) -> None:
        """Test generation with custom row counts."""
        generated_data = self._get_generated_data(actor, data_two_continuous, count=count)
        self.assert_valid_generation(generated_data, count, data_two_continuous.columns.tolist())

    def test_invalid_model_raises_error(self, ray_session) -> None:
        """Test that invalid model names raise appropriate errors."""
        invalid_actor = self.create_actor("nonexistent_model")

        with pytest.raises(ray.exceptions.RayTaskError, match="ModelNotFoundError"):
            ray.get(invalid_actor.get_model_instance.remote())
