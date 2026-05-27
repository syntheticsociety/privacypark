from abc import ABC, abstractmethod
from typing import Any, Protocol

import pandas as pd
import pytest

from privacypark.core.exceptions import ModelNotFoundError
from privacypark.generators import actor as actor_module
from privacypark.generators.registry import GeneratorRegistry


class ActorProtocol(Protocol):
    """Protocol for actor classes."""

    def fit_and_generate(self, data: pd.DataFrame, count: int | None = None) -> pd.DataFrame: ...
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

    @property
    @abstractmethod
    def provider(self) -> str:
        """Return the provider name (e.g., 'sdv', 'synthcity')."""
        ...

    @pytest.fixture
    @abstractmethod
    def actor(self) -> ActorProtocol: ...

    def create_actor(
        self, model_name: str, model_params: dict[str, Any] | None = None, fit_params: dict[str, Any] | None = None
    ) -> ActorProtocol:
        """Create an actor instance directly from the registry metadata."""
        provider_config, resolved_model = GeneratorRegistry.resolve_provider(f"{self.provider}:{model_name}")
        actor_class = getattr(actor_module, provider_config.actor_class_name)
        return actor_class(
            resolved_model,
            model_params=model_params or {},
            fit_params=fit_params or {},
        )

    def _get_generated_data(self, actor: ActorProtocol, data: pd.DataFrame, count: int | None = None) -> pd.DataFrame:
        """Helper to fit and generate synthetic data."""
        return actor.fit_and_generate(data, count=count)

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

    def test_invalid_model_raises_error(self) -> None:
        """Test that invalid model names raise appropriate errors."""
        invalid_actor = self.create_actor("nonexistent_model")

        with pytest.raises(ModelNotFoundError):
            invalid_actor.get_model_instance()
