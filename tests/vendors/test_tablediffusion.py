import pandas as pd
import pytest
import ray

from privacypark.generators.actor import TableDiffusionActor

from .abstract import (
    AbstractActorTest,
    convert_csvstring_to_df,
    convert_df_to_csvstring,
    ray_session,
    sample_data,
)


class TestTableDiffusionActor(AbstractActorTest):
    """Test suite for TableDiffusionActor."""

    runtime_env: dict = {"pixi": {"env": "env-tablediffusion"}}
    actor_class = TableDiffusionActor
    num_gpus = 1.0
    # Use CSV string method to avoid NumPy serialization issues between environments
    generator_method = "fit_and_generate_csv_string"

    @pytest.fixture
    def actor(self, ray_session):
        """Create a TableDiffusion actor with minimal epochs for testing."""
        return self.create_actor(
            "tablediffusion",
            model_params={"epoch_target": 2, "epsilon_target": 1.0},
        )

    @pytest.mark.parametrize("model_name", ["tablediffusion", "wgan", "pategan"])
    def test_different_models(self, sample_data, model_name):
        """Test different TableDiffusion model variants."""
        actor = self.create_actor(
            model_name,
            model_params={"epoch_target": 2, "epsilon_target": 1.0},
        )
        # Use CSV string method to avoid NumPy serialization issues
        data_remote = actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=50)
        csv_string = ray.get(data_remote)
        data = convert_csvstring_to_df(csv_string)

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (50, 4)
        assert list(data.columns) == list(sample_data.columns)

    @pytest.mark.parametrize("epsilon_target", [0.5, 1.0, 5.0])
    def test_different_epsilons(self, sample_data, epsilon_target):
        """Test TableDiffusion with different epsilon values."""
        actor = self.create_actor(
            "tablediffusion",
            model_params={"epoch_target": 2, "epsilon_target": epsilon_target},
        )
        # Use CSV string method to avoid NumPy serialization issues
        data_remote = actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=100)
        csv_string = ray.get(data_remote)
        data = convert_csvstring_to_df(csv_string)

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (100, 4)
        assert list(data.columns) == list(sample_data.columns)

    def test_minimal_epochs(self, sample_data):
        """Test that TableDiffusion works with minimal epochs for fast testing."""
        actor = self.create_actor(
            "tablediffusion",
            model_params={"epoch_target": 1, "epsilon_target": 1.0},
        )
        # Use CSV string method to avoid NumPy serialization issues
        data_remote = actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=10)
        csv_string = ray.get(data_remote)
        data = convert_csvstring_to_df(csv_string)

        assert isinstance(data, pd.DataFrame)
        assert data.shape == (10, 4)
        assert list(data.columns) == list(sample_data.columns)

    def test_invalid_model(self):
        """Test that an invalid model name raises ModelNotFoundError."""
        actor_invalid = self.create_actor(
            "invalid_model",
            model_params={"epoch_target": 2, "epsilon_target": 1.0},
        )
        with pytest.raises(ray.exceptions.RayTaskError) as exc_info:
            ray.get(actor_invalid.get_model_instance.remote())
        assert "ModelNotFoundError" in str(exc_info.value)
