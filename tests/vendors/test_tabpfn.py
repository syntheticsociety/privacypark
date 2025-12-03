import pandas as pd
import pytest
import ray

from privacypark.generators.actor import TabPFNActor

from .abstract import AbstractActorTest, sample_data, ray_session


class TestTabPFNActor(AbstractActorTest):
    """Test suite for TabPFNActor."""

    runtime_env: dict = {"pixi": {"env": "env-tabpfn"}}
    actor_class = TabPFNActor
    num_gpus = 0.5  # Use half a GPU as specified in the actor definition

    @pytest.fixture
    def actor(self, ray_session):
        return self.create_actor("tabpfn_unsupervised")

    @pytest.mark.parametrize("count", [1, 10, 100])
    def test_generates_correct_rows_columns(self, actor, sample_data, count):
        """Test that the generated data has the correct number of rows."""
        data = ray.get(actor.fit_and_generate.remote(sample_data, count=count))

        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == list(sample_data.columns)
        assert len(data) == count

    def test_invalid_model(self):
        """Test that an invalid model name raises ModelNotFoundError."""
        actor_invalid = self.create_actor("invalid_model")
        with pytest.raises(ray.exceptions.RayTaskError) as exc_info:
            ray.get(actor_invalid.get_model_instance.remote())
        assert "ModelNotFoundError" in str(exc_info.value)
