from abc import ABC, abstractmethod
import io
import os

import numpy as np
import pandas as pd
import pytest
import ray

from privacypark.core.exceptions import ModelNotFoundError


def convert_df_to_csvstring(data):
    csv_buffer = io.StringIO()
    data.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()

def convert_csvstring_to_df(csv_string):
    return pd.read_csv(io.StringIO(csv_string))

@pytest.mark.xdist_group("ray")
@pytest.fixture
def ray_init():
    """ Initialize Ray once per test session. """
    os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'
    ray.init(ignore_reinit_error=True, num_cpus=4, num_gpus=1)
    yield
    ray.shutdown()


@pytest.fixture(scope="class")
def sample_data() -> pd.DataFrame:
    """Generate sample DataFrame for testing.

    Returns:
        pd.DataFrame: Sample data with random integer columns.
    """
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "a": rng.integers(0, 10, size=100),
        "b": rng.integers(0, 10, size=100),
        "c": rng.integers(0, 10, size=100),
        "d": rng.integers(0, 10, size=100),
    })


@pytest.fixture(scope="class")
def sample_domain() -> dict:
    """Generate sample domain configuration for testing.

    Returns:
        dict: Domain configuration for the sample data.
    """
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

    RUNTIME_ENV:dict = {}
    NUM_GPUS = 0.5
    # Default method to use for generation in tests
    GENERATOR_METHOD = "fit_and_generate"

    @property
    @abstractmethod
    def ACTOR_CLASS(self):  # noqa: N802
        pass

    @pytest.fixture
    @abstractmethod
    def actor(self, ray_init):
        pass

    def create_actor(self, model_name, model_params=None, fit_params=None):
        model_params = model_params or {}
        fit_params = fit_params or {}
        return self.ACTOR_CLASS.options(num_gpus=self.NUM_GPUS, runtime_env=self.RUNTIME_ENV).remote(
            model_name,
            model_params=model_params,
            fit_params=fit_params
        )

    def test_sampling_same_shape(self, actor, sample_data):
        if self.GENERATOR_METHOD == "fit_and_generate":
            data_remote = actor.fit_and_generate.remote(sample_data, count=None)
            data = ray.get(data_remote)
        else:
            data_remote = actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=None)
            csv_string = ray.get(data_remote)
            data = convert_csvstring_to_df(csv_string)

        assert isinstance(data, pd.DataFrame)
        assert data.shape == sample_data.shape
        assert list(data.columns) == list(sample_data.columns)
        assert not data.equals(sample_data)

    @pytest.mark.parametrize("count", [1, 10, 100, 1000])
    def test_shape(self, actor, sample_data, count):
        if self.GENERATOR_METHOD == "fit_and_generate":
            data_remote = actor.fit_and_generate.remote(sample_data, count=count)
            data = ray.get(data_remote)
        else:
            data_remote = actor.fit_and_generate_csv_string.remote(convert_df_to_csvstring(sample_data), count=count)
            csv_string = ray.get(data_remote)
            data = convert_csvstring_to_df(csv_string)

        assert isinstance(data, pd.DataFrame)
        assert data.shape[0] == count
        assert list(data.columns) == list(sample_data.columns)

    def test_invalid_model(self, ray_init):
        actor_invalid = self.create_actor("invalid_model", {})
        with pytest.raises(ModelNotFoundError) as exc_info:
            ray.get(actor_invalid.get_model_instance.remote())
        assert "Model not found: invalid_model" in str(exc_info.value)
