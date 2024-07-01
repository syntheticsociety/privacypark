import pandas as pd
import ray

from .actor import AbstractActor


class IndHistModel:
    def fit(self, df):
        self._df = df

    def sample(self, count):
        cols = self._df.columns
        data = {
            attr: self._df[attr].sample(count, replace=True, ignore_index=True) for attr in cols
        }
        return pd.DataFrame(data, columns=cols)


class ResampleModel:
    def fit(self, df):
        self._df = df

    def sample(self, count, replace=None):
        return self._df.sample(count, replace=replace)


class HeadModel:
    def fit(self, df):
        self._df = df

    def sample(self, count):
        if count > len(self._df):
            max_msg = f"({len(self._df)} rows max)"
            raise ValueError(f"Cannot generate {count} rows {max_msg}")
        return self._df.head(count)


@ray.remote(num_cpus=1)
class BuiltinActor(AbstractActor):
    """A Ray actor for generating synthetic data using baseline models."""

    def _get_model_cls(self, model_name):
        all_models = {
            "head": HeadModel,
            "resample": ResampleModel,
            "indhist": IndHistModel,
        }

        if model_name not in all_models:
            raise ValueError(f"Model not found: {model_name}")
        
        return all_models[model_name]
