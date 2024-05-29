import pandas as pd
import ray


class IndHistModel:
    def fit(self, df):
        self._df = df

    def generate(self, count):
        cols = self._df.columns
        data = {
            attr: self._df[attr].sample(count, replace=True, ignore_index=True) for attr in cols
        }
        return pd.DataFrame(data, columns=cols)


class ResampleModel:
    def fit(self, df):
        self._df = df

    def generate(self, count, replace=None):
        return self._df.sample(count, replace=replace)


class HeadModel:
    def fit(self, df):
        self._df = df

    def generate(self, count):
        if count > len(self._df):
            max_msg = f"({len(self._df)} rows max)"
            raise ValueError(f"Cannot generate {count} rows {max_msg}")
        return self._df.head(count)


@ray.remote
class BuiltinActor:
    """A Ray actor for generating synthetic data using baseline models."""

    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None):
        all_models = {
            "head": HeadModel,
            "resample": ResampleModel,
            "indhist": IndHistModel,
        }

        if model_name not in all_models:
            raise ValueError(f"Model not found: {model_name}")
        self._model = all_models[model_name]
        self._model_params = model_params or {}
        self._fit_params = fit_params or {}
        self._gen_params = gen_params or {}

    def fit_and_generate(self, orig_df: pd.DataFrame, count: int):
        self._model = self._model(**self._model_params)
        self._model.fit(orig_df, **self._fit_params)

        return None, self._model.generate(count, **self._gen_params)
