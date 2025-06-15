"""Simple builtin models for synthetic data generation."""

import pandas as pd


class IndHistModel:
    """Independent histograms model."""

    def fit(self, df: pd.DataFrame):
        self._df = df

    def sample(self, count: int):
        cols = self._df.columns
        data = {attr: self._df[attr].sample(count, replace=True, ignore_index=True) for attr in cols}
        return pd.DataFrame(data, columns=cols)


class ResampleModel:
    """Simple resampling model."""

    def fit(self, df: pd.DataFrame):
        self._df = df

    def sample(self, count: int, *, replace: bool = False):
        return self._df.sample(count, replace=replace)


class HeadModel:
    """Returns the first N rows of the original data."""

    def fit(self, df: pd.DataFrame):
        self._df = df

    def sample(self, count: int):
        if count > len(self._df):
            msg = f"Cannot generate {count} rows ({len(self._df)} rows max)"
            raise ValueError(msg)
        return self._df.head(count)
