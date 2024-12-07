import pandas as pd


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
            msg = f"Cannot generate {count} rows ({len(self._df)} rows max)"
            raise ValueError(msg)
        return self._df.head(count)

