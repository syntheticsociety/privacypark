from typing import Any

import pandas as pd


class MockModel:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init_args = args
        self.init_kwargs = kwargs
        self.fit_kwargs = {}

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> "MockModel":
        self.fit_kwargs = kwargs
        return self

    def sample(self, count: int, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame({"synth_col": range(count)})
