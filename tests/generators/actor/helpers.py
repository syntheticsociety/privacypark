from typing import Any

import pandas as pd


def model_instance(actor):
    """Build a configured model without fitting it."""
    return actor.build_model(pd.DataFrame(), **actor._model_params)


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
