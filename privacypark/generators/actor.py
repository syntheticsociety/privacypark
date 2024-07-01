from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from privacypark.utils import checkpoint, deterministic


class AbstractActor(ABC):
    """
    Extensible class for generating synthetic data using any model.
    """

    def __init__(self, model_name: str, model_params=None, fit_params=None, gen_params=None):
        self._model_name = model_name
        self._model_params = model_params or {}
        self._fit_params = fit_params or {}
        self._gen_params = gen_params or {}

        self._model_cls = self._get_model_cls(model_name)

    @abstractmethod
    def _get_model_cls(self, model_name: str):
        pass

    def get_model_instance(self):
        return self._model_cls(**self._model_params)

    def fit_model(self, data: pd.DataFrame):
        model = self.get_model_instance()
        model.fit(data, **self._fit_params)
        return model

    def generate_data(self, model, count: int):
        return model.sample(count, **self._gen_params)

    @deterministic
    @checkpoint(track="output_file_path")
    def fit_and_generate(
        self, data: Path | pd.DataFrame, count: int, output_file_path: (str | Path | None) = None,
        _random_seed_offset: int = 0,
        _checkpoint: str = None,
    ) -> pd.DataFrame | None:
        if isinstance(data, Path):
            data = pd.read_csv(data)

        if count is None:
            count = data.shape[0]

        model = self.fit_model(data)
        synth_df = self.generate_data(model, count)

        if output_file_path:
            synth_df.to_csv(output_file_path, index=False)
        else:
            return synth_df
