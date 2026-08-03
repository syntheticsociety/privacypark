"""TableDiffusion models."""

from __future__ import annotations

import inspect
import sys

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np
import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider


class TableDiffusionModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame | np.ndarray, **kwargs: Any) -> Any: ...
    def sample(self, *, n: int) -> pd.DataFrame | np.ndarray: ...


@register_provider(
    "tablediffusion",
    pixi_env="env-tablediffusion",
    nominal_encoder="OneHotEncoder",
    continuous_encoder="minmax",
    num_gpus=1.0,
)
class TableDiffusionActor(AbstractActor[TableDiffusionModelProtocol]):
    """Run TableDiffusion models."""

    COL_NUNIQUE_THRESHOLD = 50
    MODEL_PARAMS: ClassVar[dict[str, Any]] = {"mlflow_logging": False, "epoch_target": 100}

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        tablediffusion_file = __import__("tablediffusion").__file__
        if tablediffusion_file is None:
            raise ImportError("tablediffusion package has no __file__ attribute")
        sys.path.insert(0, str(Path(tablediffusion_file).parent))

        import tablediffusion.models

        return {
            "dpattentionvae": tablediffusion.models.DPattentionVAE_Synthesiser,
            "dpattentiongan": tablediffusion.models.DPattentionGAN_Synthesiser,
            "dpautogan": tablediffusion.models.DPautoGAN_Synthesiser,
            "wgan": tablediffusion.models.WGAN_Synthesiser,
            "pategan": tablediffusion.models.PATEGAN_Synthesiser,
            "saint": tablediffusion.models.SAINT_AE,
            "tablediffusion": tablediffusion.models.TableDiffusion_Synthesiser,
        }

    def get_discrete_columns(self, data: pd.DataFrame) -> list[str]:
        return [
            column
            for column in data.columns
            if (
                data[column].dtype in ("object", "category")
                or pd.api.types.is_bool_dtype(data[column])
                or (
                    pd.api.types.is_integer_dtype(data[column])
                    and data[column].nunique() < type(self).COL_NUNIQUE_THRESHOLD
                )
            )
        ]

    def fit_model(self, data: pd.DataFrame) -> TableDiffusionModelProtocol:
        model = self.get_model_instance()
        fit_params = inspect.signature(model.fit).parameters

        if "n_epochs" in self._fit_params:
            self._log_warning(
                "Ignoring n_epochs=%s in fit_params, using epoch_target=%s from model_params instead.",
                self._fit_params["n_epochs"],
                self._model_params["epoch_target"],
            )
        if "epsilon" in self._fit_params:
            self._log_warning(
                "Ignoring epsilon=%s in fit_params, using epsilon_target=%s from model_params instead.",
                self._fit_params["epsilon"],
                self._model_params["epsilon_target"],
            )

        _eps = self._model_params.get("epsilon_target")
        _epoch = self._model_params.get("epoch_target")
        self._log_info(f"Training TableDiffusion with epsilon={_eps}, epochs={_epoch}")

        kwargs: dict[str, Any] = {"n_epochs": _epoch, "epsilon": _eps}
        discrete_cols = self.get_discrete_columns(data) if "discrete_columns" in fit_params else []
        self._added_dummy = False

        if "discrete_columns" in fit_params and not discrete_cols:
            self._log_info("No discrete columns detected. Adding dummy categorical column for TableDiffusion.")
            data = data.copy()
            data["_tablediffusion_dummy_"] = "a"
            discrete_cols = ["_tablediffusion_dummy_"]
            self._added_dummy = True

        if "discrete_columns" in fit_params:
            kwargs["discrete_columns"] = discrete_cols
            self._log_info("Identified discrete columns: %s", kwargs["discrete_columns"])
        if "verbose" in fit_params:
            kwargs["verbose"] = self._fit_params.get("verbose", True)

        if "df" in fit_params:
            model.fit(data, **kwargs)
        else:
            model.fit(data.to_numpy(), **kwargs)

        self._columns = data.columns
        return model

    def generate_data(self, model: TableDiffusionModelProtocol, count: int) -> pd.DataFrame:
        self._log_info("Generating %d samples with TableDiffusion", count)
        sampled_data = model.sample(n=count)

        if isinstance(sampled_data, np.ndarray):
            sampled_data = pd.DataFrame(sampled_data, columns=self._columns)

        if self._added_dummy:
            self._log_info("Removing dummy categorical column from synthetic data")
            return sampled_data.drop(columns=["_tablediffusion_dummy_"])
        return sampled_data
