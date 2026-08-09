"""TableDiffusion models."""

from __future__ import annotations

import inspect
import sys

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from privacypark.generators.actors.base import AbstractActor, reject_missing_values
from privacypark.generators.devices import cuda_available
from privacypark.generators.registry import register_provider


_EPSILON_UNSET = object()


class TableDiffusionModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame | np.ndarray, **kwargs: Any) -> Any: ...
    def sample(self, *, n: int) -> pd.DataFrame | np.ndarray: ...


@register_provider(
    "tablediffusion",
    pixi_env="env-tablediffusion",
    cpu_pixi_env="env-tablediffusion-cpu",
    nominal_encoder="OneHotEncoder",
    continuous_encoder="minmax",
    num_gpus=1.0,
)
class TableDiffusionActor(AbstractActor[TableDiffusionModelProtocol]):
    """Run TableDiffusion models."""

    COL_NUNIQUE_THRESHOLD = 50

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
            "tablediffusion": tablediffusion.models.TableDiffusion_Synthesiser,
        }

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        reject_missing_values(data, "TableDiffusion")
        return super().prepare_data(data)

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

    def build_model(
        self,
        data: pd.DataFrame,
        *,
        epoch_target: int = 100,
        mlflow_logging: bool = False,
        **model_params: Any,
    ) -> TableDiffusionModelProtocol:
        # Keep epoch and epsilon for the later fitting step
        self._epoch_target = epoch_target
        self._epsilon_target = model_params.get("epsilon_target", _EPSILON_UNSET)
        if "cuda" in inspect.signature(self._get_model_cls(self._model_name)).parameters:
            model_params.setdefault("cuda", cuda_available())
        return super().build_model(data, epoch_target=epoch_target, mlflow_logging=mlflow_logging, **model_params)

    def fit(self, model: TableDiffusionModelProtocol, data: pd.DataFrame, *, verbose: bool = True) -> None:
        if self._epsilon_target is _EPSILON_UNSET:
            # Harden code so that the generator doesn't automatically run with no DP
            raise ValueError(
                "TableDiffusion consumes its privacy budget in fit(): set 'epsilon_target' in "
                "model_params (use 'epsilon_target: null' for the non-private baselines)."
            )

        fit_signature = inspect.signature(model.fit).parameters
        self._log_info(f"Training TableDiffusion with epsilon={self._epsilon_target}, epochs={self._epoch_target}")

        kwargs: dict[str, Any] = {"n_epochs": self._epoch_target, "epsilon": self._epsilon_target}
        discrete_cols = self.get_discrete_columns(data) if "discrete_columns" in fit_signature else []
        self._added_dummy = False

        if "discrete_columns" in fit_signature and not discrete_cols:
            self._log_info("No discrete columns detected. Adding dummy categorical column for TableDiffusion.")
            data = data.copy()
            data["_tablediffusion_dummy_"] = "a"
            discrete_cols = ["_tablediffusion_dummy_"]
            self._added_dummy = True

        if "discrete_columns" in fit_signature:
            kwargs["discrete_columns"] = discrete_cols
            self._log_info("Identified discrete columns: %s", kwargs["discrete_columns"])
        if "verbose" in fit_signature:
            kwargs["verbose"] = verbose

        if "df" in fit_signature:
            model.fit(data, **kwargs)
        else:
            model.fit(data.to_numpy(), **kwargs)

        self._columns = data.columns

    def generate(self, model: TableDiffusionModelProtocol, count: int) -> pd.DataFrame:
        self._log_info("Generating %d samples with TableDiffusion", count)
        sampled_data = model.sample(n=count)

        if isinstance(sampled_data, np.ndarray):
            sampled_data = pd.DataFrame(sampled_data, columns=self._columns)

        if self._added_dummy:
            self._log_info("Removing dummy categorical column from synthetic data")
            return sampled_data.drop(columns=["_tablediffusion_dummy_"])
        return sampled_data
