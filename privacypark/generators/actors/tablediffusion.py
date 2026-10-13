"""TableDiffusion models."""

from __future__ import annotations

import inspect
import sys

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from privacypark.generators.actors.base import AbstractActor, reject_missing_values, validate_privacy_budget
from privacypark.generators.columns import identify_column_types, prefix_kind
from privacypark.generators.devices import cuda_available
from privacypark.generators.registry import register_provider


# These GANs use DataProcessor to encode their inputs.
_RAW_ARRAY_MODELS = frozenset({"pategan", "wgan"})


class TableDiffusionModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame | np.ndarray, **kwargs: Any) -> Any: ...
    def sample(self, *, n: int) -> pd.DataFrame | np.ndarray: ...


@register_provider(
    "tablediffusion",
    pixi_env="env-tablediffusion",
    cpu_pixi_env="env-tablediffusion-cpu",
    # TableDiffusion or DataProcessor handles one-hot encoding.
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_gpus=1.0,
)
class TableDiffusionActor(AbstractActor[TableDiffusionModelProtocol]):
    """Run TableDiffusion models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        tablediffusion_file = __import__("tablediffusion").__file__
        if tablediffusion_file is None:
            raise ImportError("tablediffusion package has no __file__ attribute")
        sys.path.insert(0, str(Path(tablediffusion_file).parent))

        import tablediffusion.models

        return {
            "wgan": tablediffusion.models.WGAN_Synthesiser,
            "pategan": tablediffusion.models.PATEGAN_Synthesiser,
            "tablediffusion": tablediffusion.models.TableDiffusion_Synthesiser,
        }

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        reject_missing_values(data, "TableDiffusion")
        return super().prepare_data(data)

    def build_model(
        self,
        data: pd.DataFrame,
        *,
        epoch_target: int = 100,
        mlflow_logging: bool = False,
        **model_params: Any,
    ) -> TableDiffusionModelProtocol:
        if self._model_name == "dpautogan":
            raise ValueError(
                "tablediffusion:dpautogan is disabled: it uses fixed batches with a privacy accountant "
                "that assumes random sampling, and assigns each training stage the full delta budget."
            )
        model_cls = self._get_model_cls(self._model_name)
        self._epoch_target = epoch_target
        self._epsilon_target = model_params.get("epsilon_target")
        if self._epsilon_target is None:
            raise ValueError("Set a positive 'epsilon_target' in model_params.")
        validate_privacy_budget(self._epsilon_target, model_params.get("delta"))
        if "cuda" in inspect.signature(model_cls).parameters:
            model_params.setdefault("cuda", cuda_available())
        self.run_metadata["dp_accounting"] = "incomplete"
        self._log_warning(
            "The %s privacy accountant excludes categories and %s fitted on the private sample.",
            self._model_name,
            "ranges" if self._model_name in _RAW_ARRAY_MODELS else "quantiles",
        )
        return super().build_model(data, epoch_target=epoch_target, mlflow_logging=mlflow_logging, **model_params)

    def _widen_rdp_alpha_grid(self) -> None:
        """PATCH: add RDP orders (alphas) to opacus's default grid.

        Opacus can overstate small epsilon values due to a narrow grid search (with a warning that
        "Optimal order is the smallest alpha"). We widen the grid to ensure a more accurate privacy
        accounting.
        """
        try:
            from opacus.accountants.rdp import RDPAccountant
        except ImportError:  # opacus only ships with the tablediffusion environments
            return

        # PATCH: orders close to 1 give a tighter epsilon at large budgets.
        near_one = [1 + x / 100 for x in range(1, 10)]
        # PATCH: orders above 63 are needed for small budgets: without them, epsilon stays above
        # about 0.103 at delta = 1e-5 whatever the noise. They are spaced 1.5x apart (96 to 486)
        # to keep the epsilon check that runs at every training step fast.
        large = [int(64 * 1.5**k) for k in range(1, 6)]
        RDPAccountant.DEFAULT_ALPHAS = sorted(set(near_one) | set(RDPAccountant.DEFAULT_ALPHAS) | set(large))

    def fit(self, model: TableDiffusionModelProtocol, data: pd.DataFrame, *, verbose: bool = True) -> None:
        self._widen_rdp_alpha_grid()
        fit_signature = inspect.signature(model.fit).parameters
        self._log_info(f"Training TableDiffusion with epsilon={self._epsilon_target}, epochs={self._epoch_target}")

        kwargs: dict[str, Any] = {"n_epochs": self._epoch_target, "epsilon": self._epsilon_target}
        self._added_dummy = False
        self._discrete_dtypes: dict[str, Any] = {}
        self._original_names: dict[str, str] = {}
        if "discrete_columns" in fit_signature:
            # PATCH: Upstream confuses category columns such as AGE and AGE_GROUP.
            # Give columns distinct names while preserving their encoder prefixes.
            self._original_names = {
                f"{column.split('__', 1)[0]}__c{i}": column for i, column in enumerate(data.columns)
            }
            data = data.set_axis(list(self._original_names), axis=1)
            _, discrete_cols = identify_column_types(data)
            if not discrete_cols:
                self._log_info("No discrete columns detected. Adding dummy categorical column for TableDiffusion.")
                data = data.copy()
                data["_tablediffusion_dummy_"] = "a"
                discrete_cols = ["_tablediffusion_dummy_"]
                self._added_dummy = True
            kwargs["discrete_columns"] = discrete_cols
            self._log_info("Identified discrete columns: %s", discrete_cols)
            # Numeric discrete columns would be included twice: as numeric inputs and as
            # one-hot encoded categories. Convert them to object so the library only uses
            # the categorical encoding.
            self._discrete_dtypes = data[discrete_cols].dtypes.to_dict()
            data = data.astype(dict.fromkeys(discrete_cols, object))
        if "verbose" in fit_signature:
            kwargs["verbose"] = verbose

        self._processor = None
        if self._model_name in _RAW_ARRAY_MODELS:
            from utilities.data_utils import DataProcessor

            datatypes = [
                (column, "categorical" if prefix_kind(column) == "categorical" else "numerical")
                for column in data.columns
            ]
            self._processor = DataProcessor(datatypes).fit(data)
            model.fit(self._processor.transform(data), **kwargs)
        elif "df" in fit_signature:
            model.fit(data, **kwargs)
        else:
            model.fit(data.to_numpy(), **kwargs)

        self._model_columns = data.columns

    def generate(self, model: TableDiffusionModelProtocol, count: int) -> pd.DataFrame:
        self._log_info("Generating %d samples with TableDiffusion", count)
        sampled_data = model.sample(n=count)

        if hasattr(sampled_data, "detach"):
            sampled_data = sampled_data.detach().cpu().numpy()

        if self._processor is not None:
            sampled_data = self._processor.inverse_transform(sampled_data)
        elif isinstance(sampled_data, np.ndarray):
            sampled_data = pd.DataFrame(sampled_data, columns=self._model_columns)

        # Restore the original types of discrete columns
        if self._discrete_dtypes:
            sampled_data = sampled_data.astype(self._discrete_dtypes)
        if self._added_dummy:
            self._log_info("Removing dummy categorical column from synthetic data")
            sampled_data = sampled_data.drop(columns=["_tablediffusion_dummy_"])
        return sampled_data.rename(columns=self._original_names)
