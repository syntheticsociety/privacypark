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
from privacypark.generators.columns import identify_column_types
from privacypark.generators.devices import cuda_available
from privacypark.generators.registry import register_provider


_EPSILON_UNSET = object()

# TableDiffusion extensively transforms input itself (one-hot encoding + quantile transform).
# The GAN models use the encoded array as-is, and output unbounded floating point numbers on
# whatever scale the last layer happens to produce. We rescale for those models.
_RAW_ARRAY_MODELS = frozenset({"pategan", "wgan", "dpautogan"})


class TableDiffusionModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame | np.ndarray, **kwargs: Any) -> Any: ...
    def sample(self, *, n: int) -> pd.DataFrame | np.ndarray: ...


@register_provider(
    "tablediffusion",
    pixi_env="env-tablediffusion",
    cpu_pixi_env="env-tablediffusion-cpu",
    # TableDiffusion one hot encodes discrete columns itself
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
            "dpautogan": tablediffusion.models.DPautoGAN_Synthesiser,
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
        # Keep epoch and epsilon for the later fitting step
        self._epoch_target = epoch_target
        self._epsilon_target = model_params.get("epsilon_target", _EPSILON_UNSET)
        if "cuda" in inspect.signature(self._get_model_cls(self._model_name)).parameters:
            model_params.setdefault("cuda", cuda_available())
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
        if self._epsilon_target is _EPSILON_UNSET:
            # Harden code so that the generator doesn't automatically run with no DP
            raise ValueError(
                "TableDiffusion consumes its privacy budget in fit(): set 'epsilon_target' in "
                "model_params (use 'epsilon_target: null' for the non-private baselines)."
            )

        fit_signature = inspect.signature(model.fit).parameters
        self._log_info(f"Training TableDiffusion with epsilon={self._epsilon_target}, epochs={self._epoch_target}")

        kwargs: dict[str, Any] = {"n_epochs": self._epoch_target, "epsilon": self._epsilon_target}
        self._added_dummy = False
        self._discrete_dtypes: dict[str, Any] = {}
        if "discrete_columns" in fit_signature:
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

        # We rescale every encoded column to [0, 1] so the generator does not have to
        # discover, for example, that column 2 lives in [0, 15] while column 0 lives in [0, 1].
        # The dummy categorical added above is a string, so only the numeric columns are scaled.
        self._scaler = None
        self._scaled_columns = ()
        if self._model_name in _RAW_ARRAY_MODELS:
            from sklearn.preprocessing import MinMaxScaler

            self._scaled_columns = tuple(data.select_dtypes(include="number").columns)
            if self._scaled_columns:
                scaled = list(self._scaled_columns)
                self._scaler = MinMaxScaler().fit(data[scaled])
                data = data.copy()
                data[scaled] = self._scaler.transform(data[scaled])

        if "df" in fit_signature:
            model.fit(data, **kwargs)
        else:
            model.fit(data.to_numpy(), **kwargs)

        self._model_columns = data.columns

    def generate(self, model: TableDiffusionModelProtocol, count: int) -> pd.DataFrame:
        self._log_info("Generating %d samples with TableDiffusion", count)
        sampled_data = model.sample(n=count)

        if hasattr(sampled_data, "detach"):
            sampled_data = sampled_data.detach().cpu().numpy()

        if isinstance(sampled_data, np.ndarray):
            sampled_data = pd.DataFrame(sampled_data, columns=self._model_columns)

        if self._scaler is not None and set(self._scaled_columns) <= set(sampled_data.columns):
            scaled = list(self._scaled_columns)
            values = sampled_data[scaled].to_numpy(dtype=float)
            outside = float(((values < 0.0) | (values > 1.0)).mean())
            if outside > 0.5:
                self._log_warning(
                    "%s produced %.1f%% of values outside the training range; its generator has no "
                    "output activation and is clipped back into range, so the samples carry little "
                    "signal from the data.",
                    self._model_name,
                    100 * outside,
                )
            sampled_data = sampled_data.copy()
            inverted = self._scaler.inverse_transform(np.clip(values, 0.0, 1.0))
            # Clip for constant columns that could exceed their (min, max) bounds
            sampled_data[scaled] = np.clip(inverted, self._scaler.data_min_, self._scaler.data_max_)

        # Restore the original types of discrete columns
        if self._discrete_dtypes:
            sampled_data = sampled_data.astype(self._discrete_dtypes)
        if self._added_dummy:
            self._log_info("Removing dummy categorical column from synthetic data")
            sampled_data = sampled_data.drop(columns=["_tablediffusion_dummy_"])
        return sampled_data
