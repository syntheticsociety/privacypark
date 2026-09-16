"""
TTVAE: Transformer-based Tabular Variational AutoEncoder.
from https://github.com/coksvictoria/TTVAE
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.columns import identify_discrete_columns
from privacypark.generators.devices import torch_device
from privacypark.generators.registry import register_provider


class TTVAEModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, discrete_columns: Sequence[str] = (), save_path: str = "") -> None: ...
    def sample(self, n_samples: int = 100) -> pd.DataFrame: ...


@register_provider(
    "ttvae",
    pixi_env="env-ttvae",
    cpu_pixi_env="env-ttvae-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=1.0,
)
class TTVAEActor(AbstractActor[TTVAEModelProtocol]):
    """Run TTVAE."""

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from privacypark.vendors.ttvae import TTVAE

        return {"ttvae": TTVAE}

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> TTVAEModelProtocol:  # noqa: ARG002
        model_params.setdefault("device", torch_device())
        model_cls = self._get_model_cls(self._model_name)
        return model_cls(**model_params)

    def fit(
        self,
        model: TTVAEModelProtocol,
        data: pd.DataFrame,
        *,
        discrete_columns: Sequence[str] | None = None,
    ) -> None:
        discrete = identify_discrete_columns(data) if discrete_columns is None else list(discrete_columns)
        self._log_info(
            "Training TTVAE on %d rows x %d columns with %d discrete column(s)", *data.shape, len(discrete)
        )
        # TTVAE checkpoints its best epoch to save_path/model.pt during fit(); we only need the
        # in-memory model returned here, so the checkpoint lives in a directory discarded after fit.
        with TemporaryDirectory(prefix="privacypark-ttvae-") as save_path:
            model.fit(data, discrete_columns=discrete, save_path=save_path)
