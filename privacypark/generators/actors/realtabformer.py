"""REaLTabFormer: GPT-2 based tabular synthesis from the World Bank, arXiv 2302.02041."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.devices import torch_device
from privacypark.generators.registry import register_provider


#: The only ``model_type`` this provider exposes; see the class docstring.
TABULAR_MODEL = "tabular"

#: Vendor default for ``sample(gen_batch=...)``; also the ceiling for the computed batch.
MAX_GEN_BATCH = 128


class REaLTabFormerModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, **kwargs: Any) -> pd.DataFrame: ...


@register_provider(
    "realtabformer",
    pixi_env="env-realtabformer",
    cpu_pixi_env="env-realtabformer-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=0.5,
)
class REaLTabFormerActor(AbstractActor[REaLTabFormerModelProtocol]):
    """Run the tabular REaLTabFormer model."""

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from realtabformer import REaLTabFormer

        return {TABULAR_MODEL: REaLTabFormer}

    def build_model(
        self,
        data: pd.DataFrame,  # noqa: ARG002 - the model is built from parameters only
        *,
        epochs: int = 100,
        save_total_limit: int = 1,
        **model_params: Any,
    ) -> REaLTabFormerModelProtocol:
        if self._model_name == "relational":
            raise ValueError(
                "realtabformer:relational is not supported: the relational model synthetises "
                "a child table conditioned on a parent table. Use realtabformer:tabular."
            )

        # Training without a validation split does not read step checkpoints.
        if model_params.get("train_size", 1.0) >= 1:
            model_params.setdefault("save_strategy", "no")

        self._set_seed(model_params, "random_state")

        model_cls = self._get_model_cls(self._model_name)
        return model_cls(
            model_type=self._model_name,
            epochs=epochs,
            save_total_limit=save_total_limit,
            **model_params,
        )

    def fit(
        self, model: REaLTabFormerModelProtocol, data: pd.DataFrame, *, n_critic: int = 0, **fit_params: Any
    ) -> None:
        fit_params.setdefault("device", torch_device())
        self._log_info(
            "Training REaLTabFormer on %d rows x %d columns (device=%s, n_critic=%s)",
            *data.shape,
            fit_params["device"],
            n_critic,
        )
        model.fit(data, n_critic=n_critic, **fit_params)

    def generate(self, model: REaLTabFormerModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        """Sample exactly ``count`` rows."""
        gen_params.setdefault("device", torch_device())
        gen_params["gen_batch"] = max(1, min(int(gen_params.get("gen_batch", MAX_GEN_BATCH)), count))
        data = model.sample(n_samples=count, **gen_params)
        if len(data) < count:
            msg = f"realtabformer returned {len(data)} of {count} requested rows"
            raise RuntimeError(msg)

        return data
