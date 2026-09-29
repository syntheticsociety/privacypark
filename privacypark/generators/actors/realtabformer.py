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

#: By default, the critic checks every five epochs whether generated rows are closer to
#: training rows than held-out rows. Training stops after two failed checks and keeps
#: the last model that passed. Set ``n_critic=0`` to turn off these checks.
N_CRITIC = 5


class REaLTabFormerModelProtocol(Protocol):
    trainer_state: dict[str, Any] | None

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
        data: pd.DataFrame,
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

        # Keep checkpoints when the critic or a validation split needs them
        if self._fit_params.get("n_critic", N_CRITIC) <= 0 and model_params.get("train_size", 1.0) >= 1:
            model_params.setdefault("save_strategy", "no")

        self._set_seed(model_params, "random_state")
        return super().build_model(
            data, model_type=self._model_name, epochs=epochs, save_total_limit=save_total_limit, **model_params
        )

    def fit(
        self, model: REaLTabFormerModelProtocol, data: pd.DataFrame, *, n_critic: int = N_CRITIC, **fit_params: Any
    ) -> None:
        fit_params.setdefault("device", torch_device())
        if n_critic > 0:
            # In realtabformer 0.2.4, these defaults prevent crashes when generating rows
            # or saving a full model before it has an experiment ID
            fit_params.setdefault("gen_kwargs", {})
            fit_params.setdefault("save_full_every_epoch", 0)
        self._log_info(
            "Training REaLTabFormer on %d rows x %d columns (device=%s, n_critic=%s)",
            *data.shape,
            fit_params["device"],
            n_critic,
        )
        trainer = model.fit(data, n_critic=n_critic, **fit_params)

        # The critic may keep a model from before the final training epoch
        trained = trainer.state.epoch
        kept = model.trainer_state["epoch"] if model.trainer_state else trained
        self.run_metadata["trained_epochs"] = trained
        self.run_metadata["kept_epoch"] = kept
        self._log_info("Trained %s epochs, kept the model from epoch %s", trained, kept)

    def generate(self, model: REaLTabFormerModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        """Sample exactly ``count`` rows."""
        gen_params.setdefault("device", torch_device())
        gen_params["gen_batch"] = max(1, min(int(gen_params.get("gen_batch", MAX_GEN_BATCH)), count))
        data = model.sample(n_samples=count, **gen_params)
        if len(data) < count:
            msg = f"realtabformer returned {len(data)} of {count} requested rows"
            raise RuntimeError(msg)

        return data
