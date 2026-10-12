"""REaLTabFormer: GPT-2 based tabular synthesis from the World Bank, arXiv 2302.02041."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.columns import identify_column_types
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


def _max_formatted_number_length(data: pd.DataFrame, decimal_places: int) -> int:
    """Return the character limit for numbers written as text by REaLTabFormer."""
    max_length = 10
    for column in data.select_dtypes(include="number"):
        values = data[column].dropna()
        if values.empty:
            continue

        # Omit decimal places only if every value in the column is a whole number.
        try:
            whole_numbers = values.astype(pd.Int64Dtype())
        except (TypeError, ValueError):
            formatted = values.map(lambda value: f"{value:.{decimal_places}f}".rstrip("0"))
            # The longest parts before and after the point may come from different rows.
            max_before_point = formatted.str.find(".").max()
            if max_before_point > 0:
                max_after_point = formatted.str.partition(".")[2].str.len().max()
                # REaLTabFormer requires room for a digit after the point, even for "0.".
                max_length = max(max_length, max_before_point + 1 + max(1, max_after_point))
            else:
                max_length = max(max_length, formatted.str.len().max())
        else:
            max_length = max(max_length, whole_numbers.astype(str).str.len().max())
    return max_length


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
        from realtabformer import REaLTabFormer, rtf_sampler

        class REaLTabFormerWithFixes(REaLTabFormer):
            def sample(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
                # PATCH: REaLTabFormer 0.2.4 removes the zero from "0.", leaving ".".
                # Restore it so conversion to a number succeeds, including during training.
                original_fix = rtf_sampler.fix_multi_decimal

                def restore_zero(value: str) -> str:
                    return original_fix("0." if value == "." else value)

                rtf_sampler.fix_multi_decimal = restore_zero
                try:
                    return super().sample(*args, **kwargs)
                finally:
                    rtf_sampler.fix_multi_decimal = original_fix

        return {TABULAR_MODEL: REaLTabFormerWithFixes}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Keep text labels such as "01" intact when sampling."""
        _, categorical = identify_column_types(data)
        return data.astype(
            {column: "string" for column in categorical if pd.api.types.is_string_dtype(data[column].dropna())}
        )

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

        if "numeric_max_len" not in model_params:
            model_params.setdefault(
                "numeric_max_len", _max_formatted_number_length(data, model_params.get("numeric_precision", 4))
            )

        self._set_seed(model_params, "random_state")
        return super().build_model(
            data, model_type=self._model_name, epochs=epochs, save_total_limit=save_total_limit, **model_params
        )

    def fit(
        self, model: REaLTabFormerModelProtocol, data: pd.DataFrame, *, n_critic: int = N_CRITIC, **fit_params: Any
    ) -> None:
        for column, values in data.items():
            # The sampler treats these labels as missing only in columns that already have missing values.
            if values.isna().any() and (literals := sorted(set(values.dropna()) & {"NaN", "<NA>"})):
                self._log_warning(
                    "REaLTabFormer converts literal value(s) %s in column %r to missing values in synthetic data.",
                    literals,
                    column.split("__", 1)[-1],
                )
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
        """Sample up to ``count`` rows."""
        gen_params.setdefault("device", torch_device())
        gen_params["gen_batch"] = max(1, min(int(gen_params.get("gen_batch", MAX_GEN_BATCH)), count))
        return model.sample(n_samples=count, **gen_params)
