"""Actor for TTVAE (Wang and Nguyen, Artificial Intelligence 2025)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, reject_missing_values
from privacypark.generators.columns import identify_column_types
from privacypark.generators.devices import torch_device
from privacypark.generators.registry import register_provider


# Sampling needs a training row with five nearest neighbors, so six rows minimum.
MIN_ROWS = 6


class TTVAEModel(Protocol):
    batch_size: int
    encoder: Any
    decoder: Any

    def fit(self, train_data: pd.DataFrame, discrete_columns: list[str], save_path: str) -> None: ...
    def sample(self, n_samples: int) -> pd.DataFrame: ...


def adjust_batch_size(rows: int, batch_size: int) -> int:
    """Avoid batches with only one row, which cause division by zero during training."""
    if batch_size < 2:
        raise ValueError("TTVAE batch_size must be at least 2; batches of one row cause division by zero.")
    batch_size = min(batch_size, rows)
    while rows % batch_size == 1 and batch_size < rows:
        batch_size += 1
    return batch_size


@register_provider(
    "ttvae",
    pixi_env="env-ttvae",
    cpu_pixi_env="env-ttvae-cpu",
    # TTVAE encodes categories and scales numbers itself.
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=0.5,
)
class TTVAEActor(AbstractActor[TTVAEModel]):
    """Train TTVAE and generate rows using its original sampling method."""

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from privacypark.vendors.ttvae.model import TTVAE

        return {"ttvae": TTVAE}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        # Missing numeric values cause an error when TTVAE decodes generated rows.
        reject_missing_values(data, "TTVAE")
        if len(data) < MIN_ROWS:
            raise ValueError(f"TTVAE needs at least {MIN_ROWS} rows to sample from, got {len(data)}.")
        return data

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> TTVAEModel:
        model_params.setdefault("device", torch_device())
        return super().build_model(data, **model_params)

    def fit(self, model: TTVAEModel, data: pd.DataFrame) -> None:
        import torch

        _, discrete_columns = identify_column_types(data)
        batch_size = adjust_batch_size(len(data), model.batch_size)
        if batch_size != model.batch_size:
            self._log_info(
                "Using batch_size=%d instead of %d to fit the data without a final batch of one row",
                batch_size,
                model.batch_size,
            )
            model.batch_size = batch_size

        model.fit(data, discrete_columns=discrete_columns, save_path="")

        weights = [*model.encoder.parameters(), *model.decoder.parameters()]
        if not all(torch.isfinite(weight).all() for weight in weights):
            raise RuntimeError("TTVAE training produced NaN or infinite weights.")

    def generate(self, model: TTVAEModel, count: int) -> pd.DataFrame:
        return model.sample(n_samples=count)
