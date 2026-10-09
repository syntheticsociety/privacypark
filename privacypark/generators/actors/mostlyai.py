"""MOSTLY AI Engine synthesizers (TabularARGN and LanguageModel)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.registry import register_provider


# Cap the vendor's 10-day default.
DEFAULT_MAX_TRAINING_TIME = 360.0

# Path where MostlyAI writes logs (one row per training step)
PROGRESS_MESSAGES_PATH = Path("ModelStore", "model-data", "progress-messages.csv")


def _check_decimal_places(data: pd.DataFrame, encoding_types: Mapping[str, str]) -> None:
    """Reject fractions that mostlyai-engine 2.6.2 mistakes for whole numbers."""
    for column, series in data.select_dtypes(include="number").items():
        if encoding_types.get(column, "LANGUAGE_NUMERIC") != "LANGUAGE_NUMERIC":
            continue
        values = series.dropna()
        if values.empty or (values % 1 == 0).all():
            continue
        if values.map(lambda value: "." not in format(value, "f").rstrip("0").rstrip(".")).all():
            raise ValueError(
                f"mostlyai:lm cannot use column {column!r}: it mistakes these values for whole numbers "
                "after rounding to six decimal places. Use mostlyai:argn instead."
            )


@register_provider(
    "mostlyai",
    pixi_env="env-mostlyai",
    cpu_pixi_env="env-mostlyai-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=0.5,
)
class MostlyAIActor(AbstractActor[ModelProtocol]):
    """Run MOSTLY AI TabularARGN and language models."""

    _max_epsilon: float | None = None

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from mostlyai.engine import LanguageModel, TabularARGN

        return {"argn": TabularARGN, "lm": LanguageModel}

    def build_model(
        self,
        data: pd.DataFrame,
        *,
        max_training_time: float = DEFAULT_MAX_TRAINING_TIME,
        verbose: int = 1,
        differential_privacy: Mapping[str, Any] | None = None,
        **model_params: Any,
    ) -> ModelProtocol:
        if self._model_name == "lm":
            _check_decimal_places(data, model_params.get("tgt_encoding_types") or {})

        if differential_privacy is not None:
            from mostlyai.engine.domain import DifferentialPrivacyConfig

            config = DifferentialPrivacyConfig(**differential_privacy)
            model_params["differential_privacy"] = config
            self._max_epsilon = config.max_epsilon

        self._set_seed(model_params, "random_state")
        return super().build_model(data, max_training_time=max_training_time, verbose=verbose, **model_params)

    def fit(self, model: ModelProtocol, data: pd.DataFrame, **fit_params: Any) -> None:
        super().fit(model, data, **fit_params)
        self._record_progress(Path(model.workspace_path_) / PROGRESS_MESSAGES_PATH)

    def _record_progress(self, path: Path) -> None:
        """Record the last epoch and the epsilon spent, and warn if the epsilon exceeds the budget."""
        if not path.exists():
            self._log_warning("No progress file at %s: the number of epochs and the epsilon spent are unknown.", path)
            return
        last = pd.read_csv(path).iloc[-1]
        epoch, dp_eps = last.get("epoch"), last.get("dp_eps")
        self.run_metadata["epoch"] = None if pd.isna(epoch) else float(epoch)
        self.run_metadata["dp_eps"] = None if pd.isna(dp_eps) else float(dp_eps)
        if self._max_epsilon is not None and not pd.isna(dp_eps) and dp_eps > self._max_epsilon:
            self._log_warning("The epsilon spent (%s) exceeds max_epsilon (%s).", dp_eps, self._max_epsilon)

    def generate(self, model: ModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        return model.sample(n_samples=count, **gen_params)
