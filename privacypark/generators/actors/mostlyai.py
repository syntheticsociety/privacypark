"""MOSTLY AI Engine synthesizers (TabularARGN and LanguageModel)."""

from __future__ import annotations

import math

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.registry import register_provider


# Cap the vendor's 10-day default.
DEFAULT_MAX_TRAINING_TIME = 360.0

PROGRESS_MESSAGES_PATH = Path("ModelStore", "model-data", "progress-messages.csv")


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)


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
    _dp_configured = False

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
            # A null epsilon makes the engine analyze categories and extremes without noise.
            has_unprotected_values = "value_protection_epsilon" in differential_privacy and (
                differential_privacy["value_protection_epsilon"] is None
            )
            if not model_params.get("value_protection", True) or has_unprotected_values:
                raise ValueError(
                    "mostlyai cannot combine differential_privacy with value_protection=False or "
                    "value_protection_epsilon=None: the engine would then learn the sample's categories and "
                    "extremes without noise, so the model is not differentially private."
                )
            from mostlyai.engine.domain import DifferentialPrivacyConfig

            config = DifferentialPrivacyConfig(**differential_privacy)
            for name in ("max_epsilon", "value_protection_epsilon"):
                value = getattr(config, name)
                if name == "max_epsilon" and value is None:
                    continue
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"mostlyai requires a finite positive {name}.")
            if config.max_epsilon is not None and config.value_protection_epsilon >= config.max_epsilon:
                raise ValueError("mostlyai requires value_protection_epsilon < max_epsilon to leave a training budget.")
            model_params["differential_privacy"] = config
            self._dp_configured = True
            self._max_epsilon = config.max_epsilon
            # The engine includes value protection in dp_eps and max_epsilon.
            self.run_metadata["value_protection_epsilon"] = config.value_protection_epsilon
            self.run_metadata["dp_eps_limit"] = config.max_epsilon
            self.run_metadata["dp_accounting"] = "incomplete"
            self._log_warning(
                "MOSTLY AI's epsilon does not account for observed category support, raw metadata, or private validation."
            )

        self._set_seed(model_params, "random_state")
        return super().build_model(data, max_training_time=max_training_time, verbose=verbose, **model_params)

    def fit(self, model: ModelProtocol, data: pd.DataFrame, **fit_params: Any) -> None:
        self.run_metadata.pop("dp_eps", None)
        super().fit(model, data, **fit_params)
        self._record_progress(Path(model.workspace_path_) / PROGRESS_MESSAGES_PATH)
        if self._dp_configured or self._max_epsilon is not None:
            dp_eps = self.run_metadata.get("dp_eps")
            if dp_eps is None or not math.isfinite(dp_eps) or dp_eps < 0:
                raise ValueError("mostlyai cannot verify the retained checkpoint's epsilon from its progress file.")
            if self._max_epsilon is not None and dp_eps > self._max_epsilon:
                raise ValueError(
                    f"mostlyai retained checkpoint epsilon ({dp_eps}) exceeds max_epsilon ({self._max_epsilon})."
                )

    def _record_progress(self, path: Path) -> None:
        """Record epochs and epsilon for the last checkpoint and the end of training."""
        if not path.exists():
            self._log_warning("No progress file at %s: the number of epochs and the epsilon spent are unknown.", path)
            return
        progress = pd.read_csv(path)
        if progress.empty:
            self._log_warning("No progress rows at %s: the retained checkpoint and privacy spending are unknown.", path)
            return
        last = progress.iloc[-1]
        self.run_metadata.update(trained_epochs=_number(last["epoch"]), dp_eps_trained=_number(last.get("dp_eps")))
        checkpoints = progress[progress["is_checkpoint"] == 1]
        if checkpoints.empty:
            self.run_metadata.update(kept_epoch=None, dp_eps=None)
            self._log_warning("No checkpoint recorded at %s: the retained epoch and epsilon are unknown.", path)
            return
        kept = checkpoints.iloc[-1]
        dp_eps = _number(kept.get("dp_eps"))
        self.run_metadata.update(
            kept_epoch=_number(kept["epoch"]),
            dp_eps=dp_eps,
        )
