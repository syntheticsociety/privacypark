"""MOSTLY AI Engine synthesizers (TabularARGN and LanguageModel)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.registry import register_provider


# Cap the vendor's 10-day default.
DEFAULT_MAX_TRAINING_TIME = 360.0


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

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from mostlyai.engine import LanguageModel, TabularARGN

        return {"argn": TabularARGN, "lm": LanguageModel}

    def build_model(
        self,
        data: pd.DataFrame,  # noqa: ARG002 - the model is built from parameters only
        *,
        max_training_time: float = DEFAULT_MAX_TRAINING_TIME,
        differential_privacy: Mapping[str, Any] | None = None,
        **model_params: Any,
    ) -> ModelProtocol:
        if differential_privacy is not None:
            from mostlyai.engine.domain import DifferentialPrivacyConfig

            model_params["differential_privacy"] = DifferentialPrivacyConfig(**differential_privacy)

        self._set_seed(model_params, "random_state")
        model_cls = self._get_model_cls(self._model_name)
        return model_cls(max_training_time=max_training_time, **model_params)

    def generate(self, model: ModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        return model.sample(n_samples=count, **gen_params)
