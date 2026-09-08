"""GReaT (be-great): LLM-based tabular synthesis by fine-tuning a causal language model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider


#: Token budget per column for the text serialisation ("<column> is <value>, ").
TOKENS_PER_COLUMN = 30

#: be-great default for ``max_length``; also the floor for the computed budget.
MIN_MAX_LENGTH = 100

#: ``sample()`` silently returns short (see :meth:`BeGreatActor.generate`), so ask again.
MAX_SAMPLE_ATTEMPTS = 4

#: be-great default for ``sample(k=...)``, the generation batch size.
DEFAULT_SAMPLE_BATCH = 100


class GReaTModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, **kwargs: Any) -> pd.DataFrame: ...


@register_provider(
    "begreat",
    pixi_env="env-begreat",
    cpu_pixi_env="env-begreat-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
    num_gpus=0.5,
)
class BeGreatActor(AbstractActor[GReaTModelProtocol]):
    """Run the GReaT text-based tabular generator."""

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from be_great import GReaT

        return {"great": GReaT}

    def build_model(
        self,
        data: pd.DataFrame,
        *,
        llm: str = "distilgpt2",
        **model_params: Any,
    ) -> GReaTModelProtocol:
        # save_strategy "no" stops HF trainer from writing a full checkpoint every 500 steps
        params = {"save_strategy": "no", **model_params}
        self._set_seed(params, "seed")
        self._log_info("Fine-tuning %s", llm)
        return super().build_model(data, llm=llm, **params)

    def generate(
        self, model: GReaTModelProtocol, count: int, *, device: str = "auto", **gen_params: Any
    ) -> pd.DataFrame:
        """Sample exactly ``count`` rows, retrying short results."""
        gen_params["device"] = device
        gen_params.setdefault("max_length", max(MIN_MAX_LENGTH, TOKENS_PER_COLUMN * len(self._columns or [])))
        frames: list[pd.DataFrame] = []
        generated = 0
        for attempt in range(MAX_SAMPLE_ATTEMPTS):
            remaining = count - generated
            batch = max(1, min(int(gen_params.get("k", DEFAULT_SAMPLE_BATCH)), remaining))
            frame = model.sample(n_samples=remaining, **{**gen_params, "k": batch})
            if not frame.empty:
                frames.append(frame)
                generated += len(frame)
            if generated >= count:
                return pd.concat(frames, ignore_index=True).iloc[:count]
            self._log_warning(
                "Attempt %d of %d returned %d of %d rows", attempt + 1, MAX_SAMPLE_ATTEMPTS, generated, count
            )
        raise RuntimeError(f"be-great returned {generated} of {count} rows after {MAX_SAMPLE_ATTEMPTS} attempts.")
