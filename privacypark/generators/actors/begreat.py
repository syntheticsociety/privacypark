"""GReaT (be-great): LLM-based tabular synthesis by fine-tuning a causal language model."""

from __future__ import annotations

import re

from collections.abc import Mapping
from typing import Any, Protocol
from urllib.parse import quote, unquote

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, BoundsMixin
from privacypark.generators.registry import register_provider


# sample() can return too few rows without raising an error
MAX_SAMPLE_ATTEMPTS = 4

# Keep full batches even when only a few rows are needed
DEFAULT_SAMPLE_BATCH = 100


def _escape(value: Any) -> Any:
    """Escape texts that be-great's parser would split or strip.

    Escape commas, " is", newlines and outer whitespace."""
    if not isinstance(value, str):
        return value
    # be-great's parser replaces the literal text "None" with a missing value
    # but it might be used a specific label in some datasets.
    if value == "None":
        return "%4Eone"
    text = value.replace("%", "%25").replace(",", "%2C").replace("\n", "%0A").replace("\r", "%0D")
    text = re.sub(r" (?=is( |$))", "%20", text)
    core = text.strip()
    start = len(text) - len(text.lstrip())
    return quote(text[:start]) + core + quote(text[start + len(core) :])


def _unescape(value: Any) -> Any:
    return unquote(value) if isinstance(value, str) else value


def _name(column: str) -> str:
    """Return a column name without the privacypark encoder prefix."""
    return _escape(column.split("__", 1)[-1])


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
    needs_bounds=True,
    bounds_allow_missing=True,
)
class BeGreatActor(BoundsMixin, AbstractActor[GReaTModelProtocol]):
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
        # Disable automatic checkpoints unless requested
        params = {"save_strategy": "no", **model_params}
        self._set_seed(params, "seed")
        self._log_info("Fine-tuning %s", llm)
        return super().build_model(data, llm=llm, **params)

    def fit(self, model: GReaTModelProtocol, data: pd.DataFrame, **fit_params: Any) -> None:
        """Record allowed categories, escape text, and fit the model."""
        # Include population labels absent from this sample and observed missing or unknown codes.
        bounds = self._bounds or {}
        self._allowed_values = {
            column: set(values.dropna()) | set(bounds.get(column, {}).get("categories", []))
            for column, values in data.items()
            if column.startswith(("passthrough__", "ordinal_"))
        }
        self._columns_with_missing = {column for column in self._allowed_values if data[column].isna().any()}
        self._names = {_name(column): column for column in data.columns}
        data = data.apply(lambda values: values.map(_escape)).rename(columns=_name)
        if column := fit_params.get("conditional_col"):
            fit_params["conditional_col"] = _name(column)
        super().fit(model, data, **fit_params)

    def _sample_params(self, device: str, params: dict[str, Any]) -> dict[str, Any]:
        params.setdefault("k", DEFAULT_SAMPLE_BATCH)
        params["device"] = device
        if column := params.get("start_col"):
            params["start_col"] = _name(column)
            if isinstance(distribution := params.get("start_col_dist"), dict):
                params["start_col_dist"] = {_escape(value): weight for value, weight in distribution.items()}
        return params

    def _clean_sample(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Restore names and labels, then drop rows with unknown categories."""
        if frame.empty:
            return frame
        frame = frame.apply(lambda values: values.map(_unescape)).rename(columns=self._names)
        valid = pd.Series(True, index=frame.index)
        for column, allowed in self._allowed_values.items():
            values = frame[column]
            valid &= values.isin(allowed) | (values.isna() & (column in self._columns_with_missing))
        self.run_metadata["rejected_rows"] += int((~valid).sum())
        return frame.loc[valid]

    def generate(
        self, model: GReaTModelProtocol, count: int, *, device: str = "auto", **gen_params: Any
    ) -> pd.DataFrame:
        """Sample ``count`` rows, rejecting unknown categories and retrying as needed."""
        gen_params = self._sample_params(device, gen_params)
        self.run_metadata["rejected_rows"] = 0
        frames: list[pd.DataFrame] = []
        generated = 0
        for attempt in range(MAX_SAMPLE_ATTEMPTS):
            remaining = count - generated
            frame = self._clean_sample(model.sample(n_samples=remaining, **gen_params))
            if not frame.empty:
                frames.append(frame)
                generated += len(frame)
            if generated >= count:
                return pd.concat(frames, ignore_index=True).iloc[:count]
            self._log_warning(
                "Attempt %d of %d returned %d of %d rows", attempt + 1, MAX_SAMPLE_ATTEMPTS, generated, count
            )
        raise RuntimeError(f"be-great returned {generated} of {count} rows after {MAX_SAMPLE_ATTEMPTS} attempts.")
