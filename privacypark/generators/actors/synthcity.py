"""SynthCity plugins."""

from __future__ import annotations

import inspect

from typing import Any, Protocol

import pandas as pd

from privacypark.core.exceptions import ModelNotFoundError
from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider
from privacypark.utils.random import derive_seed


PRIVACY_PARAMS = ("epsilon", "delta", "dp_epsilon", "dp_delta")

# Disable plugins with known privacy or generation bugs
DISABLED_MODELS = {
    "aim": "synthcity re-runs AIM on the private data for every sampling attempt. "
    "Use privatepgm:aim or dpmm:aim instead.",
    "privbayes": "synthcity applies noise scaled for frequencies to raw counts and omits unobserved combinations "
    "from its noisy marginals. Use dpart:privbayes or dpmm:privbayes instead.",
    "pategan": "synthcity trains the student discriminator directly on private rows, outside the teacher "
    "privacy accounting.",
    "great": "synthcity passes encoded values to be-great and limits generation to 100 tokens, which can "
    "truncate wide rows and prevent sampling. Use begreat:great instead.",
}


class SynthCityDataProtocol(Protocol):
    def dataframe(self) -> pd.DataFrame: ...


class SynthCityModelProtocol(Protocol):
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def generate(self, count: int, **kwargs: Any) -> SynthCityDataProtocol: ...


@register_provider(
    "synthcity",
    pixi_env="env-synthcity",
    cpu_pixi_env="env-synthcity-cpu",
    nominal_encoder="passthrough",
    continuous_encoder="minmax",
    num_gpus=lambda model: 0.1 if model in ("ctgan", "rtvae", "ddpm") else 1.0,
)
class SynthCityActor(AbstractActor[SynthCityModelProtocol]):
    """Run SynthCity plugins."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Checked here so a misplaced budget fails when the actor is built, before a worker starts.
        for section, params in (("fit_params", self._fit_params), ("gen_params", self._gen_params)):
            if misplaced := sorted(set(params) & set(PRIVACY_PARAMS)):
                names = ", ".join(repr(name) for name in misplaced)
                raise ValueError(
                    f"SynthCity ignores {names} passed in {section}: its plugins take the privacy "
                    "budget in the model constructor. Move it to model_params (other providers, "
                    "such as rap and ctabgan, do take theirs in fit_params)."
                )

    def _get_model_cls(self, model_name: str) -> type[SynthCityModelProtocol]:
        from synthcity.plugins import Plugins

        try:
            return Plugins().get_type(model_name)
        except ValueError as exc:
            raise ModelNotFoundError(model_name) from exc

    def _warn_unconfigured_budget(self, plugin_params: dict[str, Any]) -> None:
        """Warn when a differentially private plugin will fall back to the library's default budget."""
        try:
            signature = inspect.signature(self._get_model_cls(self._model_name).__init__)
        except (TypeError, ValueError):  # pragma: no cover - a plugin without an inspectable init
            return
        accepted = {name: signature.parameters[name].default for name in PRIVACY_PARAMS if name in signature.parameters}
        if not accepted or set(plugin_params) & set(accepted):
            return
        self._log_warning(
            "synthcity's %r plugin takes a privacy budget and none is configured, so it will use "
            "its own default (%s). That budget is not recorded anywhere in the workflow: set it "
            "in model_params so the run says what it spent.",
            self._model_name,
            ", ".join(f"{name}={default!r}" for name, default in sorted(accepted.items())),
        )

    def build_model(self, data: pd.DataFrame, **plugin_params: Any) -> SynthCityModelProtocol:
        if reason := DISABLED_MODELS.get(self._model_name):
            raise ValueError(f"synthcity:{self._model_name} is disabled: {reason}")
        self._warn_unconfigured_budget(plugin_params)
        # Set strict=False to allow for duplicated rows when generating records. This is required for small samples with
        # few unique values, including constant columns.
        plugin_params.setdefault("strict", False)
        self.run_metadata["strict"] = plugin_params["strict"]
        # The plugin replaces the process seed with its own value during fit.
        self._set_seed(plugin_params, "random_state")
        return super().build_model(data, **plugin_params)

    def generate(self, model: SynthCityModelProtocol, count: int, **gen_params: Any) -> pd.DataFrame:
        # generate() re-seeds from its own random_state when given one
        pinned = "random_state" in self._model_params or "random_state" in gen_params
        if (seed := self.seed) is not None and not pinned:
            gen_params["random_state"] = derive_seed("synthcity-generate", base=seed)

        df = model.generate(count, **gen_params).dataframe()

        if df.shape[0] == 0:
            raise ValueError(f"Generated DataFrame is empty but expected {count} rows.")

        return df
