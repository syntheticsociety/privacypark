"""dpmm marginal models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import (
    DEFAULT_DELTA,
    AbstractActor,
    BoundsMixin,
    validate_privacy_budget,
)
from privacypark.generators.registry import register_provider


PROCESSING_FRACTION = 0.1
NUM_CPUS = 2  # CPU slots reserved per run (default for dpmm)
_DEFAULT_EPSILON = 1.0


class DPMMModelProtocol(Protocol):
    proc: Any
    gen: Any
    random_state: Any

    def set_random_state(self, random_state: Any) -> None: ...
    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def generate(self, **kwargs: Any) -> pd.DataFrame: ...


@register_provider(
    "dpmm",
    pixi_env="env-dpmm",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_cpus=NUM_CPUS,
    needs_bounds=True,
)
class DPMMActor(BoundsMixin, AbstractActor[DPMMModelProtocol]):
    """Run dpmm on validated workflow inputs with fixed PrivTree preprocessing."""

    _domain: dict[str, dict[str, Any]] | None = None

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        from dpmm.pipelines import AIMPipeline, MSTPipeline, PrivBayesPipeline

        from privacypark.generators.actors._dpmm import repair_privbayes

        repair_privbayes()

        return {"aim": AIMPipeline, "mst": MSTPipeline, "privbayes": PrivBayesPipeline}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Translate bounds after the workflow removes public constants and validates data."""
        self._domain = {
            column: {"categories": entry["categories"]}
            if "categories" in entry
            else {"lower": entry["min"], "upper": entry["max"]}
            for column, entry in (self._bounds or {}).items()
        }
        return data

    def build_model(
        self,
        data: pd.DataFrame,
        *,
        epsilon: float = _DEFAULT_EPSILON,
        delta: float = DEFAULT_DELTA,
        n_jobs: int = NUM_CPUS,
        max_model_size: float | None = None,
        compress: bool = True,
    ) -> DPMMModelProtocol:
        """Build dpmm with a fixed 90/10 model and preprocessing budget split."""
        validate_privacy_budget(epsilon, delta)
        gen_kwargs = {}
        if self._model_name == "aim" and len(data.columns) < 2:
            # AIM's default workload needs pairs of columns.
            gen_kwargs["degree"] = 1
        proc_epsilon = epsilon * PROCESSING_FRACTION
        self._log_info(
            "Fitting dpmm:%s with model epsilon=%g and processing epsilon=%g at delta=%g",
            self._model_name,
            epsilon - proc_epsilon,
            proc_epsilon,
            delta,
        )
        pipeline = super().build_model(
            data,
            epsilon=epsilon - proc_epsilon,
            proc_epsilon=proc_epsilon,
            delta=delta,
            n_jobs=n_jobs,
            max_model_size=max_model_size,
            compress=compress,
            gen_kwargs=gen_kwargs,
        )
        # PrivBayes exposes the rho of its measurement half; its structure step is pure-DP
        self.run_metadata.update(delta=delta, cdp_rho=pipeline.gen.generator.rho)
        return pipeline

    def fit(self, model: DPMMModelProtocol, data: pd.DataFrame) -> None:
        """Fit all remaining columns, including constants in the private sample."""
        from privacypark.generators.actors._dpmm import PublicDomainBinner

        model.proc = PublicDomainBinner(binner_settings=model.proc.binner_settings, domain=self._domain)
        model.set_random_state(self.seed)
        model.proc.fit(data)
        # With one bin per column, inference adds no information and can overflow.
        # Otherwise, continue fitting with the binner's random state.
        if any(size > 1 for size in model.proc.bin_domain.values()):
            model.fit(data, random_state=model.random_state)

    def generate(self, model: DPMMModelProtocol, count: int) -> pd.DataFrame:
        """Sample synthetic rows from the fitted model or bins."""
        if all(size == 1 for size in model.proc.bin_domain.values()):
            model.set_random_state(self.seed)
            data = pd.DataFrame(0, index=range(count), columns=list(model.proc.bin_domain))
            return model.proc.inverse_transform(data)
        return model.generate(n_records=count, random_state=self.seed)
