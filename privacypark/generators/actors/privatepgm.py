"""Private-PGM models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from privacypark.generators.actors.base import (
    DEFAULT_DELTA,
    AbstractActor,
    DomainMixin,
    ModelProtocol,
    validate_privacy_budget,
)
from privacypark.generators.registry import register_provider


@register_provider(
    "privatepgm",
    pixi_env="env-privatepgm",
    cpu_pixi_env="env-privatepgm-cpu",
    cpu_env_vars={
        # CPU runs can spend a lot of time compiling XLA kernels. Skipping the expensive
        # optimization passes is 1.40x faster on AIM, and reusing compiled kernels across worker
        # processes another 1.17x. The kernel cache is deleted when the workflow ends.
        "XLA_FLAGS": "--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true",
        "JAX_COMPILATION_CACHE_DIR": "{scratch}/jax-kernel-cache",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
    },
    # When settings.deterministic is true, exclude nondeterministic XLA op implementations and disable autotuning
    deterministic_env_vars={"XLA_FLAGS": "--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0"},
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="kbin",
    num_gpus=0.1,
    needs_domain=True,
)
class PrivatePGMActor(DomainMixin, AbstractActor[ModelProtocol]):
    """Run Private-PGM models."""

    def fit(self, model: ModelProtocol, data: pd.DataFrame, **fit_params: Any) -> None:
        fit_params.setdefault("domain", self._domain)  # explicitely passing a domain takes precedence
        model.fit(data, **fit_params)

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.privatepgm import AIMModel, MSTModel

        return {"aim": AIMModel, "mst": MSTModel}

    def build_model(self, data: pd.DataFrame, *, epsilon: float, delta: float = DEFAULT_DELTA) -> ModelProtocol:
        from privacypark.vendors.privatepgm.cdp2adp import cdp_rho

        # AIM and MST turn this budget into rho the moment fit() starts
        validate_privacy_budget(epsilon, delta)
        self.run_metadata.update(delta=delta, cdp_rho=cdp_rho(epsilon, delta))
        return super().build_model(data, epsilon=epsilon, delta=delta)

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Ensure the data has integer dtype for mbi.

        Continuous features from the kbin encoder (``continuous_binning``, 32 bins by default), get
        encoded as integers 0..n_bins-1, but with float64 dtypes. mbi's Dataset inspects dtypes and
        rejects non-integer dtypes ("Expected integer data, got float64").
        """
        try:
            return data.astype(np.int64)
        except (TypeError, ValueError):
            return data
