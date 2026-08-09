"""DPart engines."""

from __future__ import annotations

import contextlib
import itertools
import random
import warnings

from collections.abc import Iterator, Mapping
from typing import Any, Protocol

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import register_provider
from privacypark.utils.random import derive_seed


def _privacy_warning_categories() -> tuple[type[Warning], ...]:
    """Warning classes that must never be suppressed while fitting a DP model."""
    try:
        from diffprivlib.utils import PrivacyLeakWarning
    except ImportError:  # diffprivlib only ships with the dpart environment
        return ()
    return (PrivacyLeakWarning,)


@contextlib.contextmanager
def _seeded_diffprivlib(seed: int | None) -> Iterator[None]:
    """Replaces diffprivlib's DP noise source, ``secrets.SystemRandom``, with a seeded PRNG.

    dpart's own noise comes from numpy's global generator, which the worker seeds correctly. But the
    diffprivlib library draws its DP noise from ``secrets.SystemRandom`` and from an unseeded
    ``np.random.default_rng()``, both unpredictable sources of entropy that are very useful for
    production use. As a benchmark, privacypark needs reproducibility so we replace both sources
    with seeded PRNGs, derived from the run seed.
    """
    if seed is None:
        yield
        return
    try:
        from diffprivlib.mechanisms import base as dp_base
    except ImportError:  # Defensive check, diffprivlib is used only for the dpart environment
        yield
        return

    mechanisms = itertools.count()

    class _SeededSecrets:
        """Stand-in for the ``secrets`` module bound inside ``diffprivlib.mechanisms.base``."""

        @staticmethod
        def SystemRandom() -> random.Random:
            return random.Random(derive_seed("diffprivlib", next(mechanisms), base=seed))  # noqa: S311

    original_secrets = dp_base.secrets
    dp_base.secrets = _SeededSecrets()
    try:
        yield
    finally:
        dp_base.secrets = original_secrets


class DPartModelProtocol(Protocol):
    bounds: dict[str, dict[str, Any]]

    def fit(self, data: pd.DataFrame) -> Any: ...
    def sample(self, count: int) -> pd.DataFrame: ...


@register_provider(
    "dpart",
    pixi_env="env-dpart",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    needs_bounds=True,
)
class DPartActor(AbstractActor[DPartModelProtocol]):
    """Run DPart models."""

    _bounds: dict[str, dict[str, Any]] | None = None

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from dpart.engines import DPsynthpop, Independent, PrivBayes

        return {"privbayes": PrivBayes, "independent": Independent, "dpsynthpop": DPsynthpop}

    def set_bounds(self, bounds: dict[str, dict[str, Any]]) -> None:
        self._bounds = bounds

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Give each column the data type matching its DP bound."""
        if not self._bounds:
            return data
        data = data.copy()
        for column, bounds in self._bounds.items():
            data[column] = data[column].astype("category" if "categories" in bounds else "float")
        return data

    def _reject_constant_columns(self, data: pd.DataFrame) -> None:
        """Reject constant columns, which DPsynthpop fails on anyway."""
        constant = [column for column in data.columns if data[column].nunique(dropna=False) <= 1]
        if not constant:
            return
        listed = ", ".join(repr(column) for column in constant)
        msg = (
            f"DPsynthpop fits a classifier per column and cannot use column(s) {listed}, which hold "
            "a single value. Drop them from the domain configuration (a constant column carries "
            "nothing for a generator to model), or use 'dpart:privbayes' or 'dpart:independent', "
            "which handle them."
        )
        raise ValueError(msg)

    def fit(self, model: DPartModelProtocol, data: pd.DataFrame) -> None:
        """Fit the model without any keyword arguments."""
        if self._model_name == "dpsynthpop":
            self._reject_constant_columns(data)
        if self._model_params.get("epsilon") is None:
            self._log_warning(
                "No 'epsilon' configured for dpart model %r: DPart fits without a privacy budget, "
                "so this run is NOT differentially private.",
                self._model_name,
            )
        if self._bounds:
            self._log_debug("Setting DP bounds: %s", self._bounds)
            model.bounds = self._bounds

        # DPart is noisy during fit ("target X has no specified method", sklearn binning
        # warnings), hence the blanket filter. Privacy warnings must still get through: DPart
        # raises PrivacyLeakWarning when it has to derive bounds or categories from the private
        # data, which changes what the reported epsilon actually covers.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            for category in _privacy_warning_categories():
                warnings.simplefilter("always", category)
            with _seeded_diffprivlib(self.seed):
                model.fit(data)
        for entry in caught:
            self._log_warning("DPart reported a privacy issue: %s", entry.message)

    def generate(self, model: DPartModelProtocol, count: int) -> pd.DataFrame:
        return model.sample(count)
