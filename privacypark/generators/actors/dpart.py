"""DPart engines."""

from __future__ import annotations

import contextlib
import itertools
import math
import random
import warnings

from collections.abc import Iterator, Mapping
from typing import Any, Protocol

import numpy as np
import pandas as pd

from privacypark.generators.actors.base import AbstractActor, BoundsMixin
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
    """Use reproducible noise sources during benchmarks."""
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


@contextlib.contextmanager
def _mi_sensitivity_in_bits() -> Iterator[None]:
    """PATCH: Match sensitivity to dpart's mutual information scores in bits.

    Upstream uses natural logarithms for sensitivity, underestimating the required noise.
    """
    from dpart.utils.dependencies import selection

    in_nats = selection.mi_sensitivity
    selection.mi_sensitivity = lambda n_rows: in_nats(n_rows) / math.log(2)
    try:
        yield
    finally:
        selection.mi_sensitivity = in_nats


@contextlib.contextmanager
def _public_categories(sizes: Mapping[str, int]) -> Iterator[None]:
    """PATCH: Include every public category in histograms and classifier inputs.

    Upstream encodes and counts only observed categories, revealing which categories occur in training.
    ``sizes`` gives each column's public category count (dpart has already encoded its categories as 0..k-1).
    """
    from dpart.methods import probability_tensor
    from dpart.methods.utils.sklearn_encoder import SklearnEncoder
    from sklearn.preprocessing import OrdinalEncoder

    upstream_inputs = SklearnEncoder.fit

    def fit_inputs(self: Any, X: pd.DataFrame) -> None:
        upstream_inputs(self, X)
        for column in X:
            if column in sizes:
                self.encoders[column].set_params(categories=[np.arange(sizes[column], dtype=float)]).fit(X[[column]])

    class PublicBinEncoder(probability_tensor.BinEncoder):
        def fit(self, data: pd.Series) -> None:
            if data.name not in sizes:
                super().fit(data)
                return
            self.dkind = "O"
            self.encoder = OrdinalEncoder(categories=[np.arange(sizes[data.name], dtype=float)]).fit(data.to_frame())

    def fit(self: Any, X: pd.DataFrame, y: pd.Series) -> None:
        joint = X.join(y)
        counts = np.zeros([sizes[column] if column in sizes else joint[column].max() + 1 for column in joint])
        for cell, rows in joint.groupby(list(joint.columns)):
            counts[cell] += len(rows)
        if self.epsilon is not None:
            # Keep upstream's sensitivity: replacing one row changes at most two counts.
            counts = probability_tensor.laplace_mechanism(counts, sensitivity=2, epsilon=self.epsilon)
        self.conditional_dist = probability_tensor.normalise_proba(counts, conditional=True, _clip=True)

    tensor = probability_tensor.ProbabilityTensor
    upstream = probability_tensor.BinEncoder, tensor.fit
    probability_tensor.BinEncoder, tensor.fit = PublicBinEncoder, fit
    SklearnEncoder.fit = fit_inputs
    try:
        yield
    finally:
        probability_tensor.BinEncoder, tensor.fit = upstream
        SklearnEncoder.fit = upstream_inputs


class DPartModelProtocol(Protocol):
    bounds: dict[str, dict[str, Any]]
    methods: dict[str, Any]

    def fit(self, data: pd.DataFrame) -> Any: ...
    def sample(self, count: int) -> pd.DataFrame: ...


@register_provider(
    "dpart",
    pixi_env="env-dpart",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="kbin",
    needs_bounds=True,
)
class DPartActor(BoundsMixin, AbstractActor[DPartModelProtocol]):
    """Run DPart models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from dpart.engines import DPsynthpop, Independent, PrivBayes

        return {"privbayes": PrivBayes, "independent": Independent, "dpsynthpop": DPsynthpop}

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Give each column the data type matching its DP bound."""
        if not self._bounds:
            return data
        data = data.copy()
        for column, bounds in self._bounds.items():
            categories = bounds.get("categories")
            data[column] = data[column].astype(pd.CategoricalDtype(categories) if categories is not None else "float")
        return data

    def _feature_magnitudes(self) -> dict[str, float]:
        """Return the maximum encoded value allowed by each column's public domain."""
        magnitudes: dict[str, float] = {}
        for column, bound in (self._bounds or {}).items():
            categories = bound.get("categories")
            magnitudes[column] = float(max(len(categories) - 1, 0)) if categories is not None else 1.0
        return magnitudes

    def _classifier_data_norm(self) -> float:
        """PATCH: Set DPsynthpop's clipping bound from public bounds.

        Otherwise, diffprivlib measures it from private data. It also rejects the zero bound it measures
        for the first column, whose only predictor is dpart's constant ``__ROOT__`` column.
        """
        # DPart predicts each column from at most two other columns by default.
        largest = sorted(self._feature_magnitudes().values(), reverse=True)[:2]
        return max(math.sqrt(sum(magnitude**2 for magnitude in largest)), 1.0)

    def _default_dpsynthpop_methods(self, data: pd.DataFrame) -> dict[str, Any]:
        from dpart.methods import LinearRegression, LogisticRegression, ProbabilityTensor

        data_norm = self._classifier_data_norm()
        self._log_debug("Using DP logistic regression clipping norm %s", data_norm)
        methods = {}
        for column, values in data.items():
            categories = (self._bounds or {}).get(column, {}).get("categories", [])
            if len(categories) == 1 or values.nunique(dropna=False) == 1:  # noqa: PD101 (count missing values too)
                # Logistic regression needs two classes; this sampler accepts one.
                methods[column] = ProbabilityTensor(n_parents=0)
            elif values.dtype == "category":
                methods[column] = LogisticRegression(data_norm=data_norm)
            else:
                methods[column] = LinearRegression()
        return methods

    def fit(self, model: DPartModelProtocol, data: pd.DataFrame) -> None:
        """Fit the model without any keyword arguments."""
        if self._model_name == "dpsynthpop" and self._model_params.get("epsilon") is not None:
            self.run_metadata["dp_accounting"] = "incomplete"
            self._log_warning(
                "DPsynthpop's epsilon does not account for selecting observed classes or choosing methods from private data."
            )
            for column, method in self._default_dpsynthpop_methods(data).items():
                model.methods.setdefault(column, method)
        if self._model_params.get("epsilon") is None:
            self._log_warning(
                "No 'epsilon' configured for dpart model %r: DPart fits without a privacy budget, "
                "so this run is NOT differentially private.",
                self._model_name,
            )
        if self._bounds:
            self._log_debug("Setting DP bounds: %s", self._bounds)
            model.bounds = self._bounds
        bounds = self._bounds or {}
        sizes = {column: len(bound["categories"]) for column, bound in bounds.items() if "categories" in bound}

        # DPart is noisy during fit ("target X has no specified method", sklearn binning
        # warnings), hence the blanket filter. Privacy warnings must still get through: DPart
        # raises PrivacyLeakWarning when it has to derive bounds or categories from the private
        # data, which changes what the reported epsilon actually covers.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            for category in _privacy_warning_categories():
                warnings.simplefilter("always", category)
            with _seeded_diffprivlib(self.seed), _mi_sensitivity_in_bits(), _public_categories(sizes):
                model.fit(data)
        for entry in caught:
            self._log_warning("DPart reported a privacy issue: %s", entry.message)

    def generate(self, model: DPartModelProtocol, count: int) -> pd.DataFrame:
        """Sample ``count`` rows."""
        return model.sample(count)
