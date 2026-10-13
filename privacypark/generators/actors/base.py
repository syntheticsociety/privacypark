"""Shared actor interfaces."""

from __future__ import annotations

import inspect
import logging

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar, cast

import pandas as pd

from privacypark import utils
from privacypark.core.exceptions import ModelNotFoundError, UnknownParameterError
from privacypark.generators.columns import ensure_numpy_dtypes
from privacypark.generators.profiling import phase
from privacypark.utils import deterministic
from privacypark.utils.random import seeded_default_rng


class ModelProtocol(Protocol):
    """Model operations used by actors."""

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, count: int, **kwargs: Any) -> pd.DataFrame: ...


ModelT = TypeVar("ModelT")


def bind_params(hook: Callable[..., Any], params: Mapping[str, Any] | None, section: str) -> dict[str, Any]:
    """Check configured parameters against a method's accepted arguments.

    Keyword-only arguments list the supported parameters and their defaults. A method with
    ``**kwargs`` accepts any parameter so it can pass values to the underlying library.
    Misspelled or unsupported names raise :class:`UnknownParameterError` when the actor is
    created, before a worker starts.
    """
    params = dict(params or {})
    parameters = inspect.signature(hook).parameters.values()
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return params
    accepted = {parameter.name for parameter in parameters if parameter.kind is inspect.Parameter.KEYWORD_ONLY}
    if unknown := set(params) - accepted:
        raise UnknownParameterError(section, sorted(unknown), sorted(accepted), hook.__qualname__)
    return params


def reject_missing_values(data: pd.DataFrame, library: str) -> None:
    """Reject encoded data with missing values."""
    missing = [column for column in data.columns if data[column].isna().any()]
    if not missing:
        return
    names = ", ".join(repr(column) for column in missing[:5]) + (", ..." if len(missing) > 5 else "")
    raise ValueError(
        f"{library} cannot fit data with missing values: column(s) {names} contain them. "
        "Impute or drop the missing values in the original dataset before generating."
    )


# Default delta for Private-PGM, dpmm, RAPSoftmax, and RAP++
DEFAULT_DELTA = 1e-9


def validate_privacy_budget(epsilon: float, delta: float | None = None) -> None:
    """Require positive epsilon and, when supplied, delta strictly between zero and one."""
    if epsilon is None or epsilon <= 0:
        raise ValueError(f"epsilon must be greater than 0, got {epsilon!r}.")
    if delta is not None and not 0 < delta < 1:
        raise ValueError(f"delta must be between 0 and 1, got {delta!r}.")


class BoundsMixin:
    _bounds: dict[str, dict[str, Any]] | None = None

    def set_bounds(self, bounds: dict[str, dict[str, Any]]) -> None:
        self._bounds = bounds


class DomainMixin:
    _domain: Mapping[str, int] | None = None

    def set_domain(self, domain: Mapping[str, int]) -> None:
        self._domain = domain


class AbstractActor(Generic[ModelT]):
    """Base class for synthetic data generators.

    Subclasses customise behaviour by overriding :meth:`prepare_data`,
    :meth:`build_model`, :meth:`seed_model`, :meth:`fit`, and :meth:`generate`. The keyword-only
    arguments of ``build_model``, ``fit``, and ``generate`` declare which keys the actor accepts
    from ``model_params``, ``fit_params``, and ``gen_params``. A ``**kwargs`` argument allows
    any keys and passes them to the underlying library. Unknown keys are rejected when the actor
    is created, before a worker starts.
    """

    _columns: list[Any] | None = None

    def __init__(
        self,
        model_name: str,
        model_params: Mapping[str, Any] | None = None,
        fit_params: Mapping[str, Any] | None = None,
        gen_params: Mapping[str, Any] | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        self._model_name = model_name
        self._seed = seed
        self._model_params = bind_params(self.build_model, model_params, "model_params")
        self._fit_params = bind_params(self.fit, fit_params, "fit_params")
        self._gen_params = bind_params(self.generate, gen_params, "gen_params")
        self.phase_timings: dict[str, float] = {}
        self.run_metadata: dict[str, Any] = {}  # values the worker writes into the run's profile JSON

    def _log(self, level: int, message: str, *args: Any, **kwargs: Any) -> None:
        prefixed = f"[{self.__class__.__name__}] {message}"
        logging.getLogger(__name__).log(level, prefixed, *args, **kwargs)

    def _log_debug(self, *args, **kwargs) -> None:
        self._log(logging.DEBUG, *args, **kwargs)

    def _log_info(self, *args, **kwargs) -> None:
        self._log(logging.INFO, *args, **kwargs)

    def _log_warning(self, *args, **kwargs) -> None:
        self._log(logging.WARNING, *args, **kwargs)

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        return {}

    def _get_model_cls(self, model_name: str) -> type[ModelT]:
        models = self._load_models()
        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]

    @property
    def seed(self) -> int | None:
        """Seed for this run, falling back to the process-wide default when not set explicitly."""
        return self._seed if self._seed is not None else utils.random.RANDOM_SEED

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the training data before it is used to build and fit the model."""
        return data

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> ModelT:  # noqa: ARG002 - data is for overrides
        """Instantiate the model; keyword-only arguments declare the accepted ``model_params``."""
        model_cls = self._get_model_cls(self._model_name)
        self._log_debug("Creating model instance with parameters %s", model_params)
        return model_cls(**model_params)

    def seed_model(self, model: ModelT, seed: int) -> None:
        """Set the random seed on models that support it; otherwise do nothing."""

    def _set_seed(self, params: dict[str, Any], key: str) -> None:
        """Add the run seed unless the user set one."""
        if (seed := self.seed) is not None:
            params.setdefault(key, seed)

    def fit(self, model: ModelT, data: pd.DataFrame, **fit_params: Any) -> None:
        """Fit the model; keyword-only arguments declare the accepted ``fit_params``."""
        cast("ModelProtocol", model).fit(data, **fit_params)

    def generate(self, model: ModelT, count: int, **gen_params: Any) -> pd.DataFrame:
        """Sample from the model; keyword-only arguments declare the accepted ``gen_params``."""
        return cast("ModelProtocol", model).sample(count, **gen_params)

    def fit_model(self, data: pd.DataFrame) -> ModelT:
        self._columns = list(data.columns)
        data = self.prepare_data(data)
        model = self.build_model(data, **self._model_params)
        if (seed := self.seed) is not None:
            self.seed_model(model, seed)
        self._log_debug("Fitting model with data shape %s and parameters %s", data.shape, self._fit_params)
        self.fit(model, data, **self._fit_params)
        return model

    def generate_data(self, model: ModelT, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d rows with parameters %s", count, self._gen_params)
        generated = self.generate(model, count, **self._gen_params)

        if count > 0 and len(generated) == 0:
            raise RuntimeError(f"{self._model_name} generated an empty dataset, but {count} rows were requested.")

        # Several models return fewer rows than asked.
        if len(generated) != count:
            self._log_warning(
                "%s returned %d rows, but %d were requested.",
                self._model_name,
                len(generated),
                count,
            )

        columns = self._columns or list(generated.columns)
        return ensure_numpy_dtypes(generated.iloc[:count].reset_index(drop=True)[columns])

    @deterministic
    def fit_and_generate(self, data: Path | pd.DataFrame, count: int | None = None) -> pd.DataFrame:
        if isinstance(data, Path):
            data = pd.read_parquet(data) if data.suffix == ".parquet" else pd.read_csv(data)

        if count is None:
            count = data.shape[0]

        with seeded_default_rng(self.seed, label=self._model_name):
            with phase(self.phase_timings, "fit"):
                model = self.fit_model(data)
            with phase(self.phase_timings, "generate"):
                return self.generate_data(model, count)
