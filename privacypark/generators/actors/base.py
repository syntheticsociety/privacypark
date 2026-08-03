"""Shared actor interfaces."""

from __future__ import annotations

import logging

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Generic, Protocol, TypeVar, cast

import pandas as pd

from privacypark.core.exceptions import ModelNotFoundError
from privacypark.utils import deterministic


class ModelProtocol(Protocol):
    """Model operations used by actors."""

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> Any: ...
    def sample(self, count: int, **kwargs: Any) -> pd.DataFrame: ...


ModelT = TypeVar("ModelT")


class AbstractActor(Generic[ModelT]):
    """Base class for synthetic data generators."""

    MODEL_PARAMS: ClassVar[dict[str, Any]] = {}
    FIT_PARAMS: ClassVar[dict[str, Any]] = {}
    GEN_PARAMS: ClassVar[dict[str, Any]] = {}

    def __init__(
        self,
        model_name: str,
        model_params: Mapping[str, Any] | None = None,
        fit_params: Mapping[str, Any] | None = None,
        gen_params: Mapping[str, Any] | None = None,
    ) -> None:
        self._model_name = model_name
        self._model_params = {**self.MODEL_PARAMS, **(model_params or {})}
        self._fit_params = {**self.FIT_PARAMS, **(fit_params or {})}
        self._gen_params = {**self.GEN_PARAMS, **(gen_params or {})}

    def _log(self, level, *args, **kwargs) -> None:
        logger = logging.getLogger(__name__)
        prefix = f"[{self.get_class_name()}]"
        if args:
            message = f"{prefix} {args[0]}"
            new_args = (message, *args[1:])
        else:
            new_args = (prefix,)
        logger.log(level, *new_args, **kwargs)

    def _log_debug(self, *args, **kwargs) -> None:
        self._log(logging.DEBUG, *args, **kwargs)

    def _log_info(self, *args, **kwargs) -> None:
        self._log(logging.INFO, *args, **kwargs)

    def _log_warning(self, *args, **kwargs) -> None:
        self._log(logging.WARNING, *args, **kwargs)

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        return {}

    def get_class_name(self) -> str:
        return self.__class__.__name__

    def _get_model_cls(self, model_name: str) -> type[ModelT]:
        models = self._load_models()
        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]

    def get_model_instance(self, **kwargs: Any) -> ModelT:
        model_cls = self._get_model_cls(self._model_name)
        self._log_debug("Creating model instance with parameters %s and %s", self._model_params, kwargs)
        return model_cls(**self._model_params, **kwargs)

    def fit_model(self, data: pd.DataFrame) -> ModelT:
        self._log_debug("Fitting model with data shape %s and parameters %s", data.shape, self._fit_params)
        model = self.get_model_instance()
        cast("ModelProtocol", model).fit(data, **self._fit_params)
        return model

    def generate_data(self, model: ModelT, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        return cast("ModelProtocol", model).sample(count, **self._gen_params)

    @deterministic
    def fit_and_generate(self, data: Path | pd.DataFrame, count: int | None = None) -> pd.DataFrame:
        if isinstance(data, Path):
            data = pd.read_parquet(data) if data.suffix == ".parquet" else pd.read_csv(data)

        if count is None:
            count = data.shape[0]

        model = self.fit_model(data)
        return self.generate_data(model, count)
