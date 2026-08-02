from __future__ import annotations

import inspect
import logging
import sys
import warnings

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np
import pandas as pd

from filelock import FileLock

from privacypark.core.exceptions import ModelNotFoundError
from privacypark.generators.ctabgan_utils import compute_sigma, infer_column_types
from privacypark.generators.preprocessing import identify_categorical, identify_continuous
from privacypark.utils import deterministic


class ModelProtocol(Protocol):
    """Protocol for model classes used in the actors."""

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> ModelProtocol: ...
    def sample(self, count: int, **kwargs: Any) -> pd.DataFrame: ...


class AbstractActor:
    """Extensible class for generating synthetic data using any model."""

    MODEL_PARAMS: ClassVar[dict[str, Any]] = {}
    FIT_PARAMS: ClassVar[dict[str, Any]] = {}
    GEN_PARAMS: ClassVar[dict[str, Any]] = {}
    MODELS: ClassVar[dict[str, type[ModelProtocol]]] = {}

    def __init__(
        self,
        model_name: str,
        model_params: dict | None = None,
        fit_params: dict | None = None,
        gen_params: dict | None = None,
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

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        return cls.MODELS

    def get_class_name(self) -> str:
        return self.__class__.__name__

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        models = type(self)._load_models()
        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]

    def get_model_instance(self, **kwargs: dict) -> ModelProtocol:
        model_cls = self._get_model_cls(self._model_name)
        self._log_debug("Creating model instance with parameters %s and %s", self._model_params, kwargs)
        return model_cls(**self._model_params, **kwargs)

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        self._log_debug("Fitting model with data shape %s and parameters %s", data.shape, self._fit_params)
        model = self.get_model_instance()
        model.fit(data, **self._fit_params)
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        return model.sample(count, **self._gen_params)

    @deterministic
    def fit_and_generate(self, data: Path | pd.DataFrame, count: int | None = None) -> pd.DataFrame:
        if isinstance(data, Path):
            data = pd.read_parquet(data) if data.suffix == ".parquet" else pd.read_csv(data)

        if count is None:
            count = data.shape[0]

        model = self.fit_model(data)
        return self.generate_data(model, count)


class BuiltinActor(AbstractActor):
    """A generator actor for built-in baseline models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from .builtin.models import HeadModel, IndHistModel, ResampleModel

        return {"head": HeadModel, "resample": ResampleModel, "indhist": IndHistModel}


class SDVActor(AbstractActor):
    """A generator actor for SDV single-table synthesizers."""

    GEN_PARAMS: ClassVar[dict[str, Any]] = {"output_file_path": "disable"}

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        import sdv.single_table

        return getattr(sdv.single_table, model_name)

    def generate_metadata(self, data: pd.DataFrame) -> Any:
        from sdv.metadata import Metadata

        columns = {}
        for name, column in data.items():
            if (
                isinstance(column.dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(column)
                or pd.api.types.is_string_dtype(column)
            ):
                sdtype = "categorical"
            elif pd.api.types.is_bool_dtype(column):
                sdtype = "boolean"
            elif pd.api.types.is_numeric_dtype(column):
                sdtype = "numerical"
            else:
                raise TypeError(f"Unsupported column type: {column.dtype} for column {name}")
            columns[name] = {"sdtype": sdtype}
        return Metadata.load_from_dict({"columns": columns})

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        data = data.infer_objects()  # Convert all columns to their best possible dtypes

        # Convert bool columns to int
        for col in data.select_dtypes("bool"):
            data[col] = data[col].astype(int)  # type: ignore[assignment]
        # Convert category columns to object
        for col in data.select_dtypes("category"):
            data[col] = data[col].astype(object)  # type: ignore[assignment]

        metadata = self.generate_metadata(data)
        metadata._updated = False  # disable warning to save metadata to disk
        self._model_params["metadata"] = metadata
        self._log_debug("Setting metadata for SDV model: %s", metadata)

        return super().fit_model(data)


class SynthCityActor(AbstractActor):
    """A generator actor for SynthCity plugins."""

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        from synthcity.plugins import Plugins

        return Plugins().get_type(model_name)

    def get_model_instance(self, **kwargs: dict) -> ModelProtocol:
        if self._model_name == "pategan" and self._model_params.get("delta") is not None:
            self._log_warning(
                "PATEGAN ignores delta=%s and calculates it from the training data.", self._model_params["delta"]
            )
        return super().get_model_instance(**kwargs)

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        df = model.generate(count, **self._gen_params).dataframe()

        if df.shape[0] == 0:
            msg = f"Generated DataFrame is empty but expected {count} rows."
            raise ValueError(msg)

        if df.shape[0] != count:
            msg = f"Generated DataFrame has {df.shape[0]} rows, but expected {count}."
            self._log_warning(msg)
        return df


class DPartActor(AbstractActor):
    """A generator actor for DPart models."""

    _bounds: dict[str, dict[str, Any]] | None = None

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from dpart.engines import DPsynthpop, Independent, PrivBayes

        return {"privbayes": PrivBayes, "independent": Independent, "dpsynthpop": DPsynthpop}

    def set_bounds(self, bounds: dict[str, dict[str, Any]]) -> None:
        self._bounds = bounds

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        model = self.get_model_instance(**self._fit_params)
        if self._bounds:
            self._log_debug("Setting DP bounds: %s", self._bounds)
            model.bounds = self._bounds
            for column, bounds in self._bounds.items():
                if "categories" in bounds:
                    data[column] = data[column].astype("category")
                else:
                    data[column] = data[column].astype("float")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data)
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        if not isinstance(count, int):
            raise TypeError(f"'count' must be an integer, but got {count!r} (type: {type(count).__name__}).")
        return model.sample(count)


class RAPActor(AbstractActor):
    """A generator actor for RAP models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.rap import RAPModel, RAPSoftmaxModel

        return {"rap": RAPModel, "rapsoftmax": RAPSoftmaxModel}

    def get_model_instance(self, **kwargs: dict) -> ModelProtocol:
        from privacypark import utils

        model = super().get_model_instance(**kwargs)
        # RAPBase hardcodes 0 as seed, which makes every repetition identical regardless of the workflow seed
        if utils.random.RANDOM_SEED is not None:
            model.seed = utils.random.RANDOM_SEED  # type: ignore[attr-defined]
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        return model.generate(count, **self._gen_params)


class CTABGANActor(AbstractActor):
    """A generator actor for CTAB-GAN+ DP."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.ctab_gan_plus_dp import CTABGANSynthesizer

        return {"ctabganplusdp": CTABGANSynthesizer}

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        data = data.infer_objects()
        model = self.get_model_instance()
        model.target_delta = self._fit_params.get("delta", 1e-5)

        if "eps" in self._fit_params:
            model.sigma = compute_sigma(model, data, self._fit_params["eps"], model.target_delta)
        elif "sigma" in self._fit_params:
            model.sigma = self._fit_params["sigma"]
        else:
            raise ValueError("Either 'eps' or 'sigma' must be provided in fit_params.")

        if self._fit_params.get("infer_column_types", False):
            model.fit(data, **infer_column_types(data))
        else:
            model.fit(data, categorical=[], mixed={}, general=[], non_categorical=[])

        self._columns = data.columns
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        return pd.DataFrame(model.sample(count), columns=self._columns)


class PrivatePGMActor(AbstractActor):
    """A generator actor for PrivatePGM models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.privatepgm import AIMModel, MSTModel

        return {"aim": AIMModel, "mst": MSTModel}


class TableDiffusionActor(AbstractActor):
    """A generator actor for TableDiffusion models."""

    COL_NUNIQUE_THRESHOLD = 50
    MODEL_PARAMS: ClassVar[dict[str, Any]] = {"mlflow_logging": False, "epoch_target": 100}

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        tablediffusion_file = __import__("tablediffusion").__file__
        if tablediffusion_file is None:
            raise ImportError("tablediffusion package has no __file__ attribute")
        sys.path.insert(0, str(Path(tablediffusion_file).parent))

        import tablediffusion.models

        return {
            "dpattentionvae": tablediffusion.models.DPattentionVAE_Synthesiser,
            "dpattentiongan": tablediffusion.models.DPattentionGAN_Synthesiser,
            "dpautogan": tablediffusion.models.DPautoGAN_Synthesiser,
            "wgan": tablediffusion.models.WGAN_Synthesiser,
            "pategan": tablediffusion.models.PATEGAN_Synthesiser,
            "saint": tablediffusion.models.SAINT_AE,
            "tablediffusion": tablediffusion.models.TableDiffusion_Synthesiser,
        }

    def get_discrete_columns(self, data: pd.DataFrame) -> list[str]:
        return [
            column
            for column in data.columns
            if (
                data[column].dtype in ("object", "category")
                or pd.api.types.is_bool_dtype(data[column])
                or (
                    pd.api.types.is_integer_dtype(data[column])
                    and data[column].nunique() < type(self).COL_NUNIQUE_THRESHOLD
                )
            )
        ]

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        model = self.get_model_instance()
        fit_params = inspect.signature(model.fit).parameters

        if "n_epochs" in self._fit_params:
            self._log_warning(
                "Ignoring n_epochs=%s in fit_params, using epoch_target=%s from model_params instead.",
                self._fit_params["n_epochs"],
                self._model_params["epoch_target"],
            )
        if "epsilon" in self._fit_params:
            self._log_warning(
                "Ignoring epsilon=%s in fit_params, using epsilon_target=%s from model_params instead.",
                self._fit_params["epsilon"],
                self._model_params["epsilon_target"],
            )

        self._log_info(
            "Training TableDiffusion with epsilon=%s, epochs=%s",
            self._model_params["epsilon_target"],
            self._model_params["epoch_target"],
        )

        kwargs: dict[str, Any] = {
            "n_epochs": self._model_params["epoch_target"],
            "epsilon": self._model_params["epsilon_target"],
        }
        discrete_cols = self.get_discrete_columns(data) if "discrete_columns" in fit_params else []
        self._added_dummy = False

        if "discrete_columns" in fit_params and not discrete_cols:
            self._log_info("No discrete columns detected. Adding dummy categorical column for TableDiffusion.")
            data = data.copy()
            data["_tablediffusion_dummy_"] = "a"
            discrete_cols = ["_tablediffusion_dummy_"]
            self._added_dummy = True

        if "discrete_columns" in fit_params:
            kwargs["discrete_columns"] = discrete_cols
            self._log_info("Identified discrete columns: %s", kwargs["discrete_columns"])
        if "verbose" in fit_params:
            kwargs["verbose"] = self._fit_params.get("verbose", True)

        if "df" in fit_params:
            model.fit(data, **kwargs)
        else:
            model.fit(data.to_numpy(), **kwargs)

        self._columns = data.columns
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        self._log_info("Generating %d samples with TableDiffusion", count)
        sampled_data = model.sample(n=count)  # pyrefly: ignore[missing-argument]  # TableDiffusion uses `n=`, not `count=`

        if isinstance(sampled_data, np.ndarray):
            sampled_data = pd.DataFrame(sampled_data, columns=self._columns)

        if self._added_dummy:
            self._log_info("Removing dummy categorical column from synthetic data")
            return sampled_data.drop(columns=["_tablediffusion_dummy_"])
        return sampled_data


class TabPFNActor(AbstractActor):
    """A generator actor for TabPFN and tabpfn-extensions."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

        return {"tabpfn_unsupervised": TabPFNUnsupervisedModel}

    def download_models(self) -> Path:
        from tabpfn.model_loading import download_all_models, get_cache_dir

        cache_dir = get_cache_dir()
        self._log_info("Using TabPFN cache directory: %s", cache_dir)
        lock_path = Path(cache_dir.parent) / ".tabpfn_download.lock"
        with FileLock(lock_path, timeout=300):
            self._log_info("Downloading TabPFN models to %s", cache_dir)
            download_all_models(cache_dir)
        return cache_dir

    def get_model_instance(self, **kwargs: Any) -> ModelProtocol:
        if self._model_params:
            raise ValueError("TabPFN actor does not accept model parameters.")

        self.download_models()

        import torch

        from tabpfn import TabPFNClassifier, TabPFNRegressor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._log_info("Instantiating TabPFN with torch using %s", device)

        clf = TabPFNClassifier(device=device, ignore_pretraining_limits=False)
        reg = TabPFNRegressor(device=device, ignore_pretraining_limits=False)
        model_cls = self._get_model_cls(self._model_name)
        return model_cls(tabpfn_clf=clf, tabpfn_reg=reg, **kwargs)  # type: ignore[call-arg]

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        import torch

        if data.shape[0] > 100_000:
            self._log_info("Subsampling data from %i to 100,000 rows for TabPFN 2.5", data.shape[0])
            data = data.sample(n=100_000, replace=False)

        self._log_info(
            "Training with %i samples of %i features",
            data.shape[0],
            data.shape[1],
        )

        data_arr = data.to_numpy()
        has_na = pd.isna(data_arr).any()
        # np.isinf doesn't work on object arrays, so check only if numeric
        has_inf = False if data_arr.dtype == object else np.isinf(data_arr).any()
        if has_na or has_inf:
            self._log_warning(
                "Input data contains %d Na and %d Inf values. This may cause issues during generation.",
                pd.isna(data_arr).sum(),
                np.isinf(data_arr).sum() if data_arr.dtype != object else 0,
            )

        model = self.get_model_instance()
        data = data.infer_objects()
        cat_cols = set(identify_categorical(data))
        con_cols = set(identify_continuous(data))
        remain_cols = set(data.columns) - cat_cols - con_cols
        if remain_cols:
            self._log_warning(
                "Columns are neither categorical nor continuous and will be treated as categorical: %s",
                remain_cols,
            )
            cat_cols.update(remain_cols)

        self._log_info(
            "Feature types: %d categorical, %d continuous, %d other",
            len(cat_cols),
            len(con_cols),
            len(remain_cols),
        )

        # tabpfn_extensions expects a list of positional column indices. We sort them for reproducibility:
        model.set_categorical_features(sorted(data.columns.get_loc(col) for col in cat_cols))
        model.fit(torch.tensor(data.to_numpy(), dtype=torch.float32))
        self._columns = data.columns
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        t = self._gen_params.get("t", 1.0)
        n_permutations = self._gen_params.get("n_permutations", 3)

        self._log_info("Generating %d samples with n_permutations=%s and temperature t=%s", count, n_permutations, t)
        synthetic_arr = model.generate_synthetic_data(n_samples=count, t=t, n_permutations=n_permutations)
        synthetic_arr = synthetic_arr.cpu().numpy()

        if np.isnan(synthetic_arr).any() or np.isinf(synthetic_arr).any():
            self._log_warning(
                "Generated data contains %d NaN and %d Inf values. Applying cleanup.",
                np.isnan(synthetic_arr).sum(),
                np.isinf(synthetic_arr).sum(),
            )
            synthetic_arr = np.nan_to_num(
                synthetic_arr,
                nan=0.0,
                posinf=float(np.finfo(np.float32).max / 10),
                neginf=float(np.finfo(np.float32).min / 10),
            )

        return pd.DataFrame(synthetic_arr, columns=self._columns)
