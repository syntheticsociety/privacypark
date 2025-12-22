import inspect
import logging
import os
import sys
import typing
import warnings

from abc import abstractmethod
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import ray

from filelock import FileLock

from privacypark.core.exceptions import ModelNotFoundError
from privacypark.generators.preprocessing import identify_categorical, identify_continuous
from privacypark.utils import deterministic


if typing.TYPE_CHECKING:
    from privacypark.vendors.ctab_gan_plus_dp import CTABGANSynthesizer


class ModelProtocol(Protocol):
    """Protocol for model classes used in the actors."""

    def fit(self, data: pd.DataFrame) -> "ModelProtocol": ...
    def sample(self, count: int, **kwargs) -> pd.DataFrame: ...


class AbstractActor:
    """Extensible class for generating synthetic data using any model."""

    MODEL_PARAMS: typing.ClassVar = {}
    FIT_PARAMS: typing.ClassVar = {}
    GEN_PARAMS: typing.ClassVar = {}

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

    def get_numpy_version(self) -> str:
        return np.__version__

    def _log(self, level, *args, **kwargs) -> None:
        logger = logging.getLogger(__name__)
        prefix = f"[{self.get_class_name()}]"
        if args:
            message = f"{prefix} {args[0]}"
            new_args = (message,) + args[1:]
        else:
            new_args = (prefix,)
        logger.log(level, *new_args, **kwargs)

    def _log_debug(self, *args, **kwargs) -> None:
        self._log(logging.DEBUG, *args, **kwargs)

    def _log_info(self, *args, **kwargs) -> None:
        self._log(logging.INFO, *args, **kwargs)

    def _log_warning(self, *args, **kwargs) -> None:
        self._log(logging.WARNING, *args, **kwargs)

    @abstractmethod
    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        pass

    def get_class_name(self) -> str:
        return self.__class__.__name__

    def _normalize_dataframe_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert JAX objects, or similar, to numpy/python equivalents."""

        def convert_to_numpy(obj):
            if hasattr(obj, "numpy"):
                return obj.numpy()
            if hasattr(obj, "__array__"):
                return np.asarray(obj)
            return obj

        return df.applymap(convert_to_numpy)  # backward compatibility with pandas <2.1.0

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
            data = pd.read_csv(data)

        if count is None:
            count = data.shape[0]

        model = self.fit_model(data)
        return self.generate_data(model, count)

    def fit_and_generate_safe(self, data: pd.DataFrame, count: int, _random_seed_offset: int = 0) -> ray.ObjectRef:
        """Failsafe method that uses in-memory DataFrames as input and output."""
        synth_df = self.fit_and_generate(data, count, _random_seed_offset=_random_seed_offset)
        return ray.put(synth_df)

    def fit_and_generate_csv_string(self, csv_str: str, count: int, _random_seed_offset: int = 0) -> str:
        """Failsafe method that uses in-memory CSV strings as input and output."""
        import io

        self._log_debug("Received CSV string of length %d", len(csv_str))
        data = pd.read_csv(io.StringIO(csv_str))
        self._log_debug("Parsed CSV data with shape %s", data.shape)
        original_columns = data.columns.tolist()
        synth_df = self.fit_and_generate(data, count, _random_seed_offset=_random_seed_offset)
        self._log_debug("Generated synthetic data with shape %s", synth_df.shape)

        # Ensure it's a DataFrame (some models might return other types)
        if not isinstance(synth_df, pd.DataFrame):
            # Convert to DataFrame if needed (e.g., from numpy array or tensor)
            if hasattr(synth_df, "cpu"):
                synth_df = synth_df.cpu().numpy()
            if isinstance(synth_df, np.ndarray):
                synth_df = pd.DataFrame(synth_df, columns=original_columns)
            else:
                # Handle other types by converting to DataFrame
                synth_df = pd.DataFrame(synth_df, columns=original_columns)

        # Convert any non-standard array types (e.g., jaxlib) to native numpy arrays
        synth_df = self._normalize_dataframe_dtypes(synth_df)

        csv_buffer = io.StringIO()
        synth_df.to_csv(csv_buffer, index=False)
        return csv_buffer.getvalue()


@ray.remote
class BuiltinActor(AbstractActor):
    """A Ray actor for generating synthetic data using baseline models."""

    def _get_model_cls(self, model_name: str) -> type:
        from .builtin.models import HeadModel, IndHistModel, ResampleModel

        all_models = {
            "head": HeadModel,
            "resample": ResampleModel,
            "indhist": IndHistModel,
        }

        if model_name not in all_models:
            raise ModelNotFoundError(model_name)

        return all_models[model_name]


@ray.remote
class SDVActor(AbstractActor):
    """A Ray actor for generating synthetic data using SDV."""

    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None) -> None:
        super().__init__(model_name, model_params, fit_params, gen_params)
        self._gen_params["output_file_path"] = "disable"

    def _get_model_cls(self, model_name: str) -> ModelProtocol:
        import sdv.single_table

        return getattr(sdv.single_table, model_name)

    def generate_metadata(self, data: pd.DataFrame) -> "sdv.metadata.Metadata":
        from sdv.metadata import Metadata

        metadata = {
            "columns": {},
        }

        # Iterate over columns to set metadata depending on dtype:
        for col_name, col in data.items():
            col_dtype = col.dtype
            if pd.api.types.is_categorical_dtype(col) or pd.api.types.is_object_dtype(col):
                metadata["columns"][col_name] = {"sdtype": "categorical"}
            elif pd.api.types.is_bool_dtype(col):
                metadata["columns"][col_name] = {"sdtype": "boolean"}
            elif pd.api.types.is_numeric_dtype(col):
                metadata["columns"][col_name] = {"sdtype": "numerical"}
            else:
                raise TypeError(f"Unsupported column type: {col_dtype} for column {col_name}")

        return Metadata.load_from_dict(metadata)

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        from sdv.metadata import Metadata

        data = data.infer_objects()  # Convert all columns to their best possible dtypes

        # Convert bool columns to int
        for col in data.select_dtypes("bool"):
            data[col] = data[col].astype(int)
        # Convert category columns to object
        for col in data.select_dtypes("category"):
            data[col] = data[col].astype(object)

        try:
            metadata = self.generate_metadata(data)
        except Exception as e:
            self._log_warning("Failed to generate SDV metadata: %s. Reverting to SDV detected metadata.", e)
            metadata = Metadata.detect_from_dataframe(data)

        metadata._updated = False  # disable warning to save metadata to disk
        self._model_params["metadata"] = metadata
        self._log_debug("Setting metadata for SDV model: %s", metadata)

        try:
            return super().fit_model(data)
        except Exception as e:
            self._log_warning("Failed to fit SDV model: %s. Reverting to SDV's automatic metadata detection.", e)
            metadata = Metadata.detect_from_dataframe(data)
            metadata._updated = False  # disable warning to save metadata to disk
            self._model_params["metadata"] = metadata
            return super().fit_model(data)


@ray.remote
class SynthCityActor(AbstractActor):
    def _get_model_cls(self, model_name: str):
        from synthcity.plugins import Plugins

        return Plugins().get_type(model_name)

    def generate_data(self, model, count: int):
        self._log_debug("[%s] Generating %d samples with parameters %s", self.get_class_name(), count, self._gen_params)
        df = model.generate(count, **self._gen_params).dataframe()

        if df.shape[0] == 0:
            msg = f"Generated DataFrame is empty but expected {count} rows."
            raise ValueError(msg)

        if df.shape[0] != count:
            msg = f"Generated DataFrame has {df.shape[0]} rows, but expected {count}."
            self._log_warning(msg)
        return df


@ray.remote
class DPartActor(AbstractActor):
    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None) -> None:
        super().__init__(model_name, model_params, fit_params, gen_params)
        self._bounds = None

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        from dpart.engines import DPsynthpop, Independent, PrivBayes

        models = {"privbayes": PrivBayes, "independent": Independent, "dpsynthpop": DPsynthpop}

        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]

    def set_bounds(self, bounds: dict[str, dict[str, typing.Any]]) -> None:
        """Set bounds for the DPart model."""
        self._bounds = bounds

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        model = self.get_model_instance()
        if self._bounds:
            self._log_debug("Setting DP bounds: %s", self._bounds)
            model.bounds = self._bounds

            # Convert columns to appropriate dtypes based on bounds
            for col, bounds in self._bounds.items():
                if "categories" in bounds:
                    data[col] = data[col].astype("category")
                else:
                    data[col] = data[col].astype("float")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data)
        return model

    def generate_data(self, model: ModelProtocol, count: int) -> pd.DataFrame:
        if not isinstance(count, int):
            msg = f"'count' must be an integer, but got {count!r} (type: {type(count).__name__})."
            raise TypeError(msg)

        return model.sample(count)


@ray.remote
class RAPActor(AbstractActor):
    """A Ray actor for generating synthetic data using RAP."""

    def _get_model_cls(self, model_name: str):
        from privacypark.vendors.rap import RAPModel, RAPSoftmaxModel

        all_models = {"rap": RAPModel, "rapsoftmax": RAPSoftmaxModel}

        if model_name not in all_models:
            raise ModelNotFoundError(model_name)

        return all_models[model_name]

    def generate_data(self, model, count: int):
        self._log_debug("Generating %d samples with parameters %s", count, self._gen_params)
        return model.generate(count, **self._gen_params)


@ray.remote
class CTABGANActor(AbstractActor):
    def _get_model_cls(self, model_name: str) -> type["CTABGANSynthesizer"]:
        from privacypark.vendors.ctab_gan_plus_dp import CTABGANSynthesizer

        if model_name != "ctabganplusdp":
            raise ModelNotFoundError(model_name)

        return CTABGANSynthesizer

    def compute_sigma(
        self,
        model: "CTABGANSynthesizer",
        data: pd.DataFrame,
        target_eps: float,
        target_delta: float,
        tol: float = 1e-6,
    ) -> float:
        from scipy.optimize import minimize

        from privacypark.vendors.ctab_gan_plus_dp.rdp_accountant import compute_rdp, get_privacy_spent

        lmbds = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        q = model.micro_batch_size / data.shape[0]
        if q <= 0 or q >= 1:
            model.micro_batch_size = max(1, int(0.1 * data.shape[0]))
            self._log_warning(
                "Sampling rate q must be between 0 and 1, but got %f. Setting q to 0.1. and micro_batch_size to %d",
                q,
                model.micro_batch_size,
            )
            q = model.micro_batch_size / data.shape[0]

        steps_per_epoch = max(1, data.shape[0] // model.batch_size)
        steps = model.epochs * steps_per_epoch

        def calculate_eps(sigma: float):
            rdp = compute_rdp(q, sigma, steps, lmbds)
            eps, _, _ = get_privacy_spent(lmbds, rdp, target_delta=target_delta)
            return eps

        # Define objective function for Nelder-Mead (minimize absolute difference)
        def objective_nm(sigma_log: np.ndarray) -> float:
            eps = calculate_eps(10 ** sigma_log[0])
            return (eps - target_eps) ** 2

        # Use middle point as initial guess
        initial_guess = [1.0]
        result = minimize(objective_nm, initial_guess, method="Nelder-Mead", tol=tol)
        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")

        sigma = 10 ** float(result.x[0])
        obtained_eps = calculate_eps(sigma)
        self._log_info(
            "DP Sigma optimization terminated with sigma=%f for eps=%f (target_eps=%f, delta=%f)",
            sigma,
            calculate_eps(sigma),
            target_eps,
            target_delta,
        )
        if abs(obtained_eps - target_eps) > tol:
            self._log_warning("Optimization may not have converged: eps=%s, target_eps=%s.", obtained_eps, target_eps)
        return sigma

    def infer_column_types(
        self,
        df: pd.DataFrame,
        mixed_high_frequency_threshold: float = 0.05,
        mixed_mode_max_ratio: float = 0.5,
        cat_min_unique_threshold: int = 50,
        continuous_as_general: bool = False,
    ) -> dict:
        """Automatically infer column types for CTABGANSynthesizer's DataTransformer.

        Returns:
            dict: A dictionary with the following keys:
                - "categorical": List of indices for columns that are categorical.
                - "mixed": Dictionary mapping column indices to modal values for mixed-type columns.
                - "general": List of indices for continuous columns requiring simple normalization.
                - "non_categorical": List of indices for integer columns treated as continuous.

        """
        categorical = []  # Index of categorical columns
        mixed = {}  # Dict mapping column index to modal values
        general = []  # Index of continuous columns that need simple normalization
        non_categorical = []  # Index of integer columns that should be treated as continuous

        # Add logs for all dtypes before:
        self._log_debug("Column dtypes before inference:\n%s", df.dtypes)

        # Analyze each column
        for i, col_name in enumerate(df.columns):
            col = df[col_name]
            n_unique = col.nunique()
            is_numeric = pd.api.types.is_numeric_dtype(col)

            # Check if column has integer values
            is_integer = pd.api.types.is_integer_dtype(col) or (
                is_numeric and np.all(col.dropna() == col.dropna().astype(int))
            )

            # Categorical detection
            if not is_numeric or (is_integer and n_unique <= cat_min_unique_threshold):
                categorical.append(i)
                category_reason = "non-numeric" if not is_numeric else f"integer with {n_unique} unique values"
                self._log_debug(f"Column {i} ({col_name}): categorical - {category_reason}")
                continue

            # Mixed column detection - check for modal values in otherwise continuous data
            if is_numeric:
                value_counts = col.value_counts(normalize=True)
                # Find values that appear with unusually high frequency (potential modes)
                modes = value_counts[value_counts > mixed_high_frequency_threshold].index.tolist()
                if len(modes) > 0 and len(modes) < n_unique * mixed_mode_max_ratio:
                    # This looks like a mixed column with modes
                    mixed[i] = modes
                    self._log_debug(f"Column {i} ({col_name}): mixed - numeric with {len(modes)} modal values")
                    continue

            # Integer columns that should be treated as continuous
            if is_integer and n_unique > cat_min_unique_threshold:
                categorical.append(i)  # Added to both 'categorical' and 'non_categorical', not 'general'
                non_categorical.append(i)
                self._log_debug(f"Column {i} ({col_name}): integer as continuous - {n_unique} unique values")
                continue

            if continuous_as_general:
                general.append(i)
                self._log_debug(f"Column {i} ({col_name}): continuous as general - {n_unique} unique values")
            else:  # GMM mode-based trasnformation with softmax instead
                self._log_debug(f"Column {i} ({col_name}): continuous (GMM mode-based)")

        self._log_info(
            "Column type inference complete: %d categorical, %d mixed, %d general, %d non-categorical",
            len(categorical),
            len(mixed),
            len(general),
            len(non_categorical),
        )

        return {
            "categorical": categorical,
            "mixed": mixed,
            "general": general,
            "non_categorical": non_categorical,
        }

    def fit_model(self, data: pd.DataFrame) -> tuple["CTABGANSynthesizer", list]:
        data = data.infer_objects()  # Convert all columns to their best possible dtypes
        model = self.get_model_instance()

        model.target_delta = self._fit_params.get("delta", 1e-5)

        if "eps" in self._fit_params:
            eps = self._fit_params["eps"]
            model.sigma = self.compute_sigma(model, data, eps, model.target_delta)
        elif "sigma" in self._fit_params:
            model.sigma = self._fit_params["sigma"]
        else:
            raise ValueError("Either 'eps' or 'sigma' must be provided in fit_params.")

        if self._fit_params.get("infer_column_types", False):
            column_types = self.infer_column_types(data)
            model.fit(data, **column_types)
        else:
            # Default: treat all columns as continuous with GMM mode-based transformation
            # This is safer than marking all as categorical
            model.fit(data, categorical=[], mixed={}, general=[], non_categorical=[])

        return (model, data.columns)

    def generate_data(self, model_columns: tuple["CTABGANSynthesizer", list], count: int) -> pd.DataFrame:
        model, columns = model_columns
        arr = model.sample(count)
        return pd.DataFrame(arr, columns=columns)


@ray.remote
class PrivatePGMActor(AbstractActor):
    def _get_model_cls(self, model_name: str):
        from privacypark.vendors.privatepgm import AIMModel, MSTModel

        models = {"aim": AIMModel, "mst": MSTModel}

        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]


@ray.remote
class TableDiffusionActor(AbstractActor):
    COL_NUNIQUE_THRESHOLD = 50
    MODEL_PARAMS: typing.ClassVar = {"mlflow_logging": False, "epoch_target": 100}

    def _get_model_cls(self, model_name: str):
        tablediffusion_path = os.path.dirname(__import__("tablediffusion").__file__)
        if tablediffusion_path not in sys.path:
            sys.path.insert(0, tablediffusion_path)

        import tablediffusion.models

        all_models = {
            "dpattentionvae": tablediffusion.models.DPattentionVAE_Synthesiser,
            "dpattentiongan": tablediffusion.models.DPattentionGAN_Synthesiser,
            "dpautogan": tablediffusion.models.DPautoGAN_Synthesiser,
            "wgan": tablediffusion.models.WGAN_Synthesiser,
            "pategan": tablediffusion.models.PATEGAN_Synthesiser,
            "saint": tablediffusion.models.SAINT_AE,
            "tablediffusion": tablediffusion.models.TableDiffusion_Synthesiser,
        }

        if model_name in all_models:
            return all_models[model_name]
        raise ModelNotFoundError(model_name)

    def get_discrete_columns(self, data: pd.DataFrame):
        return [
            col
            for col in data.columns
            if (
                data[col].dtype in ("object", "category")
                or pd.api.types.is_bool_dtype(data[col])
                or (pd.api.types.is_integer_dtype(data[col]) and data[col].nunique() < type(self).COL_NUNIQUE_THRESHOLD)
            )
        ]

    def fit_model(self, data: pd.DataFrame):
        model = self.get_model_instance()
        model_fit_params = inspect.signature(model.fit).parameters

        def has_kwargs(kw):
            return kw in model_fit_params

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

        # Fit the model
        kwargs = {
            "n_epochs": self._model_params["epoch_target"],
            "epsilon": self._model_params["epsilon_target"],
        }

        # Workaround for TableDiffusion bug: add dummy categorical if no discrete columns
        discrete_cols = self.get_discrete_columns(data) if has_kwargs("discrete_columns") else []
        added_dummy = False

        if has_kwargs("discrete_columns") and not discrete_cols:
            # TableDiffusion has a bug when there are no categorical columns
            # Add a dummy categorical column as a workaround
            self._log_info(
                "No discrete columns detected. Adding dummy categorical column to work around TableDiffusion bug."
            )
            data = data.copy()
            data["_tablediffusion_dummy_"] = 0
            discrete_cols = ["_tablediffusion_dummy_"]
            added_dummy = True

        if has_kwargs("discrete_columns"):
            kwargs["discrete_columns"] = discrete_cols
            self._log_info("Identified discrete columns: %s", kwargs["discrete_columns"])
        if has_kwargs("verbose"):
            kwargs["verbose"] = self._fit_params.get("verbose", True)

        # TableDiffusion model expects DataFrame, but WGAN/PATEGAN/etc expect NumPy arrays
        # Check if the fit method expects 'df' parameter (TableDiffusion) or generic data
        if "df" in model_fit_params:
            # TableDiffusion_Synthesiser expects DataFrame
            model.fit(data, **kwargs)
        else:
            # WGAN, PATEGAN, DPautoGAN, DPattentionGAN expect NumPy arrays
            model.fit(data.to_numpy(), **kwargs)

        return (model, data.columns, added_dummy)

    def generate_data(self, model_columns_dummy, count: int):
        model, columns, added_dummy = model_columns_dummy
        self._log_info(f"Generating {count} samples with TableDiffusion")
        sampled_data = model.sample(n=count)

        if isinstance(sampled_data, np.ndarray):
            sampled_data = pd.DataFrame(sampled_data, columns=columns)

        # Remove dummy column if we added it
        if added_dummy:
            self._log_info("Removing dummy categorical column from synthetic data")
            return sampled_data.drop(columns=["_tablediffusion_dummy_"])
        return sampled_data


@ray.remote
class TabPFNActor(AbstractActor):
    """A Ray actor for generating synthetic data using TabPFN and TabPFN-Extensions."""

    def _get_model_cls(self, model_name: str):
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

        if model_name != "tabpfn_unsupervised":
            raise ModelNotFoundError(model_name)

        return TabPFNUnsupervisedModel

    def download_models(self) -> None:
        from tabpfn.model_loading import download_all_models, get_cache_dir

        cache_dir = get_cache_dir()
        self._log_info("Using TabPFN cache directory: %s", cache_dir)

        # Use filelock for thread-safe downloads
        lock_path = Path(cache_dir.parent) / ".tabpfn_download.lock"
        with FileLock(lock_path, timeout=300):
            self._log_info("Downloading TabPFN models to %s", cache_dir)
            download_all_models(cache_dir)

        return cache_dir

    def get_model_instance(self):
        if len(self._model_params) > 0:
            raise ValueError("TabPFN actor does not accept model parameters.")

        self.download_models()
        # Import TabPFNClassifier for categorical features and TabPFNRegressor for numerical features
        import torch

        from tabpfn import TabPFNClassifier, TabPFNRegressor

        # log if GPU is available:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._log_info("Instantiating TabPFN with torch using %s", device)

        clf = TabPFNClassifier(device=device, ignore_pretraining_limits=False)
        reg = TabPFNRegressor(device=device, ignore_pretraining_limits=False)
        model_cls = self._get_model_cls(self._model_name)
        return model_cls(tabpfn_clf=clf, tabpfn_reg=reg)

    def fit_model(self, data: pd.DataFrame) -> tuple:
        import torch

        # Subsample to pretraining limit
        if data.shape[0] > 100_000:
            self._log_info("Subsampling data from %i to 100,000 rows for TabPFN 2.5", data.shape[0])
            data = data.sample(n=100_000, replace=False)

        self._log_info(
            "Training %s with %i samples of %i features",
            self.get_class_name(),
            data.shape[0],
            data.shape[1],
        )

        # Check for potential numerical issues
        data_arr = data.to_numpy()
        has_nan = np.isnan(data_arr).any()
        has_inf = np.isinf(data_arr).any()
        if has_nan or has_inf:
            nan_count = np.isnan(data_arr).sum()
            inf_count = np.isinf(data_arr).sum()
            self._log_warning(
                "Input data contains %d NaN and %d Inf values. This may cause issues during generation.",
                nan_count,
                inf_count,
            )

        model = self.get_model_instance()

        data = data.infer_objects()
        cat_cols = set(identify_categorical(data))
        con_cols = set(identify_continuous(data))
        remain_cols = set(data.columns) - cat_cols - con_cols
        if len(remain_cols) > 0:
            self._log_warning(
                "The following columns are neither categorical nor continuous: %s. They will be considered as categorical.",
                remain_cols,
            )
            cat_cols.update(remain_cols)

        # Log feature type breakdown
        self._log_info(
            "Feature types: %d categorical, %d continuous, %d other",
            len(cat_cols),
            len(con_cols),
            len(remain_cols),
        )

        model.set_categorical_features(cat_cols)

        model.fit(torch.tensor(data.to_numpy(), dtype=torch.float32))
        return (model, data.columns)

    def generate_data(self, model_columns: tuple, count: int) -> pd.DataFrame:
        t = self._gen_params.get("t", 1.0)
        n_permutations = self._gen_params.get("n_permutations", 3)

        self._log_info(f"Generating {count} samples with n_permutations={n_permutations} and temperature t={t}")
        model, columns = model_columns
        synthetic_arr = model.generate_synthetic_data(n_samples=count, t=t, n_permutations=n_permutations)
        synthetic_arr = synthetic_arr.cpu().numpy()

        if np.isnan(synthetic_arr).any() or np.isinf(synthetic_arr).any():
            total_nan = np.isnan(synthetic_arr).sum()
            total_inf = np.isinf(synthetic_arr).sum()
            self._log_warning(f"Generated data contains {total_nan} NaN and {total_inf} Inf values. Applying cleanup.")
            synthetic_arr = np.nan_to_num(
                synthetic_arr,
                nan=0.0,
                posinf=float(np.finfo(np.float32).max / 10),
                neginf=float(np.finfo(np.float32).min / 10),
            )

        return pd.DataFrame(synthetic_arr, columns=columns)
