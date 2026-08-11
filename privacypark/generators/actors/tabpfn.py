"""TabPFN models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd

from filelock import FileLock

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.columns import identify_categorical, identify_continuous
from privacypark.generators.devices import torch_device
from privacypark.generators.registry import register_provider


# tabpfn is slow on CPU. We could set TABPFN_ALLOW_CPU_LARGE_DATASET, even ignore limits with
# ignore_pretraining_limits=False, but it is best to run this model within reasonable limits
MAX_SAMPLES_ON_CPU = 1_000


class TensorProtocol(Protocol):
    def cpu(self) -> TensorProtocol: ...
    def numpy(self) -> np.ndarray: ...


class TabPFNModelProtocol(Protocol):
    def set_categorical_features(self, indices: list[int]) -> None: ...
    def fit(self, data: Any) -> Any: ...
    def generate_synthetic_data(self, **kwargs: Any) -> TensorProtocol: ...


DEFAULT_TABPFN_MODEL_VERSION = "v2.5"  # last public TabPFN model

#: How long a worker waits for another worker to finish downloading checkpoints
DOWNLOAD_LOCK_TIMEOUT = 300


def _pin_model_version() -> None:
    """Pin tabpfn to the public v2.5 model weights."""
    from tabpfn.constants import ModelVersion
    from tabpfn.settings import settings

    settings.tabpfn.model_version = ModelVersion(DEFAULT_TABPFN_MODEL_VERSION)


@register_provider(
    "tabpfn",
    pixi_env="env-tabpfn",
    cpu_pixi_env="env-tabpfn-cpu",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_gpus=0.5,
    env_vars={"TABPFN_NO_BROWSER": "1"},  # no GUI, no browser to login for accessing models
)
class TabPFNActor(AbstractActor[TabPFNModelProtocol]):
    """Run TabPFN and tabpfn-extensions."""

    @staticmethod
    def _load_models() -> Mapping[str, type[Any]]:
        _pin_model_version()
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

        return {"tabpfn_unsupervised": TabPFNUnsupervisedModel}

    def download_models(self) -> Path:
        """Fetch TabPFN pre-trained models."""
        _pin_model_version()

        from tabpfn.model_loading import download_model, get_cache_dir, resolve_model_path
        from tabpfn.settings import settings

        version = settings.tabpfn.model_version
        cache_dir = get_cache_dir()
        self._log_info("Using TabPFN cache directory: %s", cache_dir)
        lock_path = Path(cache_dir.parent) / ".tabpfn_download.lock"
        with FileLock(lock_path, timeout=DOWNLOAD_LOCK_TIMEOUT):
            cache_dir.mkdir(parents=True, exist_ok=True)
            for which in ("classifier", "regressor"):
                paths, _, names, _ = resolve_model_path(None, which, version.value)
                path, name = paths[0], names[0]
                if path.exists():
                    continue
                self._log_info("Downloading TabPFN %s %s to %s", version.value, name, cache_dir)
                result = download_model(to=path, version=version, which=which, model_name=name)
                if result != "ok":
                    raise RuntimeError(f"Could not download TabPFN checkpoint {name}: {result}")
        return cache_dir

    def limits(self) -> tuple[int, int]:
        """Return a tuple of row and feature limits we enforce for TabPFN here."""
        _pin_model_version()

        from tabpfn.inference_config import InferenceConfig, cpu_sample_limit
        from tabpfn.settings import settings

        try:
            config = InferenceConfig.get_default("multiclass", settings.tabpfn.model_version)
            max_rows, max_features = config.MAX_NUMBER_OF_SAMPLES, config.MAX_NUMBER_OF_FEATURES
        except ValueError:
            max_rows, max_features = (
                cpu_sample_limit(settings.tabpfn.model_version),
                InferenceConfig.MAX_NUMBER_OF_FEATURES,
            )
        if torch_device() == "cpu":
            max_rows = min(max_rows, MAX_SAMPLES_ON_CPU)
        return max_rows, max_features

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        max_rows, max_features = self.limits()
        if data.shape[1] > max_features:
            raise ValueError(
                f"TabPFN accepts at most {max_features} features, but the encoded data has "
                f"{data.shape[1]}. Reduce the number of columns, encode the categorical columns "
                "as ordinals rather than OHE, or choose another provider."
            )
        if data.shape[0] > max_rows:
            self._log_info("Subsampling data from %i to %i rows, TabPFN's limit", data.shape[0], max_rows)
            data = data.sample(n=max_rows, replace=False, random_state=self.seed)

        self._log_info("Training with %i samples of %i features", data.shape[0], data.shape[1])

        data_arr = data.to_numpy()
        has_na = pd.isna(data_arr).any()
        has_inf = False if data_arr.dtype == object else np.isinf(data_arr).any()
        if has_na or has_inf:
            _count_nan = pd.isna(data_arr).sum()
            _count_inf = np.isinf(data_arr).sum() if data_arr.dtype != object else 0
            self._log_warning(
                f"Input data contains {_count_nan} Na and {_count_inf} Inf values. This may cause issues during generation."
            )
        return data.infer_objects()

    def build_model(self, data: pd.DataFrame) -> TabPFNModelProtocol:  # noqa: ARG002 - declares no model_params
        _pin_model_version()
        self.download_models()

        from tabpfn import TabPFNClassifier, TabPFNRegressor

        device = torch_device()
        self._log_info(f"Instantiating TabPFN with torch using {device}")

        clf = TabPFNClassifier(device=device)
        reg = TabPFNRegressor(device=device)
        model_factory = cast("Callable[..., TabPFNModelProtocol]", self._get_model_cls(self._model_name))
        return model_factory(tabpfn_clf=clf, tabpfn_reg=reg)

    def fit(self, model: TabPFNModelProtocol, data: pd.DataFrame) -> None:
        import torch

        cat_cols = set(identify_categorical(data))
        con_cols = set(identify_continuous(data))

        self._log_info("Feature types: %d categorical, %d continuous", len(cat_cols), len(con_cols))

        model.set_categorical_features(sorted(cast("int", data.columns.get_loc(col)) for col in cat_cols))
        model.fit(torch.tensor(data.to_numpy(), dtype=torch.float32))
        self._codes = {col: (data[col].min(), data[col].max()) for col in cat_cols}

    def generate(
        self, model: TabPFNModelProtocol, count: int, *, t: float = 1.0, n_permutations: int = 3
    ) -> pd.DataFrame:
        self._log_info(f"Generating {count} samples with n_permutations={n_permutations} and temperature t={t}")
        synthetic_arr = model.generate_synthetic_data(n_samples=count, t=t, n_permutations=n_permutations).cpu().numpy()

        if np.isnan(synthetic_arr).any() or np.isinf(synthetic_arr).any():
            _count_nan = np.isnan(synthetic_arr).sum()
            _count_inf = np.isinf(synthetic_arr).sum()
            self._log_warning(f"Generated data contained {_count_nan} NaN and {_count_inf} Inf values.")
            synthetic_arr = np.nan_to_num(
                synthetic_arr,
                nan=0.0,
                posinf=np.finfo(np.float32).max / 10,
                neginf=np.finfo(np.float32).min / 10,
            )

        synthetic = pd.DataFrame(synthetic_arr, columns=self._columns)

        # TabPFN works with float32 throughout, and ordinal codes can come back as floating point
        # numbers outside the range the encoder used (e.g. -0.06, or 12.9 for a 5-category column).
        # Round and clip them back so the the inverse transform maps them back correctly.
        for column, (low, high) in self._codes.items():
            synthetic[column] = synthetic[column].round().clip(low, high)
        return synthetic
