"""TabPFN models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd

from filelock import FileLock

from privacypark.core.exceptions import PrivacyParkError
from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.columns import identify_column_types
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

def _finite_bar_sample(self: Any, logits: Any, t: float = 1.0) -> Any:
    """Inverse-CDF sampling that cannot overflow when float32 bucket mass sums to < 1."""
    import torch

    cum = (logits / t).softmax(-1).cumsum(-1)
    total = cum[..., -1:]
    p = torch.rand(*cum.shape[:-1], 1, device=cum.device) * total
    idx = torch.searchsorted(cum, p).clamp(max=cum.shape[-1] - 1)
    lower = torch.cat([torch.zeros_like(total), cum[..., :-1]], -1).gather(-1, idx)
    frac = ((p - lower) / (cum.gather(-1, idx) - lower)).nan_to_num(nan=0.5).clamp(0.0, 1.0)
    borders = self.borders.to(cum.device)
    return (borders[idx] + (borders[idx + 1] - borders[idx]) * frac).squeeze(-1).cpu()

def _patch_bar_distribution_sampling() -> None:
    """Work around tabpfn's BarDistribution.icdf returning inf (division by an underflowed bucket)."""
    from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution

    FullSupportBarDistribution.sample = _finite_bar_sample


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
        _patch_bar_distribution_sampling()
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

        return {"tabpfn_unsupervised": TabPFNUnsupervisedModel}

    def download_models(self) -> None:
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
                f"{data.shape[1]}. Reduce the number of columns or choose another provider."
            )
        if data.shape[0] > max_rows:
            self._log_warning(
                "TabPFN trains on %i of the %i sample rows, its limit on this device. "
                "Use the recorded training_rows for membership inference attack (MIA) evaluations.",
                max_rows,
                data.shape[0],
            )
            data = data.sample(n=max_rows, replace=False, random_state=self.seed)

        self.run_metadata["training_rows"] = sorted(data.index.tolist())
        self.run_metadata["row_limit"] = max_rows
        self._log_info("Training with %i rows and %i columns", data.shape[0], data.shape[1])

        missing = int(data.isna().to_numpy().sum())
        infinite = int(np.isinf(data.select_dtypes(include="number").to_numpy()).sum())
        if missing or infinite:
            self._log_warning(
                "Input data contains %d NaN and %d Inf values. This may cause issues during generation.",
                missing,
                infinite,
            )
        return data.infer_objects()

    def build_model(self, data: pd.DataFrame) -> TabPFNModelProtocol:  # noqa: ARG002 - declares no model_params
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

        con_cols, cat_cols = identify_column_types(data)

        self._log_info("Feature types: %d categorical, %d continuous", len(cat_cols), len(con_cols))

        # Re-encode categories as consecutive ordinal integers (required by the TabPFN extension).
        data = data.copy()
        self._codes = {}
        for column in cat_cols:
            positions, codes = pd.factorize(data[column], sort=True)
            data[column] = positions
            self._codes[column] = codes.to_numpy()

        categorical = sorted(cast("int", data.columns.get_loc(col)) for col in cat_cols)
        model.set_categorical_features(categorical)
        model.fit(torch.tensor(data.to_numpy(), dtype=torch.float32))
        # fit() also infers categories from cardinality, including continuous columns.
        model.set_categorical_features(categorical)

    def generate(
        self, model: TabPFNModelProtocol, count: int, *, t: float = 1.0, n_permutations: int = 3
    ) -> pd.DataFrame:
        self._log_info(f"Generating {count} samples with n_permutations={n_permutations} and temperature t={t}")
        samples = model.generate_synthetic_data(n_samples=count, t=t, n_permutations=n_permutations)
        synthetic = pd.DataFrame(samples.cpu().numpy(), columns=self._columns)
        if not np.isfinite(synthetic.to_numpy()).all():
            raise PrivacyParkError("TabPFN returned non-finite values or invalid category codes.")
        for column, codes in self._codes.items():
            # Upstream uses the regressor when a categorical target exceeds the class limit.
            positions = synthetic[column].round().clip(0, len(codes) - 1)
            synthetic[column] = positions.map(dict(enumerate(codes)))
        if not np.isfinite(synthetic.to_numpy()).all():
            raise PrivacyParkError("TabPFN returned non-finite values or invalid category codes.")
        return synthetic
