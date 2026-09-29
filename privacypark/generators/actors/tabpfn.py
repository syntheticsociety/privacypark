"""TabPFN models."""

from __future__ import annotations

import contextlib
import math

from collections.abc import Callable, Iterator, Mapping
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


@contextlib.contextmanager
def _bounded_tabpfn_sampling(metadata: dict[str, Any]) -> Iterator[None]:
    """PATCH: Correct invalid samples from TabPFN without drawing new random numbers."""
    import torch

    from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution

    original_sample = FullSupportBarDistribution.sample
    metadata["repaired_samples"] = 0

    def sample(distribution: Any, logits: Any, t: float = 1.0) -> Any:
        if not math.isfinite(t) or t <= 0:
            raise PrivacyParkError(f"Invalid TabPFN temperature t={t}. Set t to a finite number greater than zero.")
        scaled_logits = logits / t
        if (
            torch.isnan(scaled_logits).any()
            or torch.isposinf(scaled_logits).any()
            or not torch.isfinite(scaled_logits).any(dim=-1).all()
        ):
            raise PrivacyParkError(
                "TabPFN returned invalid prediction scores. After dividing by temperature t, "
                "each row must have at least one finite value and no NaN or positive infinity."
            )
        borders = distribution.borders
        widths = borders[1:] - borders[:-1]
        if not torch.isfinite(borders).all() or not torch.isfinite(widths).all() or not (widths >= 0).all():
            raise PrivacyParkError(
                "TabPFN returned invalid sampling ranges. Check that the boundaries are sorted from smallest "
                "to largest and that the boundaries and widths contain no NaN or infinity."
            )

        samples = original_sample(distribution, logits, t=t)
        low, high = borders[0].item(), borders[-1].item()
        invalid = ~torch.isfinite(samples) | (samples < low) | (samples > high)
        repaired = int(invalid.sum().item())
        if not repaired:
            return samples

        nan = torch.isnan(samples)
        # Drawing zero causes 0 / 0 if the first range has zero probability.
        if nan.any() and (scaled_logits[nan.to(scaled_logits.device)].softmax(-1)[..., 0] != 0).any():
            raise PrivacyParkError(
                "TabPFN returned NaN even though the first range has a positive probability. "
                "Check the model's prediction scores."
            )
        samples = torch.nan_to_num(samples, nan=low, neginf=low, posinf=high).clamp(low, high)
        metadata["repaired_samples"] += repaired
        return samples

    FullSupportBarDistribution.sample = sample
    try:
        yield
    finally:
        FullSupportBarDistribution.sample = original_sample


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
                f"{data.shape[1]}. Reduce the number of columns, encode the categorical columns "
                "as ordinals rather than OHE, or choose another provider."
            )
        if data.shape[0] > max_rows:
            self._log_info("Subsampling data from %i to %i rows, TabPFN's limit", data.shape[0], max_rows)
            data = data.sample(n=max_rows, replace=False, random_state=self.seed)

        self.run_metadata["training_rows"] = len(data)
        self.run_metadata["row_limit"] = max_rows
        self._log_info("Training with %i samples of %i features", data.shape[0], data.shape[1])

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

        model.set_categorical_features(sorted(cast("int", data.columns.get_loc(col)) for col in cat_cols))
        model.fit(torch.tensor(data.to_numpy(), dtype=torch.float32))
        self._codes = {col: (data[col].min(), data[col].max()) for col in cat_cols}

    def generate(
        self, model: TabPFNModelProtocol, count: int, *, t: float = 1.0, n_permutations: int = 3
    ) -> pd.DataFrame:
        self._log_info(f"Generating {count} samples with n_permutations={n_permutations} and temperature t={t}")
        with _bounded_tabpfn_sampling(self.run_metadata):
            samples = model.generate_synthetic_data(n_samples=count, t=t, n_permutations=n_permutations)
        synthetic_arr = samples.cpu().numpy()

        count_nan = int(np.isnan(synthetic_arr).sum())
        count_inf = int(np.isinf(synthetic_arr).sum())
        if count_nan or count_inf:
            raise PrivacyParkError(
                f"TabPFN output still contains {count_nan} NaN and {count_inf} infinite values after correcting samples. "
                "Check the model predictions."
            )

        synthetic = pd.DataFrame(synthetic_arr, columns=self._columns)

        # TabPFN works with float32 throughout, and ordinal codes can come back as floating point
        # numbers outside the range the encoder used (e.g. -0.06, or 12.9 for a 5-category column).
        # Round and clip them back so the the inverse transform maps them back correctly.
        for column, (low, high) in self._codes.items():
            synthetic[column] = synthetic[column].round().clip(low, high)
        return synthetic
