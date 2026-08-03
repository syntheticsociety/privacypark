"""TabPFN models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd

from filelock import FileLock

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.preprocessing import identify_categorical, identify_continuous
from privacypark.generators.registry import register_provider


class TensorProtocol(Protocol):
    def cpu(self) -> TensorProtocol: ...
    def numpy(self) -> np.ndarray: ...


class TabPFNModelProtocol(Protocol):
    def set_categorical_features(self, indices: list[int]) -> None: ...
    def fit(self, data: Any) -> Any: ...
    def generate_synthetic_data(self, **kwargs: Any) -> TensorProtocol: ...


@register_provider(
    "tabpfn",
    pixi_env="env-tabpfn",
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="minmax",
    num_gpus=0.5,
    encode_categorical=True,
)
class TabPFNActor(AbstractActor[TabPFNModelProtocol]):
    """Run TabPFN and tabpfn-extensions."""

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

    def get_model_instance(self, **kwargs: Any) -> TabPFNModelProtocol:
        if self._model_params:
            raise ValueError("TabPFN actor does not accept model parameters.")

        self.download_models()

        import torch

        from tabpfn import TabPFNClassifier, TabPFNRegressor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._log_info(f"Instantiating TabPFN with torch using {device}")

        clf = TabPFNClassifier(device=device, ignore_pretraining_limits=False)
        reg = TabPFNRegressor(device=device, ignore_pretraining_limits=False)
        model_factory = cast("Callable[..., TabPFNModelProtocol]", self._get_model_cls(self._model_name))
        return model_factory(tabpfn_clf=clf, tabpfn_reg=reg, **kwargs)

    def fit_model(self, data: pd.DataFrame) -> TabPFNModelProtocol:
        import torch

        if data.shape[0] > 100_000:
            self._log_info("Subsampling data from %i to 100,000 rows for TabPFN 2.5", data.shape[0])
            data = data.sample(n=100_000, replace=False)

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

        model = self.get_model_instance()
        data = data.infer_objects()
        cat_cols = set(identify_categorical(data))
        con_cols = set(identify_continuous(data))
        remain_cols = set(data.columns) - cat_cols - con_cols
        if remain_cols:
            self._log_warning(
                f"Columns are neither categorical nor continuous and will be treated as categorical: {remain_cols}",
            )
            cat_cols.update(remain_cols)

        self._log_info(
            "Feature types: %d categorical, %d continuous, %d other",
            len(cat_cols),
            len(con_cols),
            len(remain_cols),
        )

        if not data.columns.is_unique:
            raise ValueError("TabPFN requires unique column names.")
        model.set_categorical_features(sorted(cast("int", data.columns.get_loc(col)) for col in cat_cols))
        model.fit(torch.tensor(data.to_numpy(), dtype=torch.float32))
        self._columns = data.columns
        return model

    def generate_data(self, model: TabPFNModelProtocol, count: int) -> pd.DataFrame:
        t = self._gen_params.get("t", 1.0)
        n_permutations = self._gen_params.get("n_permutations", 3)

        self._log_info(f"Generating {count} samples with n_permutations={n_permutations} and temperature t={t}")
        synthetic_arr = model.generate_synthetic_data(n_samples=count, t=t, n_permutations=n_permutations).cpu().numpy()

        if np.isnan(synthetic_arr).any() or np.isinf(synthetic_arr).any():
            _count_nan = np.isnan(synthetic_arr).sum()
            _count_inf = np.isinf(synthetic_arr).sum()
            self._log_warning(f"Generated data contained {_count_nan} NaN and {_count_inf} Inf values.")
            synthetic_arr = np.nan_to_num(
                synthetic_arr,
                nan=0.0,
                posinf=float(np.finfo(np.float32).max / 10),
                neginf=float(np.finfo(np.float32).min / 10),
            )

        return pd.DataFrame(synthetic_arr, columns=self._columns)
