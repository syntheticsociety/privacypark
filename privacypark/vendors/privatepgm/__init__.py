import itertools

import numpy as np
import pandas as pd

def reset_jax_to_cpu():
    import os
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PLATFORM_NAME"] = "cpu"
    os.environ["JAX_PLATFORMS"] = "cpu"

    import jax
    jax.config.update("jax_platform_name", "cpu")


class MSTModel:
    def __init__(self, epsilon=1.0, delta=1e-9, force_cpu: bool = False):
        self.epsilon = epsilon
        self.delta = delta
        self.model = None
        self.undo_compress_fn = None

        if force_cpu:
            reset_jax_to_cpu()

    def fit(self, data: pd.DataFrame):
        from mbi import Dataset, Domain, estimation  # noqa: I001
        from privacypark.vendors.privatepgm.cdp2adp import cdp_rho
        from privacypark.vendors.privatepgm.mst import compress_domain, measure, select

        # Convert pandas nullable integers and encode object columns for mbi compatibility
        data = data.copy()
        for col in data.columns:
            if pd.api.types.is_extension_array_dtype(data[col].dtype):
                # Convert pandas nullable integers (Int64Dtype, etc.) to numpy integers
                data[col] = data[col].astype(data[col].dtype.numpy_dtype)
            elif data[col].dtype == object:
                # Encode object (string) columns to integers for mbi
                data[col] = pd.Categorical(data[col]).codes

        # Use max+1 for domain size to handle non-contiguous bin indices from KBinsDiscretizer
        dataset = Dataset(data, Domain.fromdict({col: int(data[col].max()) + 1 for col in data.columns}))

        rho = cdp_rho(self.epsilon, self.delta)
        sigma = np.sqrt(3 / (2 * rho))
        cliques = [(col,) for col in dataset.domain]

        log1 = measure(dataset, cliques, sigma)
        dataset, log1, undo_compress_fn = compress_domain(dataset, log1)
        cliques = select(dataset, rho / 3.0, log1)
        log2 = measure(dataset, cliques, sigma)

        self.model = estimation.mirror_descent(dataset.domain, log1 + log2, iters=10000)
        self.undo_compress_fn = undo_compress_fn

    def sample(self, size: int | None = None):
        synth = self.model.synthetic_data(size)
        return self.undo_compress_fn(synth).df


class AIMModel:
    def __init__(self, epsilon=1.0, delta=1e-9, force_cpu: bool = False):
        self.epsilon = epsilon
        self.delta = delta

        if force_cpu:
            reset_jax_to_cpu()

    def fit(
        self,
        data: pd.DataFrame,
        kways: int = 2,
        max_cells: int = 10_000,
        max_model_size: int = 80,
        max_iters: int = 1_000,
    ):
        from mbi import Dataset, Domain  # noqa: I001
        from privacypark.vendors.privatepgm.aim import AIM

        # Validate input data for NaN/Inf values
        if data.isna().any().any():
            nan_cols = data.columns[data.isna().any()].tolist()
            raise ValueError(
                f"Input data contains NaN values in columns: {nan_cols}. "
                f"Please handle missing values before fitting the model."
            )

        # Check for infinite values in numeric columns
        numeric_cols = data.select_dtypes(include=["number"]).columns
        if len(numeric_cols) > 0:
            inf_mask = data[numeric_cols].apply(lambda x: np.isinf(x).any())
            if inf_mask.any():
                inf_cols = numeric_cols[inf_mask].tolist()
                raise ValueError(
                    f"Input data contains infinite values in columns: {inf_cols}. "
                    f"Please handle infinite values before fitting the model."
                )

        # Convert pandas nullable integers and encode object columns for mbi compatibility
        for col in data.columns:
            if pd.api.types.is_extension_array_dtype(data[col].dtype):
                # Convert pandas nullable integers (Int64Dtype, etc.) to numpy integers
                data[col] = data[col].astype(data[col].dtype.numpy_dtype)
            elif data[col].dtype == object:
                # Encode object (string) columns to integers for mbi
                data[col] = pd.Categorical(data[col]).codes

        # Use max+1 for domain size to handle non-contiguous bin indices from KBinsDiscretizer
        data = Dataset(data, Domain.fromdict({col: int(data[col].max()) + 1 for col in data.columns}))

        workload = list(itertools.combinations(data.domain, kways))
        workload = [cl for cl in workload if data.domain.size(cl) <= max_cells]
        workload = [(cl, 1.0) for cl in workload]

        aim = AIM(self.epsilon, self.delta, max_model_size=max_model_size, max_iters=max_iters)
        self.model = aim.run(data, workload)

    def sample(self, size: int | None = None):
        return self.model.synthetic_data(size).df
