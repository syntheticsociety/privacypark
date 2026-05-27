"""CTAB-GAN helper logic extracted from the actor implementation."""

import logging

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def compute_sigma(
    model,
    data: pd.DataFrame,
    target_eps: float,
    target_delta: float,
    tol: float = 1e-6,
) -> float:
    """Infer the noise scale that best matches the requested privacy budget."""
    from scipy.optimize import minimize

    from privacypark.vendors.ctab_gan_plus_dp.rdp_accountant import compute_rdp, get_privacy_spent

    lmbds = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    q = model.micro_batch_size / data.shape[0]
    if q <= 0 or q >= 1:
        model.micro_batch_size = max(1, int(0.1 * data.shape[0]))
        log.warning(
            "Sampling rate q must be between 0 and 1, got %f. Using q=0.1 with micro_batch_size=%d instead.",
            q,
            model.micro_batch_size,
        )
        q = model.micro_batch_size / data.shape[0]

    steps_per_epoch = max(1, data.shape[0] // model.batch_size)
    steps = model.epochs * steps_per_epoch

    def calculate_eps(sigma: float) -> float:
        rdp = compute_rdp(q, sigma, steps, lmbds)
        eps, _, _ = get_privacy_spent(lmbds, rdp, target_delta=target_delta)
        return eps

    def objective_nm(sigma_log: np.ndarray) -> float:
        eps = calculate_eps(10 ** sigma_log[0])
        return (eps - target_eps) ** 2

    result = minimize(objective_nm, [1.0], method="Nelder-Mead", tol=tol)
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    sigma = 10 ** float(result.x[0])
    obtained_eps = calculate_eps(sigma)
    log.info(
        "DP Sigma optimization terminated with sigma=%f for eps=%f (target_eps=%f, delta=%f)",
        sigma,
        obtained_eps,
        target_eps,
        target_delta,
    )
    if abs(obtained_eps - target_eps) > tol:
        log.warning("Optimization may not have converged: eps=%s, target_eps=%s.", obtained_eps, target_eps)
    return sigma


def infer_column_types(
    df: pd.DataFrame,
    mixed_high_frequency_threshold: float = 0.05,
    mixed_mode_max_ratio: float = 0.5,
    cat_min_unique_threshold: int = 50,
    continuous_as_general: bool = False,
) -> dict[str, list[int] | dict[int, list[float]]]:
    """Infer CTAB-GAN column groups from an encoded dataframe."""
    categorical: list[int] = []
    mixed: dict[int, list[float]] = {}
    general: list[int] = []
    non_categorical: list[int] = []

    log.debug("Column dtypes before CTAB-GAN inference:\n%s", df.dtypes)

    for index, column_name in enumerate(df.columns):
        column = df[column_name]
        unique_count = column.nunique()
        is_numeric = pd.api.types.is_numeric_dtype(column)
        is_integer = pd.api.types.is_integer_dtype(column) or (
            is_numeric and np.all(column.dropna() == column.dropna().astype(int))
        )

        if not is_numeric or (is_integer and unique_count <= cat_min_unique_threshold):
            categorical.append(index)
            continue

        value_counts = column.value_counts(normalize=True)
        modes = value_counts[value_counts > mixed_high_frequency_threshold].index.tolist()
        if modes and len(modes) < unique_count * mixed_mode_max_ratio:
            mixed[index] = modes
            continue

        if is_integer and unique_count > cat_min_unique_threshold:
            categorical.append(index)
            non_categorical.append(index)
            continue

        if continuous_as_general:
            general.append(index)

    log.info(
        "CTAB-GAN inference complete: %d categorical, %d mixed, %d general, %d non-categorical",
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
