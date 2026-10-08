"""Small utility functions and fixtures for the vendor tests."""

import sys

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from privacypark.generators.registry import GeneratorRegistry


N_SAMPLES = 128  # we cannot be below, otherwise synthcity's PrivBayes fails
SEED = 42  # fixed, arbitrary seed


def _continuous_with_mode(rng):
    """Two decimal columns with about a fifth of their rows sitting on the same value, -1."""
    x, y = rng.uniform(0, 1, N_SAMPLES), rng.uniform(0, 1, N_SAMPLES)
    at_mode = rng.random(N_SAMPLES) < 0.2
    x[at_mode], y[at_mode] = -1, -1
    return {"X": x, "Y": y}


DATASETS = {
    "two_continuous": lambda rng: {"X": rng.uniform(0, 1, N_SAMPLES), "Y": rng.uniform(0, 1, N_SAMPLES)},
    "two_categorical": lambda rng: {"A": rng.integers(0, 5, N_SAMPLES), "B": rng.integers(0, 3, N_SAMPLES)},
    "mixed_types": lambda rng: {
        "continuous": rng.uniform(0, 1, N_SAMPLES),
        "categorical": rng.integers(0, 5, N_SAMPLES),
    },
    "many_categories": lambda rng: {"A": rng.integers(0, 20, N_SAMPLES), "B": rng.integers(0, 15, N_SAMPLES)},
    "continuous_with_mode": _continuous_with_mode,
}


def dataset(name):
    return pd.DataFrame(DATASETS[name](np.random.default_rng(42)))


def vendor_environments(provider):
    """Return the pixi environment(s) that correctly run a given provider's models."""
    config = GeneratorRegistry.provider_config(provider)
    owners = {env for env in (config.pixi_env, config.cpu_pixi_env) if env}
    return {env.replace("env-", "env-tests-", 1) for env in owners} or {"env-tests"}


def runs_here(provider):
    """Return whether the active pixi environment runs this provider's models."""
    return Path(sys.prefix).name in vendor_environments(provider)


def skip_unless_active(provider):
    """Skips a provider's tests outside its own environment."""
    return pytest.mark.skipif(
        not runs_here(provider),
        reason=f"{provider} runs in {' or '.join(sorted(vendor_environments(provider)))}; run `pixi run test-vendors`",
    )


def make_actor(provider, model, model_params=None, fit_params=None, gen_params=None, *, seed=SEED, data=None):
    if not runs_here(provider):
        environments = vendor_environments(provider)
        pytest.skip(f"{provider} runs in {' or '.join(sorted(environments))}; run `pixi run test-vendors`")
    config, name = GeneratorRegistry.resolve_provider(f"{provider}:{model}")
    actor = config.actor(
        name,
        model_params=model_params or {},
        fit_params=fit_params or {},
        gen_params=gen_params or {},
        seed=seed,
    )
    if config.needs_bounds and data is not None:
        actor.set_bounds(infer_bounds(data))
    return actor


def infer_bounds(encoded_data):
    """Infer ranges or category lists from encoded test data."""
    return {
        column: {"min": float(values.min()), "max": float(values.max())}
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        else {"categories": sorted(values.unique().tolist())}
        for column, values in encoded_data.items()
    }
