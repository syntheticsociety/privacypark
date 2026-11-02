"""RAP++ should return the same results when calculations are split into smaller batches."""

import numpy as np
import pytest


pytest.importorskip("jax")
pytest.importorskip("rappp", reason="rappp not installed; run the rappp vendor environment")

import jax
import jax.numpy as jnp

from rappp import RAPppModel
from rappp.dataloading.domain import Domain
from rappp.modules.marginal_queries import MarginalStatistics
from rappp.modules.random_features_linear import RandomFeaturesLinearQueryClass


def make_relaxed_dataset(rows):
    domain = Domain(["a", "b", "c", "t", "x", "y"], [2, 3, 4, 2, 1, 1], ["t"])
    rng = np.random.default_rng(42)
    blocks = []
    for size in domain.shape:
        block = rng.uniform(0.1, 0.9, (rows, size))
        blocks.append(block / block.sum(axis=1, keepdims=True) if size > 1 else block)
    return domain, jnp.asarray(np.concatenate(blocks, axis=1), dtype=jnp.float32)


def assert_answers_and_gradients(batched, unbatched, data):
    expected = jax.jit(unbatched)(data)
    np.testing.assert_allclose(jax.jit(batched)(data), expected, rtol=2e-6, atol=1e-7)
    actual_gradient = jax.jit(jax.grad(lambda data: jnp.square(batched(data)).sum()))(data)
    expected_gradient = jax.jit(jax.grad(lambda data: jnp.square(unbatched(data)).sum()))(data)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=3e-6, atol=1e-7)


@pytest.mark.parametrize("rows", [1, 13])
@pytest.mark.parametrize("conditional", [False, True])
def test_marginal_batches(rows, conditional):
    domain, data = make_relaxed_dataset(rows)
    statistics = MarginalStatistics(domain, 2, conditional=conditional, max_number_rows=4)
    query_indices = jnp.array([*reversed(range(statistics.get_num_queries())), 0, -1])
    compute_exact_statistics = statistics.get_exact_statistics_fn(len(query_indices))
    compute_smooth_statistics = statistics.get_differentiable_statistics_fn(len(query_indices))

    def unbatched_statistics(data):
        padded = jnp.pad(data, ((0, 0), (0, 1)))
        return jax.vmap(statistics.compute_stat, in_axes=(None, 0))(padded, query_indices) / rows

    assert_answers_and_gradients(lambda data: compute_exact_statistics(query_indices, data), unbatched_statistics, data)
    np.testing.assert_allclose(
        jax.jit(compute_smooth_statistics)(query_indices, data, 2.0), unbatched_statistics(data), atol=1e-7
    )
    np.testing.assert_array_equal(compute_exact_statistics(query_indices, data)[-1], 0)


@pytest.mark.parametrize("rows", [1, 13])
@pytest.mark.parametrize("query_batch_size", [1, 3, 64])
def test_projection_batches(rows, query_batch_size):
    domain, data = make_relaxed_dataset(rows)
    domain.targets = ["a", "b", "t"]
    statistics = RandomFeaturesLinearQueryClass(
        11, max_number_rows=4, max_number_queries=query_batch_size
    ).get_statistics(domain, seed=42)
    assert statistics.max_number_queries == query_batch_size
    query_indices = jnp.array([9, 2, 2, 0, 7, -1, 4])
    query_keys = statistics.keys[query_indices]

    def unbatched_statistics(data, differentiable=False):
        query_function = (
            (lambda data, key: statistics.compute_diff_stat(data, key, 2.0))
            if differentiable
            else statistics.compute_stat
        )
        values = jax.vmap(query_function, in_axes=(None, 0))(data, query_keys) / rows
        return jnp.where(query_indices[:, None] >= 0, values, 0)

    compute_exact_statistics = statistics.get_exact_statistics_fn(len(query_indices))
    np.testing.assert_allclose(
        jax.jit(compute_exact_statistics)(query_indices, data), unbatched_statistics(data), rtol=2e-6, atol=1e-7
    )
    compute_smooth_statistics = statistics.get_differentiable_statistics_fn(len(query_indices))
    assert_answers_and_gradients(
        lambda data: compute_smooth_statistics(query_indices, data, 2.0),
        lambda data: unbatched_statistics(data, differentiable=True),
        data,
    )
    np.testing.assert_array_equal(compute_exact_statistics(query_indices, data)[5], 0)


@pytest.mark.parametrize("query_type", ["marginal", "projection", "differentiable_projection"])
def test_valid_limit(query_type, mocker):
    domain, data = make_relaxed_dataset(13)  # rounding 13 / 4 would incorrectly produce a five-row block
    if query_type == "marginal":
        statistics = MarginalStatistics(domain, 2, max_number_rows=4)
    else:
        statistics = RandomFeaturesLinearQueryClass(11, max_number_rows=4, max_number_queries=3).get_statistics(domain)
    differentiable = query_type == "differentiable_projection"
    query_spy = mocker.spy(statistics, "compute_diff_stat" if differentiable else "compute_stat")
    query_indices = jnp.arange(statistics.get_num_queries())
    get_statistics_function = (
        statistics.get_differentiable_statistics_fn if differentiable else statistics.get_exact_statistics_fn
    )
    jax.jit(get_statistics_function(len(query_indices)))(
        query_indices, data, *([2.0] if differentiable else [])
    ).block_until_ready()
    assert query_spy.call_count > 0
    assert all(call.args[0].shape[0] <= 4 for call in query_spy.call_args_list)


@pytest.mark.parametrize("parameter", ["max_number_rows", "max_number_queries"])
@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_batch_limits_positive_integers(parameter, batch_size):
    with pytest.raises(ValueError, match=parameter):
        RAPppModel(**{parameter: batch_size})
