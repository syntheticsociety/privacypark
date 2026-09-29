import numpy as np
import pandas as pd
import pytest


pytest.importorskip("torch", reason="RAP needs pytorch; run `pixi run -e env-tests pytest`")

import torch

from privacypark.vendors.rap import RAPModel, domain_from_df
from privacypark.vendors.rap.algo.nondp.gen_nondp import IterativeAlgoNonDP


sample_indices = IterativeAlgoNonDP._sample_indices


def test_fitting_a_constant_column_converges_instead_of_crashing() -> None:
    model = RAPModel()

    model.fit(pd.DataFrame({"a": [0] * 16, "b": [0] * 16}), T=2, device="cpu")

    generated = model.generate(16)
    assert len(generated) == 16
    assert generated.columns.tolist() == ["a", "b"]


def test_a_derived_domain_covers_codes_that_skip_values() -> None:
    df = pd.DataFrame({"a": [0, 5, 31], "b": [0, 1, 1]})

    domain = domain_from_df(df, warn=False)

    assert domain == {"a": 32, "b": 2}


def test_fitting_codes_that_skip_values_does_not_overflow_the_one_hot_matrix() -> None:
    rng = np.random.default_rng(0)
    model = RAPModel()
    # 8 distinct codes spread over the range 0..31, as uniform binning of a skewed column gives
    df = pd.DataFrame({"a": rng.choice([0, 3, 7, 11, 15, 19, 25, 31], 32), "b": rng.integers(0, 2, 32)})

    model.fit(df, T=2, device="cpu")

    assert len(model.generate(10)) == 10


def test_query_sampling_accepts_more_than_2_to_the_24_weights() -> None:
    p = torch.zeros(2**24 + 10)
    p[-3:] = torch.tensor([0.2, 0.3, 0.5])

    idxs = sample_indices(p, 1024)

    assert set(idxs.tolist()) <= {2**24 + 7, 2**24 + 8, 2**24 + 9}


def test_query_sampling_follows_the_weights() -> None:
    torch.manual_seed(0)
    p = torch.tensor([0.0, 0.1, 0.0, 0.3, 0.6])

    counts = torch.bincount(sample_indices(p, 100_000), minlength=len(p))

    assert counts[0] == counts[2] == 0
    torch.testing.assert_close(counts / counts.sum(), p, atol=0.01, rtol=0)


def test_query_sampling_is_reproducible_and_leaves_the_weights_unchanged() -> None:
    p = torch.tensor([0.0, 0.1, 0.0, 0.3, 0.6])
    original = p.clone()

    torch.manual_seed(0)
    first = sample_indices(p, 1_000)
    torch.manual_seed(0)
    second = sample_indices(p, 1_000)

    assert torch.equal(first, second)
    assert torch.equal(p, original)


def test_fitting_twice_with_the_same_seed_gives_the_same_data() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.integers(0, 8, 64), "b": rng.integers(0, 2, 64), "c": rng.integers(0, 4, 64)})

    generated = []
    for _ in range(2):
        model = RAPModel()  # the seed defaults to 0
        model.fit(df, T=5, device="cpu")
        generated.append(model.generate(100))

    pd.testing.assert_frame_equal(generated[0], generated[1])


def test_fitting_records_the_error_halfway_and_at_the_end() -> None:
    model = RAPModel()

    model.fit(pd.DataFrame({"a": [0, 1, 1, 0] * 4, "b": [0, 0, 1, 1] * 4, "c": [1, 0] * 8}), T=10, device="cpu")

    info = model.run_info
    assert (info["rounds"], info["steps"], info["queries_per_step"]) == (1, 10, 1024)
    assert 0 <= info["max_error_halfway"] <= 1
    assert 0 <= info["max_error_final"] <= 1
