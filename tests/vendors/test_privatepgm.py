import pytest


pytest.importorskip("mbi", reason="private-pgm (mbi) not installed; run `pixi run -e env-tests-privatepgm-cpu pytest`")

import itertools

import numpy as np
import pandas as pd

from mbi import CliqueVector, Dataset, Domain, Factor, LinearMeasurement, estimation, marginal_loss

from privacypark.vendors.privatepgm import AIMModel, MSTModel
from privacypark.vendors.privatepgm import mst as mst_module
from privacypark.vendors.privatepgm.aim import AIM
from privacypark.vendors.privatepgm.cdp2adp import cdp_rho
from privacypark.vendors.privatepgm.mst import compress_domain

from .helpers import make_actor


class _AccountedAIM(AIM):
    """AIM that adds up the zCDP its noisy steps really spend."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spent = 0.0

    def gaussian_noise(self, sigma, size):
        self.spent += 0.5 / sigma**2
        return super().gaussian_noise(sigma, size)

    def exponential_mechanism(self, qualities, epsilon, sensitivity=1.0, base_measure=None):
        self.spent += epsilon**2 / 8
        return super().exponential_mechanism(qualities, epsilon, sensitivity, base_measure)


def test_aim_never_spends_more_than_the_rho_it_converted() -> None:
    rng = np.random.default_rng(0)
    sizes = {"a": 4, "b": 3, "c": 2}
    data = Dataset(pd.DataFrame({col: rng.integers(0, n, 200) for col, n in sizes.items()}), Domain.fromdict(sizes))
    workload = [(clique, 1.0) for clique in itertools.combinations(data.domain, 2)]
    aim = _AccountedAIM(1.0, 1e-9, rounds=6, max_model_size=1.0, max_iters=50)

    aim.run(data, workload)

    assert aim.rho == cdp_rho(1.0, 1e-9)
    assert 0 < aim.spent <= aim.rho * (1 + 1e-12)  # the last round takes the remainder, down to rounding


def test_mst_spends_its_rho_in_three_equal_thirds(mocker) -> None:
    spent = []
    measure, select = mst_module.measure, mst_module.select

    def spy_measure(data, cliques, sigma, weights=None):
        spent.append(0.5 / sigma**2)  # the weights are unit-norm, so this is the whole round
        return measure(data, cliques, sigma, weights)

    def spy_select(data, rho, measurement_log, cliques=()):
        spent.append(rho)
        return select(data, rho, measurement_log, list(cliques))

    mocker.patch.object(mst_module, "measure", spy_measure)
    mocker.patch.object(mst_module, "select", spy_select)
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"a": rng.integers(0, 4, 200), "b": rng.integers(0, 3, 200)})

    MSTModel(epsilon=1.0, delta=1e-9).fit(data)

    rho = cdp_rho(1.0, 1e-9)
    assert spent == pytest.approx([rho / 3] * 3)
    assert sum(spent) == pytest.approx(rho)


def test_compressed_buckets_scale_measurements_and_queries() -> None:
    counts = {"a": [10, 10, 10, 1, 1, 1], "b": [10, 10, 11, 1, 1], "c": [16, 17]}
    data = Dataset(
        pd.DataFrame({col: np.repeat(np.arange(len(sizes)), sizes) for col, sizes in counts.items()}),
        Domain.fromdict({col: len(sizes) for col, sizes in counts.items()}),
    )
    measurements = [LinearMeasurement(np.array(values, dtype=float), (col,), 2.0) for col, values in counts.items()]

    compressed_data, compressed, _ = compress_domain(data, measurements)

    assert np.asarray(compressed[0].noisy_measurement) == pytest.approx([10, 10, 10, 3 / np.sqrt(3)])
    assert np.asarray(compressed[1].noisy_measurement) == pytest.approx([10, 10, 11, 2 / np.sqrt(2)])
    for measurement in compressed:
        marginal = compressed_data.project(measurement.clique)
        factor = Factor(marginal.domain, marginal.datavector())
        assert np.asarray(measurement.query(factor)) == pytest.approx(np.asarray(measurement.noisy_measurement))
        assert measurement.stddev == 2.0
    assert compressed[2] is measurements[2]


def test_uncompress_restores_large_codes_from_uint8_samples() -> None:
    domain = Domain.fromdict({"a": 300})
    data = Dataset({"a": [257, 299, 256, 298]}, domain)
    noisy = np.zeros(300)
    noisy[[257, 299]] = 10
    compressed, _, undo = compress_domain(data, [LinearMeasurement(noisy, ("a",), 1.0)])
    sample = Dataset({"a": compressed.to_dict()["a"].astype(np.uint8)}, compressed.domain)

    restored = undo(sample)

    assert restored.domain == domain
    np.testing.assert_array_equal(restored.to_dict()["a"][:2], [257, 299])
    assert set(restored.to_dict()["a"][2:]) <= set(range(300)) - {257, 299}


def test_noisy_bucket_fits_near_true_count() -> None:
    counts = np.array([1000] * 3 + [1] * 400)
    data = Dataset(pd.DataFrame({"a": np.repeat(np.arange(counts.size), counts)}), Domain.fromdict({"a": counts.size}))
    sigma = 20.0
    noisy = counts + np.random.default_rng(7).normal(0, sigma, counts.size)
    compressed_data, measurements, _ = compress_domain(data, [LinearMeasurement(noisy, ("a",), sigma)])

    estimate = estimation.MirrorDescent().estimate(
        compressed_data.domain, measurements, known_total=counts.sum(), iters=1000
    )

    # The noisy sum is negative; the fitted count should still be near 400.
    assert noisy[3:].sum() < 0
    assert compressed_data.domain.size() == 4
    assert float(estimate.project(("a",)).datavector()[-1]) == pytest.approx(400, abs=30)


def test_workload_emptied_by_max_cells_is_reported() -> None:
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"a": rng.integers(0, 40, 100), "b": rng.integers(0, 40, 100)})

    with pytest.raises(ValueError, match="max_cells=100"):
        AIMModel(epsilon=1.0).fit(data, max_cells=100)


@pytest.mark.parametrize("model_name", ["mst", "aim"])
def test_float_coded_bins_are_accepted(model_name: str) -> None:
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {"a": rng.integers(0, 8, 200).astype(np.float64), "b": rng.integers(0, 5, 200).astype(np.float64)}
    )
    assert set(data.dtypes.astype(str)) == {"float64"}

    generated = make_actor("privatepgm", model_name, {"epsilon": 10.0, "delta": 1e-9}).fit_and_generate(data, count=30)

    assert len(generated) == 30
    assert generated.columns.tolist() == ["a", "b"]


@pytest.mark.parametrize("model_class", [MSTModel, AIMModel])
def test_fit_rejects_codes_outside_the_provided_domain(model_class) -> None:
    data = pd.DataFrame({"a": [0, 1, 2], "b": [0, 1, 0]})

    with pytest.raises(ValueError, match="does not match the encoded data"):
        model_class(epsilon=1.0).fit(data, domain={"a": 2, "b": 2})


def test_loss_weighs_each_measurement_by_its_inverse_variance() -> None:
    domain = Domain.fromdict({"a": 2})

    def loss(first_residual: float, second_residual: float) -> float:
        measurements = [
            LinearMeasurement(np.array([first_residual, 0.0]), ("a",), stddev=1.0),
            LinearMeasurement(np.array([second_residual, 0.0]), ("a",), stddev=2.0),
        ]
        loss_fn = marginal_loss.from_linear_measurements(measurements, domain=domain)
        return float(loss_fn(CliqueVector.zeros(domain, [("a",)])))

    assert loss(1.0, 0.0) / loss(0.0, 1.0) == pytest.approx(4.0)


@pytest.mark.parametrize("model_class", [MSTModel, AIMModel])
def test_sample_preserves_column_order(mocker, model_class) -> None:
    sample = Dataset({"b": [1, 0], "a": [0, 1]}, Domain.fromdict({"a": 2, "b": 2}))
    model = model_class(epsilon=1.0)
    model.model = mocker.Mock()
    model.model.synthetic_data.return_value = sample
    if isinstance(model, MSTModel):
        model.undo_compress_fn = lambda data: data

    pd.testing.assert_frame_equal(model.sample(2), pd.DataFrame({"a": [0, 1], "b": [1, 0]}))
