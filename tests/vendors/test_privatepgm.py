import pytest


pytest.importorskip("mbi", reason="private-pgm (mbi) not installed; run `pixi run -e env-tests-privatepgm-cpu pytest`")

import itertools

import numpy as np
import pandas as pd

from mbi import Dataset, Domain, LinearMeasurement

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


def test_compressed_rare_categories_keep_their_mass() -> None:
    counts = [100, 100, 100, 1, 1, 1]
    df = pd.DataFrame({"a": [i for i, c in enumerate(counts) for _ in range(c)]})
    data = Dataset(df, Domain.fromdict({"a": len(counts)}))

    exact = np.asarray(data.project(("a",)).datavector(), dtype=float)
    _, compressed, _ = compress_domain(data, [LinearMeasurement(exact, ("a",), 1.0)])

    merged = np.asarray(compressed[0].noisy_measurement)
    assert merged.tolist() == [100.0, 100.0, 100.0, 3.0]


def test_workload_emptied_by_max_cells_is_reported() -> None:
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"a": rng.integers(0, 40, 100), "b": rng.integers(0, 40, 100)})

    with pytest.raises(ValueError, match="max_cells=100"):
        AIMModel(epsilon=1.0).fit(data, max_cells=100)


@pytest.mark.parametrize("model_name", ["mst", "aim"])
def test_float_coded_bins_are_accepted(model_name: str) -> None:
    """The kbin encoder returns values in a float64 column, but mbi needs integers."""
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
