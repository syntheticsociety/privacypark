import pytest

from .abstract import AbstractActorTest


pytest.importorskip(
    "mbi", reason="private-pgm (mbi) not installed; run via `pixi run test-vendors` (env-tests-privatepgm)"
)

import itertools

import numpy as np
import pandas as pd

from mbi import Dataset, Domain, LinearMeasurement

from privacypark.vendors.privatepgm import AIMModel, MSTModel
from privacypark.vendors.privatepgm import mst as mst_module
from privacypark.vendors.privatepgm.aim import AIM
from privacypark.vendors.privatepgm.cdp2adp import cdp_rho
from privacypark.vendors.privatepgm.mst import compress_domain


# PrivatePGM only works with discrete/categorical data - continuous data creates
# domains that are too large (each unique value becomes a category)
PRIVATEPGM_DATASETS = [
    "data_two_categorical",
    "data_many_categories",
]


class TestPrivatePGMActor(AbstractActorTest):
    """Test suite for PrivatePGMActor.

    Note: PrivatePGM algorithms (AIM, MST) are designed for discrete/categorical data.
    Continuous data must be discretized first, as each unique value creates a category
    in the domain, leading to extremely large marginal tables that exceed memory limits.
    """

    provider = "privatepgm"
    required_model_params = {"epsilon": 1.0}  # noqa: RUF012

    @pytest.fixture(
        params=[
            # AIM with reasonable privacy budgets (epsilon >= 1.0 works better for small datasets)
            ("aim", {"epsilon": 1.0}),
            ("aim", {"epsilon": 10.0}),
            # MST models
            ("mst", {"epsilon": 1.0, "delta": 1e-9}),
            ("mst", {"epsilon": 10.0}),
        ]
    )
    def actor(self, request):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params)

    @pytest.mark.parametrize("dataset_name", PRIVATEPGM_DATASETS)
    def test_edge_case_datasets(self, actor, dataset_name: str, request: pytest.FixtureRequest) -> None:
        """Test generation on discrete/categorical datasets only.

        Overrides the parent class test to use only categorical datasets,
        since PrivatePGM requires discrete data.
        """
        data = request.getfixturevalue(dataset_name)
        generated_data = self._get_generated_data(actor, data)
        self.assert_structure_preserved(data, generated_data)

    @pytest.mark.parametrize("count", [10, 100, 500])
    def test_custom_count_generation(self, actor, data_two_categorical, count: int) -> None:  # pyrefly: ignore[bad-override-param-name]
        """Test generation with custom row counts using categorical data."""
        generated_data = self._get_generated_data(actor, data_two_categorical, count=count)
        self.assert_valid_generation(generated_data, count, data_two_categorical.columns.tolist())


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
    """The kbin encoder outputs float64, but mbi needs integer data. Test that PrivatePGMActor can handle float64 columns.
    """
    import numpy as np
    import pandas as pd

    from privacypark.generators.registry import GeneratorRegistry

    rng = np.random.default_rng(0)
    # Exactly what "kbin" hands over: integral values carried in a float64 column.
    data = pd.DataFrame(
        {"a": rng.integers(0, 8, 200).astype(np.float64), "b": rng.integers(0, 5, 200).astype(np.float64)}
    )
    assert set(data.dtypes.astype(str)) == {"float64"}

    config, model = GeneratorRegistry.resolve_provider(f"privatepgm:{model_name}")
    actor = config.actor(model, model_params={"epsilon": 10.0, "delta": 1e-9})

    generated = actor.fit_and_generate(data, count=30)

    assert len(generated) == 30
    assert generated.columns.tolist() == ["a", "b"]
