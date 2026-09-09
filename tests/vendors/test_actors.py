"""Fit and generate synthetic data for every provider.

Because each combination of provider and model skips outside their environment, running `pixi run test-vendors`
will run this file once per environment and report only the failures for that environment.
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from privacypark.core.exceptions import ModelNotFoundError, UnknownParameterError
from privacypark.generators.registry import GeneratorRegistry

from .helpers import DATASETS, SEED, dataset, make_actor, runs_here
from tests.generators.actor.helpers import model_instance


# Small config to keep test suite fast
RAPPP_FAST = {"num_random_projections": 200, "projection_epochs": 2, "marginal_epochs": 2, "target": "categorical"}

# provider, model, model_params, fit_params
ALL_CASES = [
    ("ctabgan", "ctabganplus", {"epochs": 5, "batch_size": 50}, {}),
    ("dpart", "privbayes", {"epsilon": 0.1}, {}),
    ("dpart", "privbayes", {"epsilon": 1000.0}, {}),
    ("dpart", "dpsynthpop", {"epsilon": 0.1}, {}),
    ("dpart", "dpsynthpop", {"epsilon": 1000.0}, {}),
    ("dpart", "independent", {}, {}),
    ("privatepgm", "aim", {"epsilon": 1.0}, {}),
    ("privatepgm", "aim", {"epsilon": 10.0}, {}),
    ("privatepgm", "mst", {"epsilon": 1.0, "delta": 1e-9}, {}),
    ("privatepgm", "mst", {"epsilon": 10.0}, {}),
    ("rap", "rap", {}, {"T": 2}),
    ("rap", "rapsoftmax", {}, {"epsilon": 0.1, "T": 2}),
    ("rap", "rapsoftmax", {}, {"epsilon": 1000.0, "T": 2}),
    ("sdv", "GaussianCopulaSynthesizer", {}, {}),
    ("sdv", "CTGANSynthesizer", {"epochs": 1}, {}),
    ("sdv", "TVAESynthesizer", {"epochs": 1}, {}),
    ("synthcity", "marginal_distributions", {}, {}),
    ("tablediffusion", "tablediffusion", {"epoch_target": 2, "epsilon_target": 1.0}, {}),
    ("tablediffusion", "tablediffusion", {"epoch_target": 2, "epsilon_target": 1000.0}, {}),
    ("tabpfn", "tabpfn_unsupervised", {}, {}),
    ("dpmm", "aim", {"epsilon": 1.0}, {}),
    ("dpmm", "mst", {"epsilon": 1.0}, {}),
    ("dpmm", "privbayes", {"epsilon": 10.0}, {}),
    ("mostlyai", "argn", {"max_training_time": 0.2}, {}),
    ("begreat", "great", {"epochs": 3}, {}),
    ("realtabformer", "tabular", {"epochs": 3}, {}),
    ("ttvae", "ttvae", {"epochs": 3, "batch_size": 64}, {}),
    ("synthyverse", "univariate", {}, {}),
    ("synthyverse", "arf", {}, {}),
    ("synthyverse", "synthpop", {}, {}),
    ("synthyverse", "ctgan", {"epochs": 1, "batch_size": 50}, {}),
    ("synthyverse", "tvae", {"epochs": 1, "batch_size": 50}, {}),
    ("rappp", "rappp", RAPPP_FAST, {"epsilon": 1.0}),
]

PROVIDERS = {
    "privatepgm": {"datasets": ["two_categorical", "many_categories"], "params": {"epsilon": 1.0}},
    "rap": {
        "datasets": ["two_continuous", "two_categorical", "mixed_types", "many_categories"],
        "fits": "two_categorical",
    },
    "rappp": {
        "datasets": ["mixed_types"],
        "fits": "mixed_types",
        "params": RAPPP_FAST,
    },
    "synthyverse": {"datasets": ["mixed_types", "two_continuous"], "fits": "mixed_types"},
    "dpmm": {"params": {"epsilon": 1.0}},
    "mostlyai": {"params": {"max_training_time": 0.2}},
    "begreat": {"datasets": ["mixed_types"], "fits": "mixed_types", "params": {"epochs": 3}},
    "realtabformer": {"datasets": ["mixed_types"], "fits": "mixed_types", "params": {"epochs": 3}},
    "ttvae": {"params": {"epochs": 3, "batch_size": 64}},
}


def quirks(provider, key, default):
    return PROVIDERS.get(provider, {}).get(key, default)


def datasets_for(provider):
    return quirks(provider, "datasets", list(DATASETS))


def fit_dataset(provider):
    return quirks(provider, "fits", datasets_for(provider)[0])


def case_id(case):
    provider, model, model_params, fit_params = case
    detail = ",".join(f"{key}={value}" for key, value in {**model_params, **fit_params}.items())
    return f"{provider}:{model}[{detail}]" if detail else f"{provider}:{model}"


def first_per_provider(cases):
    chosen = {}
    for case in cases:
        chosen.setdefault(case[0], case)
    return list(chosen.values())


def only(cases):
    """Run a test on these cases instead of all of them."""
    return pytest.mark.parametrize("case", cases, ids=case_id, indirect=True)


UNSEEDABLE_PROVIDERS = {
    # dpmm draws every DP noise sample through opendp, which reads the OS entropy source and
    # has no configurable seed. It cannot be made reproducible.
    "dpmm",
}

PROVIDER_NAMES = sorted({provider for provider, *_ in ALL_CASES})

# Collect only the cases this environment can actually run
CASES = [case for case in ALL_CASES if runs_here(case[0])]
ACTIVE_PROVIDERS = sorted({provider for provider, *_ in CASES})
MAIN_CASES = first_per_provider(CASES)  # One case per provider, for fast tests
_WAS_UNSEEDED = {("dpart", "dpsynthpop"), ("synthcity", "marginal_distributions")}
SEEDED_CASES = first_per_provider(CASES) + [c for c in CASES if c[:2] in _WAS_UNSEEDED]


@pytest.fixture(params=CASES, ids=case_id)
def case(request):
    return request.param


@pytest.fixture(scope="session")
def _fitted():
    return {}


@pytest.fixture
def fitted(case, _fitted):
    """Fixture with an actor, a model already fitted, and the dataset it was fitted on."""
    key = case_id(case)
    if key not in _fitted:
        data = dataset(fit_dataset(case[0]))
        actor = make_actor(*case, data=data)
        _fitted[key] = (actor, actor.fit_model(data), data)
    return _fitted[key]


@only(MAIN_CASES)
@pytest.mark.parametrize("name", list(DATASETS))
def test_synthetic_data_keeps_the_shape_and_range_of_its_training_data(case, name):
    if name not in datasets_for(case[0]):
        pytest.skip(f"{case[0]} cannot model {name}")
    data = dataset(name)
    actor = make_actor(*case, data=data)

    generated = actor.fit_and_generate(data, _random_seed=SEED)

    assert generated.shape == data.shape
    assert generated.columns.tolist() == data.columns.tolist()
    assert not generated.isna().to_numpy().any(), "generated data contains missing values"
    # Whole-number columns are category codes, and only the codes we put in can be read back.
    # Decimal columns are left alone: a private model may well overshoot their range.
    for column in data.columns:
        if pd.api.types.is_integer_dtype(data[column]):
            low, high = data[column].min(), data[column].max()
            assert generated[column].between(low, high).all(), f"{column!r} left its training range"


@pytest.mark.parametrize("count", [1, 10, 100, 500])
def test_generated_data_has_the_requested_rows_and_the_training_columns(fitted, count):
    actor, model, data = fitted

    generated = actor.generate_data(model, count)

    assert len(generated) == count
    assert generated.columns.tolist() == data.columns.tolist()


@only(SEEDED_CASES)
@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_training_data_can_be_read_from_a_file(case, suffix, tmp_path):
    data = dataset(fit_dataset(case[0]))
    actor = make_actor(*case, data=data)
    path = tmp_path / f"training{suffix}"
    (data.to_parquet if suffix == ".parquet" else data.to_csv)(path, index=False)

    generated = actor.fit_and_generate(path, count=10, _random_seed=SEED)

    assert len(generated) == 10
    assert generated.columns.tolist() == data.columns.tolist()


@only([case for case in SEEDED_CASES if case[0] not in UNSEEDABLE_PROVIDERS])
def test_the_same_seed_generates_the_same_data(case):
    data = dataset(fit_dataset(case[0]))
    actor = make_actor(*case, data=data)

    first = actor.fit_and_generate(data, count=20, _random_seed=SEED)
    second = actor.fit_and_generate(data, count=20, _random_seed=SEED)

    assert first.equals(second)


@only([case for case in SEEDED_CASES if case[0] not in UNSEEDABLE_PROVIDERS])
def test_a_different_seed_generates_different_data(case):
    data = dataset(fit_dataset(case[0]))
    provider, model, model_params, fit_params = case

    def generate(seed):
        actor = make_actor(provider, model, model_params, fit_params, seed=seed, data=data)
        return actor.fit_and_generate(data, count=20, _random_seed=seed)

    if generate(SEED).equals(generate(SEED + 1)):
        pytest.fail(f"{case_id(case)} produced identical data for two different seeds")


@only(MAIN_CASES)
def test_unknown_gen_params_are_rejected(case):
    provider, model, *_ = case
    generate = GeneratorRegistry.provider_config(provider).actor.generate
    if any(p.kind is p.VAR_KEYWORD for p in inspect.signature(generate).parameters.values()):
        pytest.skip(f"{provider} passes any gen_params straight to its library")

    with pytest.raises(UnknownParameterError):
        make_actor(provider, model, quirks(provider, "params", {}), gen_params={"not_a_real_param": 1})


@pytest.mark.parametrize("provider", ACTIVE_PROVIDERS)
def test_an_unknown_model_name_is_rejected(provider):
    actor = make_actor(provider, "nonexistent_model", quirks(provider, "params", {}))

    with pytest.raises(ModelNotFoundError):
        model_instance(actor)


def test_every_provider_has_cases():
    """Ensure that all providers in the registry are tested.

    Adding new providers to the registry but not testing them here will cause this test to fail.
    """
    assert set(PROVIDER_NAMES) == set(GeneratorRegistry.provider_names()) - {"builtin"}


class TestMissingValuesCorrectlyRefused:
    @staticmethod
    def _frame() -> pd.DataFrame:
        return pd.DataFrame({"minmax__age": [0.1, np.nan, 0.3], "ordinal_auto__sex": [0.0, 1.0, 0.0]})

    def test_ctabgan_names_the_column_with_the_gap(self) -> None:
        from privacypark.generators.actors.ctabgan import CTABGANActor

        actor = CTABGANActor("ctabganplus")

        with pytest.raises(ValueError, match=r"CTAB-GAN\+ cannot fit data with missing values.*minmax__age"):
            actor.prepare_data(self._frame())

    def test_tablediffusion_names_the_column_with_the_gap(self) -> None:
        from privacypark.generators.actors.tablediffusion import TableDiffusionActor

        actor = TableDiffusionActor("tablediffusion")

        with pytest.raises(ValueError, match=r"TableDiffusion cannot fit data with missing values.*minmax__age"):
            actor.prepare_data(self._frame())

    def test_a_frame_without_gaps_is_accepted(self) -> None:
        from privacypark.generators.actors.ctabgan import CTABGANActor

        frame = self._frame().fillna(0.2)

        assert CTABGANActor("ctabganplus").prepare_data(frame).shape == frame.shape
