from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from privacypark.core.exceptions import PrivacyParkError
from privacypark.generators.actors.tabpfn import TabPFNActor, _bounded_tabpfn_sampling

from .helpers import skip_unless_active


if TYPE_CHECKING:
    import torch

    from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution


pytestmark = skip_unless_active("tabpfn")


@pytest.fixture
def distribution() -> FullSupportBarDistribution:
    import torch

    from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution

    return FullSupportBarDistribution(torch.arange(5, dtype=torch.float32))


@pytest.fixture
def tail_logits() -> torch.Tensor:
    import torch

    logits = torch.randn(1024, 4, generator=torch.Generator().manual_seed(123))
    logits[:, -1] = -torch.inf
    totals = logits.softmax(-1).cumsum(-1)[:, -1]
    tiny_tail = logits.clone()
    tiny_tail[:, -1] = -30.0
    tiny_totals = tiny_tail.softmax(-1).cumsum(-1)[:, -1]
    candidates = torch.where((totals < 1 - 2**-24) & (tiny_totals < 1 - 2**-24))[0]
    assert len(candidates) > 0
    return logits[candidates[:1]]


@pytest.mark.parametrize("last_logit", [-float("inf"), -30.0])
def test_upper_cdf_rounding_repairs_infinite_and_finite_overflow(
    distribution: FullSupportBarDistribution, tail_logits: torch.Tensor, last_logit: float, mocker: Any
) -> None:
    import torch

    tail_logits[:, -1] = last_logit
    draw = 1 - 2**-24
    assert tail_logits.softmax(-1).cumsum(-1)[0, -1] < draw < 1
    mocker.patch("torch.rand", return_value=torch.tensor([draw]))
    original = distribution.sample(tail_logits)
    assert original[0] > distribution.borders[-1]
    assert bool(torch.isinf(original[0])) == (last_logit == -float("inf"))
    metadata = {}

    with _bounded_tabpfn_sampling(metadata):
        repaired = distribution.sample(tail_logits)

    assert repaired.tolist() == [distribution.borders[-1].item()]
    assert metadata["repaired_samples"] == 1


def test_zero_draw_in_a_zero_mass_first_bucket_is_repaired(
    distribution: FullSupportBarDistribution, mocker: Any
) -> None:
    import torch

    logits = torch.tensor([[-torch.inf, 0.0, 0.0, 0.0]])
    mocker.patch("torch.rand", return_value=torch.zeros(1))
    assert torch.isnan(distribution.sample(logits)).all()
    metadata = {}

    with _bounded_tabpfn_sampling(metadata):
        repaired = distribution.sample(logits)

    assert repaired.tolist() == [distribution.borders[0].item()]
    assert metadata["repaired_samples"] == 1


@pytest.mark.parametrize("temperature", [0.1, 1.0, 2.0])
def test_unaffected_samples_and_rng_state_are_identical(
    distribution: FullSupportBarDistribution, temperature: float
) -> None:
    import torch

    logits = torch.tensor([[0.0, -1.0, 2.0, 0.5]]).repeat(32, 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3658331514)
        expected = distribution.sample(logits, t=temperature)
        expected_state = torch.random.get_rng_state()
        torch.manual_seed(3658331514)
        metadata = {}

        with _bounded_tabpfn_sampling(metadata):
            actual = distribution.sample(logits, t=temperature)

        assert torch.equal(expected, actual)
        assert torch.equal(expected_state, torch.random.get_rng_state())
    assert metadata["repaired_samples"] == 0


@pytest.mark.parametrize("raises", [False, True])
def test_original_sampler_is_restored_on_exit(distribution: FullSupportBarDistribution, raises: bool) -> None:
    original = type(distribution).sample
    expected = pytest.raises(RuntimeError, match="generation failed") if raises else nullcontext()
    with expected, _bounded_tabpfn_sampling({}):
        assert type(distribution).sample is not original
        if raises:
            raise RuntimeError("generation failed")

    assert type(distribution).sample is original


@pytest.mark.parametrize(
    "logits",
    [[float("nan"), 0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0, 0.0], [-float("inf")] * 4],
)
def test_invalid_distributions_raise_instead_of_being_repaired(
    distribution: FullSupportBarDistribution, logits: list[float]
) -> None:
    import torch

    metadata = {}
    with _bounded_tabpfn_sampling(metadata), pytest.raises(PrivacyParkError, match="invalid prediction scores"):
        distribution.sample(torch.tensor([logits]))

    assert metadata["repaired_samples"] == 0


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_temperature_raises(distribution: FullSupportBarDistribution, temperature: float) -> None:
    import torch

    with _bounded_tabpfn_sampling({}), pytest.raises(PrivacyParkError, match="finite number greater than zero"):
        distribution.sample(torch.zeros(1, 4), t=temperature)


def test_invalid_borders_raise(distribution: FullSupportBarDistribution) -> None:
    import torch

    distribution.borders[-1] = torch.inf
    with _bounded_tabpfn_sampling({}), pytest.raises(PrivacyParkError, match="invalid sampling ranges"):
        distribution.sample(torch.zeros(1, 4))


def test_unexplained_nan_raises(distribution: FullSupportBarDistribution, mocker: Any) -> None:
    import torch

    mocker.patch.object(type(distribution), "sample", return_value=torch.tensor([torch.nan]))
    with _bounded_tabpfn_sampling({}), pytest.raises(PrivacyParkError, match="first range has a positive probability"):
        distribution.sample(torch.zeros(1, 4))


def test_repairs_accumulate_across_sampler_calls(distribution: FullSupportBarDistribution, mocker: Any) -> None:
    import torch

    original = mocker.patch.object(
        type(distribution), "sample", return_value=torch.tensor([torch.inf, -torch.inf, torch.nan, -1.0, 5.0, 0.5])
    )
    logits = torch.zeros(6, 4)
    logits[2, 0] = -torch.inf
    metadata = {}
    with _bounded_tabpfn_sampling(metadata):
        for _ in range(2):
            sampled = distribution.sample(logits, t=0.5)
            assert sampled.tolist() == [4.0, 0.0, 0.0, 0.0, 4.0, 0.5]

    assert metadata["repaired_samples"] == 10
    assert original.call_count == 2
    original.assert_called_with(distribution, logits, t=0.5)


def test_sequential_imputation_repairs_the_merged_sample_before_predicting_the_next_column(
    distribution: FullSupportBarDistribution, tail_logits: torch.Tensor, mocker: Any
) -> None:
    import torch

    from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

    model = TabPFNUnsupervisedModel(tabpfn_clf=Mock(), tabpfn_reg=Mock())
    model.X_ = torch.zeros(2, 2)
    mocker.patch.object(model, "use_classifier_", return_value=False)
    mocker.patch.object(distribution, "average_bar_distributions_into_this", return_value=tail_logits)
    mocker.patch("torch.rand", return_value=torch.tensor([1 - 2**-24]))
    predicted_columns = []

    def predict_column(
        X: torch.Tensor, feature_permutation: tuple[int, ...], *args: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        column = feature_permutation[-1]
        if not torch.isfinite(X[:, :column]).all():
            raise ValueError("Input X contains infinity")
        predicted_columns.append(column)
        return X.clone(), {"criterion": distribution, "logits": tail_logits}

    mocker.patch.object(model, "impute_single_permutation_", side_effect=predict_column)
    with pytest.raises(ValueError, match="Input X contains infinity"):
        model.generate_synthetic_data(n_samples=1, n_permutations=1)

    predicted_columns.clear()
    actor = TabPFNActor("tabpfn_unsupervised")
    actor._columns = ["a", "b"]
    actor._codes = {}

    output = actor.generate(model, 1, n_permutations=1)

    assert predicted_columns == [0, 1]
    assert output.to_numpy().tolist() == [[4.0, 4.0]]
    assert actor.run_metadata["repaired_samples"] == 2
