import pytest

from .abstract import AbstractActorTest


pytest.importorskip(
    "mbi", reason="private-pgm (mbi) not installed; run via `pixi run test-vendors` (env-tests-privatepgm)"
)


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
