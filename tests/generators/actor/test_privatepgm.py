import pytest

from privacypark.generators.actors.base import DEFAULT_DELTA
from privacypark.generators.actors.privatepgm import PrivatePGMActor
from privacypark.vendors.privatepgm.cdp2adp import cdp_rho

from tests.generators.actor.helpers import model_instance


@pytest.mark.parametrize("model_name", ["aim", "mst"])
def test_records_delta_and_rho(model_name: str) -> None:
    actor = PrivatePGMActor(model_name, model_params={"epsilon": 2.0})

    model_instance(actor)

    assert actor.run_metadata == {"delta": DEFAULT_DELTA, "cdp_rho": cdp_rho(2.0, DEFAULT_DELTA)}
