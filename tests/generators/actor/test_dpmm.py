"""Tests for the fixed dpmm adapter policy."""

import pytest

from privacypark.core.exceptions import UnknownParameterError
from privacypark.generators.actors.dpmm import DPMMActor


@pytest.mark.parametrize(
    ("section", "params"),
    [
        ("model", {"proc_epsilon": None}),
        ("model", {"binner_type": "uniform"}),
        ("model", {"disable_processing": True}),
        ("fit", {"public": True}),
    ],
)
def test_processing_policy_cannot_be_overridden(section: str, params: dict) -> None:
    with pytest.raises(UnknownParameterError):
        DPMMActor("mst", **{f"{section}_params": params})
