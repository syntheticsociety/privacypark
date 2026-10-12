from contextlib import nullcontext

import pandas as pd
import pytest

from privacypark.generators.actors import dpart


@pytest.mark.parametrize(
    ("model_name", "epsilon", "incomplete"),
    [("dpsynthpop", 1.0, True), ("dpsynthpop", None, False), ("independent", 1.0, False), ("privbayes", 1.0, False)],
)
def test_privacy_status(model_name, epsilon, incomplete, mocker, caplog) -> None:
    actor = dpart.DPartActor(model_name, model_params={"epsilon": epsilon})
    mocker.patch.object(actor, "_default_dpsynthpop_methods", return_value={})
    for name in ["_seeded_diffprivlib", "_mi_sensitivity_in_bits", "_public_categories"]:
        mocker.patch.object(dpart, name, return_value=nullcontext())
    model = mocker.Mock(methods={})
    data = pd.DataFrame({"a": [0, 1]})

    actor.fit(model, data)

    model.fit.assert_called_once_with(data)
    assert actor.run_metadata.get("dp_accounting") == ("incomplete" if incomplete else None)
    assert ("selecting observed classes or choosing methods from private data" in caplog.text) == incomplete
