from types import SimpleNamespace

import pandas as pd
import pytest

from .helpers import make_actor, skip_unless_active
from tests.generators.actor.helpers import model_instance


pytestmark = skip_unless_active("realtabformer")


@pytest.mark.parametrize(("n_critic", "sampling_fails"), [(0, False), (5, False), (5, True)])
def test_sampling_preserves_values(monkeypatch, n_critic, sampling_fails) -> None:
    from realtabformer import REaLTabFormer, rtf_sampler
    from realtabformer.data_utils import decode_column_values, process_data

    data = pd.DataFrame(
        {
            "passthrough__text": ["01", "+1", "-01"],
            "passthrough__missing": ["01", None, "-01"],
            "passthrough__label": [".", "0.", "3."],
            "passthrough__integer": [1, 2, 3],
            "passthrough_extra__number": [0.125, 1.5, 2.75],
            "passthrough_extra__small": [1e-10, 2e-10, 3e-10],
        }
    )
    expected = data.convert_dtypes().assign(passthrough_extra__small=0)
    encoded, _ = process_data(data, numeric_nparts=1)
    sample_values = encoded.apply(decode_column_values)
    original_fix = rtf_sampler.fix_multi_decimal

    def sample(self, **kwargs):
        sampler = object.__new__(rtf_sampler.REaLSampler)
        sampler.__dict__.update(self.__dict__, processed_columns=list(sample_values.columns))
        result = sampler._convert_to_table(sampler._recover_data_values(sample_values))
        pd.testing.assert_frame_equal(result, expected, check_dtype=False)
        assert pd.api.types.is_numeric_dtype(result["passthrough_extra__small"])
        if sampling_fails:
            raise RuntimeError("sampling failed")
        return result

    def fit(self, df, **kwargs):
        self._extract_column_info(df)
        if kwargs["n_critic"] > 0:
            self.sample()
        self.trainer_state = None
        return SimpleNamespace(state=SimpleNamespace(epoch=1))

    monkeypatch.setattr(REaLTabFormer, "sample", sample)
    monkeypatch.setattr(REaLTabFormer, "fit", fit)
    actor = make_actor("realtabformer", "tabular")
    model = model_instance(actor)
    prepared = actor.prepare_data(data)
    prepared_tokens, _ = process_data(prepared, numeric_nparts=1)
    pd.testing.assert_frame_equal(encoded, prepared_tokens)

    if sampling_fails:
        with pytest.raises(RuntimeError, match="sampling failed"):
            actor.fit(model, prepared, n_critic=n_critic, device="cpu")
    else:
        actor.fit(model, prepared, n_critic=n_critic, device="cpu")
        actor.generate(model, 3, device="cpu")

    assert rtf_sampler.fix_multi_decimal is original_fix


@pytest.mark.parametrize("values", [[1e9 + 0.1234, 2e9 + 0.5678], [-1e9 - 0.1234, 1.5], [1e9 + 0.1, 0.1234]])
def test_number_format_keeps_decimal_places(values) -> None:
    from realtabformer.data_utils import process_numeric_data

    data = pd.DataFrame({"x": values})
    actor = make_actor("realtabformer", "tabular")
    model = actor.build_model(data)

    encoded, _ = process_numeric_data(data["x"], max_len=model.numeric_max_len)

    assert encoded.astype(float).tolist() == values
