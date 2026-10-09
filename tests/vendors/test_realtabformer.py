import pandas as pd
import pytest

from .helpers import make_actor, skip_unless_active
from tests.generators.actor.helpers import model_instance


pytestmark = skip_unless_active("realtabformer")


@pytest.mark.parametrize("sampling_fails", [False, True])
def test_zero_fix_preserves_text_and_restores_library_function(monkeypatch, sampling_fails) -> None:
    from realtabformer import REaLTabFormer, rtf_sampler
    from realtabformer.data_utils import decode_column_values, decode_processed_column, process_data

    data = pd.DataFrame({"x": [1e-10, 2e-10], "label": [".", "0."]})
    encoded, _ = process_data(data, numeric_nparts=1)
    sample_values = encoded.apply(decode_column_values)
    sampler = object.__new__(rtf_sampler.REaLSampler)
    sampler.processed_columns = list(sample_values.columns)
    original_fix = rtf_sampler.fix_multi_decimal

    def sample(self, **kwargs):
        result = sampler._recover_data_values(sample_values).rename(columns=decode_processed_column)
        assert pd.api.types.is_numeric_dtype(result["x"])
        assert result["x"].tolist() == [0, 0]
        assert result["label"].tolist() == [".", "0."]
        if sampling_fails:
            raise RuntimeError("sampling failed")
        return result

    monkeypatch.setattr(REaLTabFormer, "sample", sample)
    model = model_instance(make_actor("realtabformer", "tabular"))

    if sampling_fails:
        with pytest.raises(RuntimeError, match="sampling failed"):
            model.sample(n_samples=2)
    else:
        model.sample(n_samples=2)

    assert rtf_sampler.fix_multi_decimal is original_fix


@pytest.mark.parametrize("values", [[1e9 + 0.1234, 2e9 + 0.5678], [-1e9 - 0.1234, 1.5], [1e9 + 0.1, 0.1234]])
def test_number_format_keeps_decimal_places(values) -> None:
    from realtabformer.data_utils import process_numeric_data

    data = pd.DataFrame({"x": values})
    actor = make_actor("realtabformer", "tabular")
    model = actor.build_model(data)

    encoded, _ = process_numeric_data(data["x"], max_len=model.numeric_max_len)

    assert encoded.astype(float).tolist() == values
