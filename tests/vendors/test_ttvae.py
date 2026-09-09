"""Tests for TTVAE's batch sizes and saved model files."""

import numpy as np

from .helpers import N_SAMPLES, SEED, dataset, make_actor, skip_unless_active


pytestmark = skip_unless_active("ttvae")


def test_fit_handles_one_row_last_batch():
    data = dataset("mixed_types")
    actor = make_actor("ttvae", "ttvae", {"epochs": 2, "batch_size": N_SAMPLES - 1}, data=data)

    generated = actor.fit_and_generate(data, count=20, _random_seed=SEED)

    assert len(generated) == 20
    assert np.isfinite(generated["continuous"]).all()


def test_fit_writes_no_checkpoint(tmp_path):
    data = dataset("mixed_types")
    actor = make_actor("ttvae", "ttvae", data=data)
    model = actor.build_model(data, epochs=1, batch_size=64)

    model.fit(data, discrete_columns=["categorical"], save_path=str(tmp_path))

    assert not (tmp_path / "model.pt").exists()
