from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("torch", reason="TabPFN needs pytorch. Run `pixi run -e env-tests-tabpfn pytest`.")
import torch

from privacypark.generators.actors.tabpfn import TabPFNActor

from .helpers import skip_unless_active


pytestmark = skip_unless_active("tabpfn")


class Estimator:
    def set_categorical_features(self, indices):
        self.categorical_features = indices

    def get_inference_config(self):
        return SimpleNamespace(MAX_NUMBER_OF_CLASSES=10)

    def fit(self, X, y):
        self.y = y


@pytest.mark.parametrize(
    ("target", "codes", "expected"),
    [(0, [-1, 0, 3], [-1, 0, 3, 3]), (1, [-1, *range(0, 33, 3)], [-1, 0, 12, 30])],
)
def test_regression_preserves_values(monkeypatch, target, codes, expected) -> None:
    from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

    column = "nominal_as_ordinal_auto__label"
    data = pd.DataFrame({"minmax__x": [0.0, 0.5, 1.0] * (10 * len(codes)), column: codes * 30})
    clf, reg = Estimator(), Estimator()
    model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)
    monkeypatch.setattr(model, "init_model_and_get_model_config", lambda: None)
    actor = TabPFNActor("tabpfn_unsupervised")
    actor._columns = list(data.columns)

    actor.fit(model, data)
    selected, _, _ = model.density_(torch.full((4, 2), np.nan), model.X_, [], target)
    monkeypatch.setattr(
        model, "generate_synthetic_data", lambda **kwargs: torch.tensor([[0, -2.0], [0, 1.4], [0, 4.7], [0, 20]])
    )

    assert selected is reg
    assert reg.y.tolist() == (data["minmax__x"].tolist() if target == 0 else list(range(len(codes))) * 30)
    assert actor.generate(model, 4)[column].tolist() == expected
