"""Privacy repairs for dpmm 0.1.9 without changing its selection algorithm."""

from __future__ import annotations

import numpy as np

from dpmm.models.base.mbi import Dataset
from dpmm.models.priv_bayes import ExponentialMechanism


class BoundedExponentialMechanism(ExponentialMechanism):
    """Calibrate normalized mutual information using its score range [0, 1]."""

    def compute_delta(self, data: Dataset) -> float:
        # Upstream divides the structure budget by the number of attributes.
        # A score in [0, 1] has sensitivity at most 1 under either adjacency.
        return len(data.domain.attrs) / self.epsilon

    def __call__(self, input_vector: np.ndarray) -> np.ndarray:
        return super().__call__(np.clip(input_vector, 0.0, 1.0))


def repair_privbayes() -> None:
    """Replace the upstream selection helper before any model is fitted."""
    from dpmm.models import priv_bayes

    priv_bayes.ExponentialMechanism = BoundedExponentialMechanism
