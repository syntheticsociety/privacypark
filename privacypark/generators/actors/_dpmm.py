"""Privacy repairs for dpmm 0.1.9 without changing its selection algorithm."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dpmm.models.base.mbi import Dataset
from dpmm.models.priv_bayes import ExponentialMechanism
from dpmm.processing.binners import PrivTreeBinner
from dpmm.processing.table_binner import TableBinner
from sklearn.preprocessing import OrdinalEncoder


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


class PublicDomainBinner(TableBinner):
    """Use public domains and learn numerical bins with DP, including for sample constants."""

    def fit(self, df: pd.DataFrame) -> None:
        self.dtypes = df.dtypes
        self.col_order = df.columns.tolist()
        self.binners = {}
        self.cat_encoders = {}
        self.bin_domain = {}
        self.nan_columns = {}
        self.static_columns = {}
        self.num_cols = [col for col in df.columns if "categories" not in self.domain[col]]
        self.cat_cols = [col for col in df.columns if col not in self.num_cols]

        epsilon = self.binner_settings["epsilon"]
        if self.num_cols:
            epsilon /= len(self.num_cols)

        for col in self.cat_cols:
            categories = self.domain[col]["categories"]
            self.bin_domain[col] = len(categories)
            self.cat_encoders[col] = OrdinalEncoder(categories=[categories]).fit(df[[col]])

        for col in self.num_cols:
            settings = dict(self.binner_settings, epsilon=epsilon, **self.domain[col])
            binner = PrivTreeBinner(**settings, rnd=self.random_state)
            binner.fit(df[col].to_numpy())
            # Deep private splits can round to the same floating-point edge.
            # Remove zero-width intervals before encoding or inverse sampling.
            binner.bins = np.unique(binner.bins)
            binner.n_bins = len(binner.bins) - 1
            self.binners[col] = binner
            self.bin_domain[col] = binner.bin_domain
        self.is_fit = True
