import itertools

import numpy as np
import pandas as pd


class MSTModel:
    def __init__(self, epsilon=1.0, delta=1e-9):
        self.epsilon = epsilon
        self.delta = delta

        self.model = None
        self.undo_compress_fn = None

    def fit(self, data: pd.DataFrame):
        from mbi import Dataset, Domain, estimation  # noqa: I001
        from privacypark.generators.privatepgm.cdp2adp import cdp_rho
        from privacypark.generators.privatepgm.mst import compress_domain, measure, select

        data = Dataset(data, Domain.fromdict({col: len(data[col].unique()) for col in data.columns}))

        rho = cdp_rho(self.epsilon, self.delta)
        sigma = np.sqrt(3 / (2 * rho))
        cliques = [(col,) for col in data.domain]

        log1 = measure(data, cliques, sigma)
        data, log1, undo_compress_fn = compress_domain(data, log1)
        cliques = select(data, rho / 3.0, log1)
        log2 = measure(data, cliques, sigma)

        self.model = estimation.mirror_descent(data.domain, log1 + log2, iters=10000)
        self.undo_compress_fn = undo_compress_fn

    def sample(self, size: int | None = None):
        synth = self.model.synthetic_data(size)
        return self.undo_compress_fn(synth).df


class AIMModel:
    def __init__(self, epsilon=1.0, delta=1e-9):
        self.epsilon = epsilon
        self.delta = delta

        self.est = None

    def fit(
        self,
        data: pd.DataFrame,
        kways: int = 2,
        max_cells: int = 10_000,
        max_model_size: int = 80,
        max_iters: int = 1_000,
    ):
        from mbi import Dataset, Domain  # noqa: I001
        from privacypark.generators.privatepgm.aim import AIM

        data = Dataset(data, Domain.fromdict({col: len(data[col].unique()) for col in data.columns}))

        workload = list(itertools.combinations(data.domain, kways))
        workload = [cl for cl in workload if data.domain.size(cl) <= max_cells]
        workload = [(cl, 1.0) for cl in workload]

        aim = AIM(self.epsilon, self.delta, max_model_size=max_model_size, max_iters=max_iters)
        self.model = aim.run(data, workload)

    def sample(self, size: int | None = None):
        return self.model.synthetic_data(size).df
