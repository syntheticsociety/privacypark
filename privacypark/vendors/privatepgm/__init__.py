import itertools
import logging

import numpy as np
import pandas as pd


def _validate_codes(data: pd.DataFrame, domain: dict[str, int] | None = None) -> None:
    """Check that every value is a finite, non-negative integer code, within the domain when one is given."""
    for col in data.columns:
        values = np.asarray(data[col], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Column {col!r} contains NaN or infinite values; impute or drop them before fitting.")
        if (values < 0).any():
            invalid = sorted(np.unique(values[values < 0]).tolist())
            raise ValueError(
                f"Column {col!r} contains negative codes {invalid}; private-PGM needs non-negative "
                "integer codes (-1 encodes a missing value or an unknown category)."
            )
        if not np.array_equal(values, np.floor(values)):
            raise ValueError(f"Column {col!r} is not integer-coded; discretise it before fitting private-PGM.")
        if domain is None:
            continue
        if col not in domain:
            raise ValueError(f"Column {col!r} is missing from the provided domain {sorted(domain)}.")
        if (values >= domain[col]).any():
            raise ValueError(
                f"Column {col!r} contains code {int(values.max())} but the domain only has room for "
                f"{domain[col]} value(s). The domain does not match the encoded data."
            )


def _resolve_domain(data: pd.DataFrame, domain: dict[str, int] | None):
    """Validate the codes and return an mbi Domain, deriving one from the data when none is given."""
    _validate_codes(data, domain)
    if domain is None:
        # this undercounts: a category the data never shows gets no code, hence no slot
        logging.getLogger(__name__).warning("No domain provided; deriving one from the codes present in the data.")
        domain = {col: int(data[col].max()) + 1 for col in data.columns}
    from mbi import Domain

    return Domain.fromdict(domain)


class MSTModel:
    def __init__(self, epsilon, delta=1e-9):
        self.epsilon = epsilon
        self.delta = delta
        self.model = None
        self.undo_compress_fn = None

    def fit(self, data: pd.DataFrame, domain: dict[str, int] | None = None):
        domain = _resolve_domain(data, domain)
        from mbi import Dataset, estimation  # noqa: I001
        from privacypark.vendors.privatepgm.cdp2adp import cdp_rho
        from privacypark.vendors.privatepgm.mst import compress_domain, measure, select

        dataset = Dataset(data.astype(int).to_dict("list"), domain)

        rho = cdp_rho(self.epsilon, self.delta)
        sigma = np.sqrt(3 / (2 * rho))
        cliques = [(col,) for col in dataset.domain]

        log1 = measure(dataset, cliques, sigma)
        dataset, log1, undo_compress_fn = compress_domain(dataset, log1)
        cliques = select(dataset, rho / 3.0, log1)
        log2 = measure(dataset, cliques, sigma)

        self.model = estimation.MirrorDescent().estimate(dataset.domain, log1 + log2, iters=10000)
        self.undo_compress_fn = undo_compress_fn

    def sample(self, size: int | None = None):
        synth = self.undo_compress_fn(self.model.synthetic_data(size))
        return pd.DataFrame(synth.to_dict(), columns=synth.domain.attributes)


class AIMModel:
    def __init__(self, epsilon, delta=1e-9):
        self.epsilon = epsilon
        self.delta = delta

    def fit(
        self,
        data: pd.DataFrame,
        domain: dict[str, int] | None = None,
        kways: int = 2,
        max_cells: int = 10_000,
        max_model_size: int = 80,
        max_iters: int = 1_000,
    ):
        domain = _resolve_domain(data, domain)
        from mbi import Dataset  # noqa: I001
        from privacypark.vendors.privatepgm.aim import AIM

        data = Dataset(data.astype(int).to_dict("list"), domain)

        workload = list(itertools.combinations(data.domain, kways))
        sizes = {cl: data.domain.size(cl) for cl in workload}
        workload = [cl for cl in workload if sizes[cl] <= max_cells]
        # PATCH: without this, AIM fails much later and blames the privacy budget for a domain that is just too wide
        if not workload:
            over = sorted(sizes.values())
            why = f"they need {over[0]}-{over[-1]} cells" if over else f"the data has only {len(data.domain)} columns"
            raise ValueError(
                f"No {kways}-way marginal fits within max_cells={max_cells}: {why}. "
                "Raise max_cells, use fewer categories per column, or lower kways."
            )
        workload = [(cl, 1.0) for cl in workload]

        aim = AIM(self.epsilon, self.delta, max_model_size=max_model_size, max_iters=max_iters)
        self.model = aim.run(data, workload)

    def sample(self, size: int | None = None):
        synth = self.model.synthetic_data(size)
        return pd.DataFrame(synth.to_dict(), columns=synth.domain.attributes)
