from ..base import Provider

from .algo.nondp import IterativeAlgoNonDP
from .algo.rap_softmax import IterAlgoRAPSoftmax
from .utils import get_per_round_budget_zCDP
from .utils.rap_utils import wrap_data, get_qm, get_model


_RAP_MODELS = {}


@Provider.define
def rap_provider(model):
    if model in _RAP_MODELS:
        return _RAP_MODELS[model]()
    raise KeyError(f"Model not found: {model}")


def _rap_model(klass=None, name=None):
    def decorator(klass):
        global _RAP_MODELS
        m = name or klass.__name__
        _RAP_MODELS[m] = klass
        return klass

    if klass is None:
        return decorator
    return decorator(klass)


def domain_from_df(df, warn=True):
    if warn:
        import warnings

        warnings.warn(
            "Domain not supplied for the dataset. " "Generated domain may not cover all values."
        )
    return {attr: len(df[attr].unique()) for attr in df.columns}


class RAPBase:
    # hyperparameters for RAP (most are default)
    marginal = 3
    K = 1000
    max_idxs = 1024
    samples_per_round = 2
    alpha = 0.5
    seed = 0


@_rap_model
class RAP(RAPBase):
    def fit(self, df, T=2000, domain=None, device="cpu"):
        if isinstance(domain, str):
            import json

            with open(domain, "r") as domainfile:
                domain = json.load(domainfile)
        data = wrap_data(df, domain or domain_from_df(df))
        qm = get_qm(data, self.marginal, device)
        model = get_model(qm, self.K, device, self.seed)
        self.generator = model["G"]

        algo = IterativeAlgoNonDP(
            self.generator,
            T,
            seed=self.seed,
            lr=model["lr"],
            eta_min=model["eta_min"],
            max_idxs=self.max_idxs,
            max_iters=1,
            sample_by_error=True,
            log_freq=1,
        )

        algo.fit(qm.get_answers(data).to(device))

    def generate(self, count):
        return self.generator.get_syndata(num_samples=count).df


@_rap_model
class RAPSoftmax(RAPBase):
    def fit(self, df, epsilon, delta=1e-6, T=2000, domain=None, device="mps"):
        if isinstance(domain, str):
            import json

            with open(domain, "r") as domainfile:
                domain = json.load(domainfile)
        data = wrap_data(df, domain or domain_from_df(df))
        qm = get_qm(data, self.marginal, device)
        model = get_model(qm, self.K, device, self.seed)
        self.generator = model["G"]

        eps0, rho = get_per_round_budget_zCDP(
            epsilon, delta, T * self.samples_per_round, alpha=self.alpha
        )
        algo = IterAlgoRAPSoftmax(
            self.generator,
            T,
            eps0,
            seed=self.seed,
            samples_per_round=self.samples_per_round,
            lr=model["lr"],
            max_iters=1,
            max_idxs=self.max_idxs,
            verbose=True,
        )

        algo.fit(qm.get_answers(data).to(device))

    def generate(self, count):
        return self.generator.get_syndata(num_samples=count).df
