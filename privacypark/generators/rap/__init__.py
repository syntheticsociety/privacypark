import warnings

import pandas as pd
import ray

from .algo.nondp import IterativeAlgoNonDP
from .algo.rap_softmax import IterAlgoRAPSoftmax
from .utils import get_per_round_budget_zCDP
from .utils.rap_utils import get_model
from .utils.rap_utils import get_qm
from .utils.rap_utils import wrap_data


@ray.remote
class RAPActor:
    """A Ray actor for generating synthetic data using RAP."""

    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None):
        all_models = {
            "rap": RAPModel,
            "rapsoftmax": RAPSoftmaxModel
        }

        if model_name not in all_models:
            raise ValueError(f"Model not found: {model_name}")
        self._model = all_models[model_name]
        self._model_params = model_params or {}
        self._fit_params = fit_params or {}
        self._gen_params = gen_params or {}

    def fit_and_generate(self, orig_df: pd.DataFrame, count: int):
        self._model = self._model(**self._model_params)
        self._model.fit(orig_df, **self._fit_params)

        return None, self._model.generate(count, **self._gen_params)


def domain_from_df(df, warn=True):
    if warn:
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


class RAPModel(RAPBase):
    def fit(self, df, T=2000, domain=None, device="cpu"):
        if isinstance(domain, str):
            import json

            with open(domain) as domainfile:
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


class RAPSoftmaxModel(RAPBase):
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

