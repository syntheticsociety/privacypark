from abc import ABC, abstractmethod
import warnings

import ray

from privacypark.generators.actor import AbstractActor

from .algo.nondp import IterativeAlgoNonDP
from .algo.rap_softmax import IterAlgoRAPSoftmax
from .utils import get_per_round_budget_zCDP
from .utils.rap_utils import get_model, get_qm, wrap_data


@ray.remote
class RAPActor(AbstractActor):
    """A Ray actor for generating synthetic data using RAP."""

    def _get_model_cls(self, model_name: str):
        all_models = {
            "rap": RAPModel,
            "rapsoftmax": RAPSoftmaxModel
        }

        if model_name not in all_models:
            raise ValueError(f"Model not found: {model_name}")
        return all_models[model_name]


def domain_from_df(df, warn=True):
    if warn:
        warnings.warn(
            "Domain not supplied for the dataset. " "Generated domain may not cover all values."
        )
    return {attr: len(df[attr].unique()) for attr in df.columns}


class RAPBase(ABC):
    # hyperparameters for RAP (most are default)
    marginal = 3
    K = 1000
    max_idxs = 1024
    samples_per_round = 2
    alpha = 0.5
    seed = 0

    @abstractmethod
    def fit(self, df, *args, **kwargs):
        pass


    def prepare_model(self, df, domain, device):
        if isinstance(domain, str):
            import json

            with open(domain) as domainfile:
                domain = json.load(domainfile)

        data = wrap_data(df, domain or domain_from_df(df))
        qm = get_qm(data, self.marginal, device)
        model = get_model(qm, self.K, device, self.seed)
        self.generator = model["G"]
        
        return data, qm, model
    
    def generate(self, count):
        return self.generator.get_syndata(num_samples=count).df


class RAPModel(RAPBase):
    def fit(self, df, T=2000, domain=None, device="cpu"):
        data, qm, model = self.prepare_model(df, domain, device)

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

            with open(domain) as domainfile:
                domain = json.load(domainfile)

        data, qm, model = self.prepare_model(df, domain, device)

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


