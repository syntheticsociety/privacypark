from abc import ABC, abstractmethod
import math
import warnings

from .algo.nondp import IterativeAlgoNonDP
from .algo.rap_softmax import IterAlgoRAPSoftmax
from .utils import get_per_round_budget_zCDP
from .utils.rap_utils import get_model, get_qm, wrap_data


def domain_from_df(df, warn=True):
    if warn:
        warnings.warn(
            "Domain not supplied for the dataset. " "Generated domain may not cover all values."
        )
    # PATCH: upstream sizes each attribute by its number of distinct values, but RAP indexes
    # its one-hot matrix by the value itself, so the size must bound the largest code: codes
    # that skip values (an empty bin, a category absent from a sample) go outside the bounds.
    return {attr: int(max(df[attr].max(), len(df[attr].unique()) - 1)) + 1 for attr in df.columns}


class RAPBase(ABC):
    # hyperparameters for RAP (most are default)
    marginal = 3
    K = 1000
    max_idxs = 1024
    samples_per_round = 2
    alpha = 0.5
    seed = 0
    max_iters = 1  # One iteration for RAP (non DP)

    @abstractmethod
    def fit(self, df, *args, **kwargs):
        pass


    def prepare_model(self, df, domain, device):
        if isinstance(domain, str):
            import json

            with open(domain) as domainfile:
                domain = json.load(domainfile)

        data = wrap_data(df, domain or domain_from_df(df))
        # Adjust marginal to be at most the number of attributes
        effective_marginal = min(self.marginal, len(data.domain.attrs))
        qm = get_qm(data, effective_marginal, device)
        model = get_model(qm, self.K, device, self.seed)
        self.generator = model["G"]

        return data, qm, model

    def generate(self, count):
        return self.generator.get_syndata(num_samples=count).df


class RAPModel(RAPBase):
    def fit(self, df, T=2000, domain=None, device="cuda"):
        data, qm, model = self.prepare_model(df, domain, device)

        algo = IterativeAlgoNonDP(
            self.generator,
            T,
            seed=self.seed,
            lr=model["lr"],
            eta_min=model["eta_min"],
            max_idxs=self.max_idxs,
            max_iters=self.max_iters,
            sample_by_error=True,
            log_freq=1,
        )

        algo.fit(qm.get_answers(data).to(device))
        # Non-private RAP fits exact answers to every query in one round of T optimisation steps.
        # If the largest query error barely changes between halfway and the end, T steps were enough.
        self.run_info = {
            "rounds": 1,
            "steps": T,
            "queries_per_step": self.max_idxs,
            "max_error_halfway": algo.true_max_errors[(T - 1) // 2],
            "max_error_final": algo.true_max_errors[-1],
        }

    def generate(self, count):
        return self.generator.get_syndata(num_samples=count).df


class RAPSoftmaxModel(RAPBase):
    max_iters = 1000   # One thousand iteration for RAP-softmax (DP)
    # Upstream's settings (examples/scripts/gen_fixed/run_adult.sh): 25 rounds, and at most 10,000
    # measured queries in each optimisation step. The paper tunes the number of rounds, between 2
    # and 100, for each epsilon; we use 25 for every epsilon.
    default_T = 25
    max_idxs = 10000

    def fit(self, df, epsilon, delta, T=None, domain=None, device="cuda"):
        if isinstance(domain, str):
            import json

            with open(domain) as domainfile:
                domain = json.load(domainfile)

        data, qm, model = self.prepare_model(df, domain, device)

        # PATCH: Each round consumes whole workloads, so the algorithm runs out of queries to
        # measure after ceil(workloads / samples_per_round) rounds and stops there. Budgeting for
        # more rounds than can run spreads epsilon over unused composition steps, leaving the
        # released data needlessly noisy.
        max_rounds = math.ceil(len(qm.workload_idxs) / self.samples_per_round)
        if T is None:
            T = min(self.default_T, max_rounds)
        elif T > max_rounds:
            warnings.warn(
                f"T={T} exceeds the {max_rounds} rounds available for "
                f"{len(qm.workload_idxs)} workloads. Using T={max_rounds} instead."
            )
            T = max_rounds

        eps0, rho = get_per_round_budget_zCDP(
            epsilon, delta, T * self.samples_per_round, alpha=self.alpha
        )
        if eps0 <= 0:
            # With nothing to spend per round, queries are picked at random and the noise is unbounded.
            raise ValueError(
                f"epsilon={epsilon}, delta={delta} leaves no per-round privacy budget; use 0 < delta < 1."
            )
        algo = IterAlgoRAPSoftmax(
            self.generator,
            T,
            eps0,
            seed=self.seed,
            samples_per_round=self.samples_per_round,
            lr=model["lr"],
            max_iters=self.max_iters,
            max_idxs=self.max_idxs,
            verbose=True,
        )

        algo.fit(qm.get_answers(data).to(device))
        self.run_info = {
            "rounds": T,
            "marginals_per_round": self.samples_per_round,
            "max_steps_per_round": self.max_iters,
            "max_queries_per_step": self.max_idxs,
            "delta": delta,
            "cdp_rho": rho,
        }


