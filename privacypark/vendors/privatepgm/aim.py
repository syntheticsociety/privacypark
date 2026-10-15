"""Implementation of AIM: An Adaptive and Iterative Mechanism for DP Synthetic Data.

Note that with the default settings, AIM can take many hours to run.  You can configure
the runtime /utility tradeoff via the max_model_size flag.  We recommend setting it to 1.0
for debugging, but keeping the default value of 80 for any official comparisons to this mechanism.

Note that we assume in this file that the data has been appropriately preprocessed so that there are no large-cardinality categorical attributes.  If there are, we recommend using something like "compress_domain" from mst.py.  Since our paper evaluated already-preprocessed datastes, we did not implement that here for simplicity.
"""

import itertools

import jax
from tqdm import tqdm

from mbi import (
    LinearMeasurement,
    estimation,
    junction_tree,
    Dataset
)
import numpy as np

from .mechanism import Mechanism


def powerset(iterable):
    "powerset([1,2,3]) --> (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(itertools.combinations(s, r) for r in range(1, len(s) + 1))


def downward_closure(Ws):
    ans = set()
    for proj in Ws:
        ans.update(powerset(proj))
    # PATCH: upstream sorts by length alone, leaving equal-length cliques in set/hash order, so
    # results depended on PYTHONHASHSEED; tie-breaking on the clique makes the order total.
    return sorted(ans, key=lambda cl: (len(cl), cl))


def hypothetical_model_size(domain, cliques):
    jtree, _ = junction_tree.make_junction_tree(domain, cliques)
    maximal_cliques = junction_tree.maximal_cliques(jtree)
    cells = sum(domain.size(cl) for cl in maximal_cliques)
    size_mb = cells * 8 / 2**20
    return size_mb


def compile_workload(workload):
    weights = {cl: wt for (cl, wt) in workload}
    workload_cliques = weights.keys()

    def score(cl):
        return sum(weights[workload_cl] * len(set(cl) & set(workload_cl)) for workload_cl in workload_cliques)

    return {cl: score(cl) for cl in downward_closure(workload_cliques)}


def filter_candidates(candidates, model, size_limit):
    ans = {}
    free_cliques = downward_closure(model.cliques)
    for cl in candidates:
        cond1 = (
                    junction_tree.hypothetical_model_size(model.domain, (*model.cliques, cl)) <= size_limit
        )
        cond2 = cl in free_cliques
        if cond1 or cond2:
            ans[cl] = candidates[cl]
    return ans


class AIM(Mechanism):
    def __init__(
        self,
        epsilon,
        delta,
        prng=None,
        rounds=None,
        max_model_size=80,
        max_iters=1000,
        structural_zeros={},
        bounded=True,
    ):
        super().__init__(epsilon, delta, bounded=bounded, prng=prng if prng is not None else np.random)
        self.rounds = rounds
        self.max_iters = max_iters
        self.max_model_size = max_model_size
        self.structural_zeros = structural_zeros

    def worst_approximated(self, candidates, answers, model, eps, sigma):
        errors = {}
        sensitivity = {}
        for cl in candidates:
            wgt = candidates[cl]
            x = answers[cl]
            bias = np.sqrt(2 / np.pi) * sigma * model.domain.size(cl)
            xest = model.project(cl).datavector()

            # Check for NaN in model estimation output
            if np.isnan(xest).any():
                raise ValueError(
                    f"Model projection for clique {cl} returned NaN values. "
                    f"This may indicate model convergence issues. "
                    f"sigma={sigma}, domain_size={model.domain.size(cl)}"
                )

            errors[cl] = wgt * (np.linalg.norm(x - xest, 1) - bias)
            sensitivity[cl] = abs(wgt)

        if not sensitivity:
            # No valid candidates found - all filtered out
            return None

        # Check for NaN in computed errors
        nan_errors = [cl for cl, err in errors.items() if np.isnan(err)]
        if nan_errors:
            raise ValueError(
                f"Error computation produced NaN for cliques: {nan_errors[:5]}{'...' if len(nan_errors) > 5 else ''}. "
                f"sigma={sigma}, eps={eps}"
            )

        max_sensitivity = max(sensitivity.values())

        # Check for zero sensitivity (all weights are 0)
        if max_sensitivity == 0:
            raise ValueError(
                f"All {len(candidates)} candidate cliques have zero weight (sensitivity=0). "
                f"This prevents the exponential mechanism from selecting a candidate. "
                f"Check your workload definition - cliques in the downward closure may not overlap with workload."
            )

        return self.exponential_mechanism(errors, eps, max_sensitivity)

    def run(self, data: Dataset, workload, initial_cliques=None):
        rounds = self.rounds or 16 * len(data.domain)
        candidates = compile_workload(workload)
        answers = {cl: data.project(cl).datavector() for cl in candidates}

        if not initial_cliques:
            initial_cliques = [cl for cl in candidates if len(cl) == 1]  # use one-way marginals

        oneway = [cl for cl in candidates if len(cl) == 1]

        sigma = np.sqrt(rounds / (2 * 0.9 * self.rho))
        epsilon = np.sqrt(8 * 0.1 * self.rho / rounds)

        measurements = []
        rho_used = len(oneway) * 0.5 / sigma**2
        for cl in tqdm(initial_cliques, desc="Initializing model with one-way marginals"):
            x = answers[cl]
            y = x + self.gaussian_noise(sigma, x.size)
            measurements.append(LinearMeasurement(y, cl, stddev=sigma))

        model = estimation.MirrorDescent().estimate(
            data.domain, measurements, iters=self.max_iters, callback_fn=lambda *_: None
        )
        # Release memory used by earlier estimates so it does not build up as AIM runs
        jax.clear_caches()

        # Precompute domain sizes for all candidates
        domain_sizes = {cl: data.domain.size(cl) for cl in candidates}

        potentials = None  # FIX: initialize potentials to avoid reference before assignment
        terminate = False
        for t in tqdm(range(rounds), desc="Running AIM iterations"):
            if terminate:
                break
            if self.rho - rho_used < 2 * (0.5 / sigma**2 + 1.0 / 8 * epsilon**2):
                # Just use up whatever remaining budget there is for one last round
                remaining = self.rho - rho_used
                sigma = np.sqrt(1 / (2 * 0.9 * remaining))
                epsilon = np.sqrt(8 * 0.1 * remaining)
                terminate = True

            rho_used += 1.0 / 8 * epsilon**2 + 0.5 / sigma**2
            size_limit = self.max_model_size * rho_used / self.rho

            small_candidates = filter_candidates(candidates, model, size_limit)
            
            if not small_candidates:
                if t == 0:
                    raise RuntimeError(
                        f"AIM: No valid candidates at iteration 0. This typically means the privacy budget "
                        f"(epsilon={self.epsilon}, delta={self.delta}) is too small for the given max_model_size={self.max_model_size}. "
                        f"Try increasing epsilon, delta, or max_model_size."
                    )
                # After iteration 0, we've made some progress - just terminate
                break
            
            cl = self.worst_approximated(small_candidates, answers, model, epsilon, sigma)
            
            if cl is None:
                if t == 0:
                    raise RuntimeError(
                        f"AIM: Could not select a candidate at iteration 0. "
                        f"This typically means the privacy budget is too small."
                    )
                break

            if cl not in answers:
                answers[cl] = data.project(cl).datavector()

            n = domain_sizes[cl]
            x = answers[cl]
            y = x + self.gaussian_noise(sigma, n)
            measurements.append(LinearMeasurement(y, cl, stddev=sigma))
            z = model.project(cl).datavector()


            pcliques = list(set(M.clique for M in measurements))
            potentials = model.potentials.expand(pcliques)
            model = estimation.MirrorDescent().estimate(
                data.domain, measurements, iters=self.max_iters, warm_start=potentials, callback_fn=lambda *_: None
            )
            jax.clear_caches()
            w = model.project(cl).datavector()
            if np.linalg.norm(w - z, 1) <= sigma * np.sqrt(2 / np.pi) * n:
                sigma /= 2
                epsilon *= 2

        model = estimation.MirrorDescent().estimate(data.domain, measurements, iters=self.max_iters, warm_start=potentials)
        jax.clear_caches()
        return model



def default_params():
    """
    Return default parameters to run this program

    :returns: a dictionary of default parameter settings for each command line argument
    """
    params = {}
    params["dataset"] = "../data/adult.csv"
    params["domain"] = "../data/adult-domain.json"
    params["epsilon"] = 1.0
    params["delta"] = 1e-9
    params["noise"] = "laplace"
    params["max_model_size"] = 80
    params["max_iters"] = 1000
    params["degree"] = 2
    params["num_marginals"] = None
    params["max_cells"] = 10000

    return params
