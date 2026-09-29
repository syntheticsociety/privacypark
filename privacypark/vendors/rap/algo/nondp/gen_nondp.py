# SPDX-License-Identifier: MIT
# Copyright (c) 2022 @terranceliu
# Modifications copyright (c) 2026 Luc Rocher

import torch
import numpy as np

from tqdm import tqdm
from torch import optim

from ...qm import KWayMarginalQMTorch, KWayMarginalSetQMTorch
from ..base import IterativeAlgorithmTorch


class IterativeAlgoNonDP(IterativeAlgorithmTorch):
    def __init__(
        self,
        G,
        T,
        loss_p=2,
        lr=1e-4,
        eta_min=1e-5,
        max_idxs=10000,
        max_iters=1,
        sample_by_error=False,
        log_freq=0,
        save_all=False,
        save_best=False,
        default_dir=None,
        verbose=False,
        seed=None,
    ):
        super().__init__(
            G, T, eps0=0, alpha=0, default_dir=default_dir, verbose=verbose, seed=seed
        )
        self.loss_p = loss_p
        self.lr = lr
        self.eta_min = eta_min
        self.max_idxs = max_idxs
        self.max_iters = max_iters

        self.sample_by_error = sample_by_error
        self.log_freq = 1 if sample_by_error else log_freq
        if sample_by_error and log_freq != 1:
            print("sample_by_error=True -> defaulting log_freq to 1")
        self.save_all = save_all
        self.save_best = save_best
        assert log_freq >= 0, "record_all_errors must be >= 0"
        if log_freq == 0:
            assert not save_best, "save_best=True requires record_all_errors > 0"

        self.optimizerG = optim.Adam(self.G.generator.parameters(), lr=self.lr)
        self.schedulerG = None
        if self.eta_min is not None:
            self.schedulerG = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizerG, self.T, eta_min=self.eta_min
            )

    def _valid_qm(self):
        return (KWayMarginalQMTorch, KWayMarginalSetQMTorch)

    def _sample(self, scores):
        pass

    def _measure(self, answers):
        pass

    def _get_loss(self, idxs):
        errors = self._get_sampled_query_errors(idxs=idxs)
        loss = torch.norm(errors, p=self.loss_p) / len(errors)
        return loss

    @staticmethod
    def _sampling_weights(errors):
        # PATCH: upstream computes errors / errors.sum(), which is 0/0 -> NaN once the synthetic
        # answers match the true ones exactly, crashing torch.multinomial. A fully converged
        # error vector means uniform sampling, so fall back to that.
        total = errors.sum()
        if not torch.isfinite(total) or total <= 0:
            return torch.full_like(errors, 1.0 / max(len(errors), 1))
        weights = errors / total
        return torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _sample_indices(p, num_samples):
        # PATCH: draw num_samples indices, with replacement, in proportion to the weights p. Upstream
        # uses torch.multinomial, which refuses more than 2**24 weights, while large domains have
        # more queries than that. Looking up uniform random numbers in the running total of the
        # weights draws from the same distribution, whatever the number of weights.
        cdf = torch.cumsum(p.double(), dim=0)
        draws = torch.rand(num_samples, dtype=torch.float64, device=cdf.device) * cdf[-1]
        return torch.searchsorted(cdf, draws, right=True).clamp_(max=len(p) - 1)

    def fit(self, true_answers):
        if self.verbose:
            print("Fitting to query answers...")
        self.past_query_idxs = torch.arange(self.qm.num_queries)
        self.past_measurements = true_answers.clone()

        syn_answers = self.G.get_qm_answers()
        errors = (true_answers - syn_answers).abs()
        p = self._sampling_weights(errors)

        pbar = tqdm(range(self.T)) if self.verbose else range(self.T)
        for t in pbar:
            if self.verbose and self.log_freq > 0:
                pbar.set_description("Max Error: {:.6}".format(errors.max()))

            # if t > 200:
            #     errors = (true_answers - syn_answers).abs()
            #     print(errors.abs().sort()[0][:-10])
            #     print(errors.abs().max().item())
            #     print(errors.abs().mean().item())
            #     import pdb
            #     pdb.set_trace()

            if self.sample_by_error:
                for _ in range(self.max_iters):
                    self.optimizerG.zero_grad()
                    idxs = self._sample_indices(p, self.max_idxs)  # PATCH: see _sample_indices
                    loss = self._get_loss(idxs)
                    loss.backward()
                    self.optimizerG.step()
            else:
                idxs_all = torch.randperm(len(errors))
                for idxs in torch.split(idxs_all, self.max_idxs):
                    self.optimizerG.zero_grad()
                    loss = self._get_loss(idxs)
                    loss.backward()
                    self.optimizerG.step()

            if self.schedulerG is not None:
                self.schedulerG.step()

            if self.log_freq > 0 and t % self.log_freq == 0:
                syn_answers = self.G.get_qm_answers()
                errors = (true_answers - syn_answers).abs()
                p = self._sampling_weights(errors)  # PATCH: see _sampling_weights
                self.record_errors(true_answers, syn_answers)
                if self.save_best and np.min(self.true_max_errors) == self.true_max_errors[-1]:
                    self.save("best.pt")

            if self.save_all:
                self.save("last.pt")

        self.save("last.pt")
