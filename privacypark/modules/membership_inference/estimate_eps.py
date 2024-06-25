import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ray
import ray.actor
from tqdm import tqdm

from privacypark import generators, utils

from .utils import blackbox_auc_est_eps, extract_features, select_vulnerable_records


log = logging.getLogger(__name__)


# Fraction of the features used for training/validating the MIA
TRAINING_FRACTION = 0.4
VALIDATION_FRACTION = 0.2


@ray.remote
class PrivacyEstimator:
    """
    Estimate empirical epsilon for a synthetic data generator using a MIA.

    Attributes:
    -----------
        df (pd.DataFrame): Dataset to use for training the MIA.
        count (int): Number of reference records to sample from df.
        vuln_record (int): Index of vulnerable canary record in df
        synth_count (int): Number of synthetic records to generate.
        generator (object): omegaconf configuration for synthetic data generator model.

    Methods:
    --------
        generate_training_features(): Generates features for training the MIA.
        estimate_eps(): Estimates the privacy loss (epsilon) by evaluating the MIA.
        rep(output_rep): Runs the privacy estimation and saves the results to a specified file.
    """
    def __init__(self, df, count, vuln_record_idx, synth_count, generator, nb_all=100):  # 2=debug
        self.df = df
        self.count = count
        self.vuln_record_idx = vuln_record_idx
        self.synth_count = synth_count
        self.generator = generator
        self.nb_all = nb_all

        if self.df.shape[0] <= self.count:
            raise ValueError("Number of records in the dataset must be greater than the number of reference records.")


    def generate_synthetic_data(self, ref: pd.DataFrame):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            return generators.generate(
                self.generator.model,
                self.synth_count,
                ref,
                self.generator.get("model_params"),
                self.generator.get("fit_params"),
                self.generator.get("gen_params"),
            )
    
    def generate_reference_pairs(self):
        n = self.df.shape[0]

        # Sample `count` indices for reference datasets w/o and w/ the vulnerable record
        candidates = np.delete(np.arange(n), self.vuln_record_idx)
        ref_0_idxs = np.random.choice(candidates, self.count, replace=False)
        ref_1_idxs = ref_0_idxs.copy()
        ref_1_idxs[-1] = self.vuln_record_idx

        ref_0 = self.df.loc[ref_0_idxs]
        ref_1 = self.df.loc[ref_1_idxs]

        return ref_0, ref_1

    @utils.deterministic
    def generate_training_features(self):
        ref_0, ref_1 = self.generate_reference_pairs()

        features_0 = []
        features_1 = []
        for _ in range(self.nb_all):
            # Generate nb_all versions of synthetic datasets from the same two reference datasets
            synth_0 = self.generate_synthetic_data(ref_0)
            synth_1 = self.generate_synthetic_data(ref_1)

            feat_0 = extract_features(synth_0)
            feat_1 = extract_features(synth_1)
            features_0.append(feat_0)
            features_1.append(feat_1)

        return features_0, features_1

    def estimate_eps(self):
        features_0, features_1 = self.generate_training_features()

        n_train = int(TRAINING_FRACTION * self.nb_all)
        n_valid = int(VALIDATION_FRACTION * self.nb_all)
        n_test = self.nb_all - n_train - n_valid

        if n_train == 0 or n_valid == 0 or n_test == 0:
            raise ValueError("Training, validation, and test sets must have at least one sample.")

        bb_en_auc, emp_eps_approxdp_en = blackbox_auc_est_eps(features_0, features_1, n_train, n_valid, n_test, delta=1e-5)

        return bb_en_auc, emp_eps_approxdp_en

    @utils.checkpoint
    def rep(self, output_rep, *, _checkpoint=None):
        bb_en_auc, emp_eps_approxdp_en = self.estimate_eps()

        with open(output_rep, "w") as f:
            json.dump({"blackbox_auc": bb_en_auc, "emp_eps_approxdp": emp_eps_approxdp_en}, f)


def run_each(name, generator, cfg):
    orig_df = utils.load_df(cfg.dataset.filename)
    count = cfg.modules.membership_inference.orig_count

    modcfg = cfg.modules.membership_inference
    nb_vuln_records = modcfg.get("vulnerable_records", 1)
    
    # vuln_records = select_vulnerable_records(orig_df, nb_records=nb_vuln_records)
    vuln_records = [0]  # DEBUG

    futures = []
    for i, vuln_record in enumerate(vuln_records):
        rep_dir = Path(modcfg.output_path) / "estimate_eps" / f"rep={i}" / f"model={name}"
        Path(rep_dir).mkdir(parents=True, exist_ok=True)
        eps_result_path = rep_dir / "result.json"
        
        estimator = PrivacyEstimator.remote(orig_df, count, vuln_record, modcfg.synth_count, generator)
        futures.append(
            estimator.rep.remote(eps_result_path, _checkpoint=f"{eps_result_path}.chk")
        )

    if not futures:
        log.info("Skipping membership attack")
    else:
        tqdm_desc = f"privacy.membership_inference: Estimating epsilon ({name})"
        list(tqdm(utils.to_iterator(futures), total=nb_vuln_records, desc=tqdm_desc))


def run(cfg):
    for name, generator in cfg.generators.items():
        run_each(name, generator, cfg)

    output_path = Path(cfg.modules.membership_inference.output_path) / "estimate_eps"
    results_path = output_path / "results.csv"

    utils.collect_all(
        output_path / "rep={rep}/model={model}/result.json",
        results_path,
        keys={"rep": range(cfg.modules.membership_inference.reps),
              "model": cfg.generators.keys()},
        _checkpoint=results_path.with_suffix(".chk"),
    )
