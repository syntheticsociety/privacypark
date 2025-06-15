import json
import logging

from pathlib import Path

import numpy as np
import pandas as pd
import ray
import ray.actor

from tqdm import tqdm

from .utils import (
    blackbox_auc_est_eps,
    featurize_df_ensemble,
    get_histogram_domain,
    select_vulnerable_records,
)
from privacypark.generators import Provider, generator_config_from_omegaconf
from privacypark.utils import checkpoint, collect_all, deterministic, load_df, to_iterator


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

    def __init__(self, df, count, vuln_record_idx, synth_count, generator_config, nb_all=100, bins_hist_features=5):
        self.df = df
        self.count = count
        self.vuln_record_idx = vuln_record_idx
        self.synth_count = synth_count
        self.nb_all = nb_all

        if df.shape[0] <= count:
            raise ValueError("Number of records in the dataset must be greater than the number of reference records.")

        self.bins_hist_features = bins_hist_features
        self.histogram_domain = get_histogram_domain(self.df, bins_hist_features)

        self.generator_config = generator_config
        self.gen_actor_handle = Provider.get_model_from_config(generator_config)

    def generate_synthetic_data(self, ref: pd.DataFrame):
        return ray.get(self.gen_actor_handle.fit_and_generate.remote(ref, self.synth_count))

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

    @deterministic
    def generate_training_features(self):
        # Generate reference datasets and extract features
        ref_0, ref_1 = self.generate_reference_pairs()

        def generate_features(ref):
            features = []
            for _ in range(self.nb_all):
                synth = self.generate_synthetic_data(ref)
                feat = featurize_df_ensemble(synth, self.bins_hist_features, self.histogram_domain)
                features.append(feat)
            return features

        return generate_features(ref_0), generate_features(ref_1)

    def estimate_eps(self):
        features_0, features_1 = self.generate_training_features()

        n_train = int(TRAINING_FRACTION * self.nb_all)
        n_valid = int(VALIDATION_FRACTION * self.nb_all)
        n_test = self.nb_all - n_train - n_valid

        if n_train == 0 or n_valid == 0 or n_test == 0:
            raise ValueError("Training, validation, and test sets must have at least one sample.")

        bb_en_auc, emp_eps_approxdp_en = blackbox_auc_est_eps(
            features_0, features_1, n_train, n_valid, n_test, delta=1e-5
        )

        return bb_en_auc, emp_eps_approxdp_en

    @checkpoint(absolute_path="{output_rep}.chk")
    def rep(self, output_rep: Path):
        bb_en_auc, emp_eps_approxdp_en = self.estimate_eps()
        output_rep.write_text(json.dumps({"blackbox_auc": bb_en_auc, "emp_eps_approxdp": emp_eps_approxdp_en}))


class PrivacyEstimatorFlow:
    def __init__(self, cfg):
        self.cfg = cfg
        self.modcfg = cfg.modules.membership_inference
        self.output_path = Path(self.modcfg.output_path) / "estimate_eps"
        self.orig_count = self.modcfg.orig_count
        self.synth_count = self.modcfg.synth_count

    @checkpoint(absolute_path="{vuln_records_path}.chk")
    @deterministic
    def select_records(self, orig_df, vuln_records_path):
        if vuln_records_path.exists():
            return json.loads(vuln_records_path.read_text())

        nb_vuln_records = self.modcfg.get("vulnerable_records", 1)
        vuln_records = select_vulnerable_records(orig_df, nb_records=nb_vuln_records)
        vuln_records_path.write_text(json.dumps(vuln_records))
        return vuln_records

    def run_single_generator(self, gen_config):
        log.info(f"Estimating epsilon for generator: {gen_config.name}")

        orig_df = load_df(self.cfg.dataset.filename)
        vuln_records_path = self.output_path / "vulnerable_records.json"
        vuln_records = self.select_records(orig_df, vuln_records_path)

        futures = []
        for i, vuln_record in enumerate(vuln_records):
            output_rep_model = self.output_path / f"rep={i}" / f"model={gen_config.name}"
            output_rep = output_rep_model / "result.json"
            output_rep_model.mkdir(parents=True, exist_ok=True)

            estimator = PrivacyEstimator.remote(orig_df, self.orig_count, vuln_record, self.synth_count, gen_config)
            futures.append(estimator.rep.remote(output_rep))

        tqdm_desc = f"privacy.membership_inference: Estimating epsilon ({gen_config.name})"
        list(tqdm(to_iterator(futures), total=nb_vuln_records, desc=tqdm_desc))

    def run(self):
        for name, generator in self.cfg.generators.items():
            gen_config = generator_config_from_omegaconf(name, generator)
            self.run_single_generator(gen_config)

        results_path = self.output_path / "results.csv"

        collect_all(
            self.output_path / "rep={rep}/model={model}/result.json",
            results_path,
            keys={"rep": range(self.modcfg.get("vulnerable_records", 1)), "model": self.cfg.generators.keys()},
        )
