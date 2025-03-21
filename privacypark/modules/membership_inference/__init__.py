from abc import ABC
import asyncio
import importlib
import logging
from pathlib import Path
from dataclasses import replace


import numpy as np
from omegaconf import OmegaConf
import ray

from privacypark.datatypes import DomainConfig
from privacypark.generators import spin_actor
from privacypark.generators.preprocessing import make_preprocessor_from_domain_config
from privacypark.modules.membership_inference.utils import (
    featurize_df_ensemble,
    get_histogram_domain,
    select_vulnerable_records,
)
from privacypark.utils import deterministic, load_df, persist_checkpoint


log = logging.getLogger(__name__)


HISTOGRAM_BIN_COUNT = 5
DEFAULT_TARGET_SIZE = 1000
DEFAULT_TEST_SPLIT = 0.5


def prepare_training_data(results):
    X = []
    y = []

    for result in results:
        X.extend([result["features_in"], result["features_out"]])
        y.extend([1, 0])  # 1 for in, 0 for out

    return np.array(X), np.array(y)


def evaluate_attack(X, y, clf, random_state=None):
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    # Split into train/test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=DEFAULT_TEST_SPLIT, random_state=random_state)

    # Train and evaluate
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_pred),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


class AbstractFlow(ABC)
    def __init__(self, cfg, ui):
        self.cfg = cfg
        self.ui = ui

    async def _collect_futures_with_progress(self, futures, task_name):
        results = []
        await self.ui.update_task(__name__, task_name, 0, len(futures))
        for i, future in enumerate(asyncio.as_completed(futures)):
            results.append(await future)
            await self.ui.update_task(__name__, task_name, i + 1, len(futures))
        return results


class MIAFlow(AbstractFlow):
    def __init__(self, cfg, ui):
        self.cfg = cfg
        self.ui = ui
        self.output_path = Path(cfg.modules.membership_inference.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        self.reps = cfg.modules.membership_inference.reps
        self.target_size = cfg.modules.membership_inference.get("target_size", DEFAULT_TARGET_SIZE)
        self.synth_count = cfg.modules.membership_inference.synth_count

        # Classifier configuration
        classifier_config = OmegaConf.to_container(cfg.modules.membership_inference.classifier, resolve=True)
        clf_pkg, clf_name = classifier_config["name"].rsplit(".", 1)
        clf_mod = importlib.import_module(clf_pkg)
        self.clf = getattr(clf_mod, clf_name)(**classifier_config.get("params", {}))

        self.rng = np.random.default_rng(42)

        # Load original data
        self.orig_df = load_df(self.cfg.dataset.filename)
        self.orig_domain = DomainConfig.from_json_string(Path(self.cfg.dataset.domain).read_text())
        self.orig_histogram_domain = get_histogram_domain(self.orig_df, HISTOGRAM_BIN_COUNT)



    def find_vulnerable_record(self, *, debug=True) -> int:
        if debug:
            return 0
        # Currently returns index of the first vulnerable record
        # Could be enhanced to select multiple vulnerable records
        return select_vulnerable_records(self.orig_df, nb_records=1)[0]

    def create_datasets(self, target_record_idx):
        # Use sets for tracking indices
        all_indices = set(self.orig_df.index)
        target_record_set = {target_record_idx}

        if target_record_idx not in all_indices:
            raise ValueError(f"Target record index {target_record_idx} not found in DataFrame")

        # Select indices for target dataset (excluding the target record)
        remaining_indices = list(all_indices - target_record_set)
        if len(remaining_indices) < self.target_size - 1:
            raise ValueError(f"Dataset size ({len(remaining_indices)}) too small for target size ({self.target_size})")
        target_indices = set(self.rng.choice(remaining_indices, size=self.target_size - 1, replace=False))

        # Create target and non-target index sets
        target_indices_with_record = target_indices | target_record_set
        non_target_indices = all_indices - target_indices_with_record

        return (
            self.orig_df.loc[list(target_indices_with_record)].reset_index(drop=True),
            self.orig_df.loc[list(non_target_indices)].reset_index(drop=True),
        )

    @persist_checkpoint(path="generator={gen_config.name}/rep={rep}.pkl")
    @deterministic
    async def run_repetition(self, rep, target_df, remaining_df, gen_config):
        # Create "out" version by replacing target record with random record
        target_df_without_record = target_df.copy()
        target_df_without_record.iloc[-1] = remaining_df.sample(1).iloc[0]

        actor, nominal_encoder, continuous_encoder = await spin_actor(gen_config)
        processor = make_preprocessor_from_domain_config(self.orig_domain, nominal_encoder, continuous_encoder)

        async def _fit_and_generate(df, offset):
            preprocessed_df = processor.fit_transform(df)
            preprocessed_df.convert_dtypes()
            return await actor.fit_and_generate.remote(
                ray.put(preprocessed_df), self.synth_count, _random_seed_offset=offset
            )

        synth_in, synth_out = await asyncio.gather(
            _fit_and_generate(target_df, rep * 2), _fit_and_generate(target_df_without_record, rep * 2 + 1)
        )

        # Extract features
        features_in, features_out = [
            featurize_df_ensemble(synth_df, HISTOGRAM_BIN_COUNT, self.orig_histogram_domain)
            for synth_df in [synth_in, synth_out]
        ]

        return {"rep": rep, "features_in": features_in, "features_out": features_out}

    @persist_checkpoint(path="generator={gen_config.name}/mia_results.json")
    async def run_for_generator(self, gen_config, target_df, remaining_df):
        futures = [self.run_repetition(rep, target_df, remaining_df, gen_config) for rep in range(self.reps)]

        # Collect results
        results = await self._collect_futures_with_progress(futures, f"attack_{gen_config.name}")

        # Prepare data and evaluate
        X, y = prepare_training_data(results)
        metrics = evaluate_attack(X, y, self.clf, random_state=self.rng.integers(0, 2**32))
        return {"generator": gen_config.name, **metrics}

    @persist_checkpoint(path="mia_results.json")
    async def run(self):
        # Find target record
        target_record_idx = self.find_vulnerable_record()
        log.info("Selected target record index: %i", target_record_idx)

        # Create datasets
        target_df, remaining_df = self.create_datasets(target_record_idx)

        # Run attacks sequentially
        all_results = [
            await self.run_for_generator(replace(generator, name=name), target_df, remaining_df)
            for name, generator in self.cfg.generators.items()
        ]

        return {
            "target_record_idx": target_record_idx,
            "target_size": self.target_size,
            "reps": self.reps,
            "results": all_results,
        }


async def run(cfg, ui):
    return await MIAFlow(cfg, ui).run()
