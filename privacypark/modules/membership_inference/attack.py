import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ray
from tqdm import tqdm

from privacypark import generators, utils
from privacypark.modules.membership_inference.utils import (
    featurize_df_ensemble,
    get_histogram_domain,
)


log = logging.getLogger(__name__)


@ray.remote
class MIAAttack:
    bins_hist_features = 5

    def __init__(self, ref, synth_count, training_iterations, generator, user):
        self.ref = utils.load_df(ref)
        self.synth_count = synth_count
        self.training_iterations = training_iterations
        self.generator = generator
        self.user = utils.load_df(user)

    def _gen(self, data):
        return generators.generate(
            self.generator["model"],
            self.synth_count,
            data,
            self.generator.get("model_params"),
            self.generator.get("fit_params"),
            self.generator.get("gen_params"),
        )

    @utils.deterministic
    def gen_training_sample(self):
        orig_df = self.ref.sample(self.synth_count - 1, replace=True)
        self.histogram_domain = get_histogram_domain(orig_df, MIAAttack.bins_hist_features)

        orig_df_0 = pd.concat([orig_df, self.ref.sample(1)], ignore_index=True)
        orig_df_1 = pd.concat([orig_df, self.user], ignore_index=True)

        synth_df_0 = self._gen(orig_df_0)
        synth_df_1 = self._gen(orig_df_1)

        feat_0 = featurize_df_ensemble(synth_df_0, MIAAttack.bins_hist_features, self.histogram_domain)
        feat_1 = featurize_df_ensemble(synth_df_1, MIAAttack.bins_hist_features, self.histogram_domain)

        return feat_0, feat_1

    def gen_training_samples(self):
        futures = [self.gen_training_sample(_random_seed_offset=i) for i in range(self.training_iterations)]

        features_0, features_1 = zip(*futures)
        X = np.vstack([np.vstack(features_0), np.vstack(features_1)])  # noqa: N806
        y = np.concatenate([[0] * self.training_iterations, [1] * self.training_iterations])
        return X, y

    def attack(self, synth, classifier):
        import importlib

        clf_pkg, clf_name = classifier['name'].rsplit(".", 1)
        clf_mod = importlib.import_module(clf_pkg, __package__)
        clf = getattr(clf_mod, clf_name)(**classifier.get("params", {}))

        X, y = self.gen_training_samples()
        clf.fit(X, y)

        synth_df = utils.load_df(synth)
        X_test = featurize_df_ensemble(synth_df, MIAAttack.bins_hist_features, self.histogram_domain).reshape(1, -1)
        return clf.predict(X_test)[0], clf.predict_proba(X_test)[0, 1]

@ray.remote
@utils.checkpoint
def rep(
    ref,
    ans,
    synth,
    synth_count,
    training_iterations,
    generator,
    classifier,
    user,
    output,
):
    mia_attack = MIAAttack.remote(ref, synth_count, training_iterations, generator, user)
    bit, score = ray.get(mia_attack.attack.remote(synth, classifier))

    ans = utils.load_int(ans)

    result = {"secret": ans, "bit": int(bit), "score": float(score)}
    
    with open(output, "w") as f:
        json.dump(result, f)


def run_each(name, generator, cfg):
    modcfg = cfg.modules.membership_inference
    reps = modcfg.reps
    output_path = Path(modcfg.output_path)
    
    from omegaconf import DictConfig, OmegaConf

    runtime_env = generator.get("runtime_env")
    if runtime_env:
        if isinstance(runtime_env, DictConfig):
            runtime_env = OmegaConf.to_container(runtime_env, resolve=True)

        rep_fn = rep.options(runtime_env=runtime_env).remote
    else:
        rep_fn = rep.remote

    futures = []
    for i in range(reps):
        rep_dir = output_path / f"rep={i}"
        ref = rep_dir / "ref_df.csv"
        ans = rep_dir / "answer.txt"
        synth = rep_dir / f"model={name}/synth_df.csv"
        user = rep_dir / "user.csv"
        output_rep = rep_dir / f"model={name}/result.json"

        Path(rep_dir).mkdir(parents=True, exist_ok=True)

        futures.append(
            rep_fn(
                ref,
                ans,
                synth,
                modcfg.synth_count,
                modcfg.training_iterations,
                OmegaConf.to_container(generator, resolve=True),
                OmegaConf.to_container(modcfg.classifier, resolve=True),
                user,
                output_rep,
                _checkpoint=f"{output_rep}.chk",
            )
        )

    if not futures:
        log.info("Skipping membership attack")
    else:
        tqdm_desc = f"privacy.membership_inference: Attack ({name})"
        list(tqdm(utils.to_iterator(futures), total=reps, desc=tqdm_desc))


def run(cfg):
    generators.run(cfg, "membership_inference")

    for name, generator in cfg.generators.items():
        run_each(name, generator, cfg)

    output_path = Path(cfg.modules.membership_inference.output_path)
    results_path = output_path / "results.csv"

    utils.collect_all(
        output_path / "rep={rep}/model={model}/result.json",
        results_path,
        keys={"rep": range(cfg.modules.membership_inference.reps),
              "model": cfg.generators.keys()},
        _checkpoint=results_path.with_suffix(".chk"),
    )
