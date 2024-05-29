import json
import logging

from pathlib import Path

import numpy as np
import pandas as pd
import ray

from privacypark import generators
from privacypark import utils
from tqdm import tqdm


log = logging.getLogger(__name__)


def extract_features(df):
    records = df.to_numpy()
    return np.concatenate(
        [
            np.nanmean(records, axis=0),
            np.nanmedian(records, axis=0),
            np.nanvar(records, axis=0),
        ]
    )


@utils.deterministic
def gen_sample(ref, orig_count, synth_count, generator, user, _random_seed_offset=None):
    ref = utils.load_df(ref)
    user = utils.load_df(user)
    orig_df = ref.sample(synth_count - 1, replace=True)
    orig_df_0 = pd.concat([orig_df, ref.sample(1)], ignore_index=True)
    orig_df_1 = pd.concat([orig_df, user], ignore_index=True)
    synth_df_0 = generators.generate(
        generator.model,
        synth_count,
        orig_df_0,
        generator.get("model_params"),
        generator.get("fit_params"),
        generator.get("gen_params"),
    )
    synth_df_1 = generators.generate(
        generator.model,
        synth_count,
        orig_df_1,
        generator.get("model_params"),
        generator.get("fit_params"),
        generator.get("gen_params"),
    )
    return extract_features(synth_df_0), extract_features(synth_df_1)


def gen_samples(ref, orig_count, synth_count, sample_count, generator, user):
    futures = []
    for i in tqdm(range(sample_count)):
        futures.append(
            gen_sample(
                ref,
                orig_count,
                synth_count,
                generator,
                user,
                _random_seed_offset=i,
            )
        )

    results_0 = []
    results_1 = []
    for i in futures:
        features_0, features_1 = i
        results_0.append(features_0)
        results_1.append(features_1)
    X_0 = np.vstack(results_0)
    X_1 = np.vstack(results_1)
    y_0 = np.zeros(sample_count, dtype=int)
    y_1 = np.ones(sample_count, dtype=int)
    return np.vstack([X_0, X_1]), np.concatenate([y_0, y_1])


def attack(
    ref,
    synth,
    orig_count,
    synth_count,
    sample_count,
    generator,
    classifier,
    user,
):
    import importlib

    clf_pkg, clf_name = classifier.name.rsplit(".", 1)
    clf_mod = importlib.import_module(clf_pkg, __package__)
    clf = getattr(clf_mod, clf_name)(**classifier.get("params", {}))

    X, y = gen_samples(ref, orig_count, synth_count, sample_count, generator, user)
    clf.fit(X, y)

    X_test = extract_features(utils.load_df(synth))[np.newaxis, :]
    return clf.predict(X_test)[0], clf.predict_proba(X_test)[0, 1]


@ray.remote
@utils.checkpoint
def rep(
    ref,
    synth,
    orig_count,
    synth_count,
    sample_count,
    generator,
    classifier,
    user,
    output,
    _checkpoint=None,
):
    bit, score = attack(
        ref, synth, orig_count, synth_count, sample_count, generator, classifier, user
    )
    with open(output, "w") as f:
        json.dump({"bit": int(bit), "score": float(score)}, f)


def run_each(name, generator, cfg):
    modcfg = cfg.privacy.membership_inference
    reps = modcfg.reps
    output_path = Path(modcfg.output_path)
    
    futures = []
    for i in range(reps):
        rep_dir = output_path / f"rep/{i}"
        ref = rep_dir / "ref_df.csv"
        synth = rep_dir / f"synth_df_{name}.csv"
        user = rep_dir / "user.csv"
        output_rep = rep_dir / f"result_{name}.json"

        Path(output_rep).parent.mkdir(parents=True, exist_ok=True)

        futures.append(
            rep.remote(
                ref,
                synth,
                modcfg.orig_count ,
                modcfg.synth_count,
                 modcfg.sample_count,
                generator,
                modcfg.classifier,
                user,
                output_rep,
                _checkpoint=f"{output_rep}.chk",
            )
        )

    if not futures:
        log.info("Skipping membership attack")
    else:
        desc = f"privacy.membership_inference: Attack ({name})"
        list(tqdm(utils.to_iterator(futures), total=reps, desc=(desc or "Attack")))

    utils.collect_reps(
        reps,
        rep_dir / f"result_{name}.json",
        rep_dir / "answer.txt",
        output_path / f"{name}.csv",
        _checkpoint=f"{modcfg.output_path}/{name}.csv.chk",
    )

def run(cfg):
    for name, generator in cfg.generators.items():
        run_each(name, generator, cfg)

    modcfg = cfg.privacy.membership_inference
    output_path = Path(modcfg.output_path)
    results_path = output_path / "results.csv"
    utils.collect_all(
        output_path / "{generator}.csv",
        results_path,
        generator=cfg.generators.keys(),
        _checkpoint=results_path.with_suffix(".chk"),
    )
