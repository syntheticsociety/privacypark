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
def gen_sample(ref, orig_count, synth_count, generator, user):
    ref = utils.load_df(ref)
    user = utils.load_df(user)
    orig_df = ref.sample(synth_count - 1, replace=True)
    orig_df_0 = pd.concat([orig_df, ref.sample(1)], ignore_index=True)
    orig_df_1 = pd.concat([orig_df, user], ignore_index=True)

    def _gen(data):
        return generators.generate(
            generator.model,
            synth_count,
            data,
            generator.get("model_params"),
            generator.get("fit_params"),
            generator.get("gen_params"),
        )
    
    synth_df_0 = _gen(orig_df_0)
    synth_df_1 = _gen(orig_df_1)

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
    ans,
    synth,
    orig_count,
    synth_count,
    sample_count,
    generator,
    classifier,
    user,
    output,
):
    bit, score = attack(
        ref, synth, orig_count, synth_count, sample_count, generator, classifier, user
    )

    ans = utils.load_int(ans)

    result = {"secret": ans, "bit": int(bit), "score": float(score)}
    
    with open(output, "w") as f:
        json.dump(result, f)


def run_each(name, generator, cfg):
    modcfg = cfg.privacy.membership_inference
    reps = modcfg.reps
    output_path = Path(modcfg.output_path)
    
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
            rep.remote(
                ref,
                ans,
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


def run(cfg):
    for name, generator in cfg.generators.items():
        run_each(name, generator, cfg)

    output_path = Path(cfg.privacy.membership_inference.output_path)
    results_path = output_path / "results.csv"

    utils.collect_all(
        output_path / "rep={rep}/model={model}/result.json",
        results_path,
        keys={"rep": range(cfg.privacy.membership_inference.reps),
              "model": cfg.generators.keys()},
        _checkpoint=results_path.with_suffix(".chk"),
    )
