import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ray
from tqdm import tqdm

from privacypark import generators, utils
from privacypark.modules.membership_inference.utils import extract_features


log = logging.getLogger(__name__)


@utils.deterministic
def gen_training_sample(ref, synth_count, generator, user):
    orig_df = ref.sample(synth_count - 1, replace=True)
    orig_df_0 = pd.concat([orig_df, ref.sample(1)], ignore_index=True)
    orig_df_1 = pd.concat([orig_df, user], ignore_index=True)

    def _gen(data):
        return generators.generate(
            generator["model"],
            synth_count,
            data,
            generator.get("model_params"),
            generator.get("fit_params"),
            generator.get("gen_params"),
        )
    
    synth_df_0 = _gen(orig_df_0)
    synth_df_1 = _gen(orig_df_1)

    return extract_features(synth_df_0), extract_features(synth_df_1)


def gen_training_samples(ref, synth_count, training_iterations, generator, user):
    ref = utils.load_df(ref)
    user = utils.load_df(user)

    futures = []
    for i in range(training_iterations):
        futures.append(
            gen_training_sample(
                ref,
                synth_count,
                generator,
                user,
                _random_seed_offset=i,
            )
        )

    features_0, features_1 = zip(*futures)
    X = np.vstack([np.vstack(features_0), np.vstack(features_1)])  # noqa: N806
    y = np.concatenate([[0] * training_iterations, [1] * training_iterations])
    return X, y


def attack(
    ref,
    synth,
    synth_count,
    training_iterations,
    generator,
    classifier,
    user,
):
    import importlib

    clf_pkg, clf_name = classifier['name'].rsplit(".", 1)
    clf_mod = importlib.import_module(clf_pkg, __package__)
    clf = getattr(clf_mod, clf_name)(**classifier.get("params", {}))

    X, y = gen_training_samples(ref, synth_count, training_iterations, generator, user)
    clf.fit(X, y)

    X_test = extract_features(utils.load_df(synth))[np.newaxis, :]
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
    bit, score = attack(
        ref, synth, synth_count, training_iterations, generator, classifier, user
    )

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
