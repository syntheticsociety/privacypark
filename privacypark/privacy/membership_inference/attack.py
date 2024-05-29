import json
import logging
from pathlib import Path

import numpy
import pandas
import ray

from privacypark import generators
from privacypark import utils
from tqdm import tqdm


log = logging.getLogger(__name__)


def extract_features(df):
    records = df.to_numpy()
    return numpy.concatenate(
        [
            numpy.nanmean(records, axis=0),
            numpy.nanmedian(records, axis=0),
            numpy.nanvar(records, axis=0),
        ]
    )


@utils.deterministic
def gen_sample(ref, orig_count, synth_count, generator, user, _random_seed_offset=None):
    ref = utils.load_df(ref)
    user = utils.load_df(user)
    orig_df = ref.sample(synth_count - 1, replace=True)
    orig_df_0 = pandas.concat([orig_df, ref.sample(1)], ignore_index=True)
    orig_df_1 = pandas.concat([orig_df, user], ignore_index=True)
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
    X_0 = numpy.vstack(results_0)
    X_1 = numpy.vstack(results_1)
    y_0 = numpy.zeros(sample_count, dtype=int)
    y_1 = numpy.ones(sample_count, dtype=int)
    return numpy.vstack([X_0, X_1]), numpy.concatenate([y_0, y_1])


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

    X, y = gen_samples(
        ref, orig_count, synth_count, sample_count, generator, user
    )
    clf.fit(X, y)

    X_test = extract_features(utils.load_df(synth))[numpy.newaxis, :]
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
        ref,
        synth,
        orig_count,
        synth_count,
        sample_count,
        generator,
        classifier,
        user
    )
    with open(output, "w") as f:
        json.dump({"bit": int(bit), "score": float(score)}, f)


def run(
    ref,
    synth,
    orig_count,
    synth_count,
    sample_count,
    generator,
    classifier,
    user,
    output,
    reps,
    desc=None,
):
    futures = []
    for i in range(reps):
        output_rep = utils.format_rep(output, i)
        Path(output_rep).parent.mkdir(parents=True, exist_ok=True)

        futures.append(
            rep.remote(
                utils.format_rep(ref, i),
                utils.format_rep(synth, i),
                orig_count,
                synth_count,
                sample_count,
                generator,
                classifier,
                utils.format_rep(user, i),
                output_rep,
                _checkpoint=f"{output_rep}.chk",
            )
        )

    if not futures:
        log.info(f"Skipping membership attack")
    else:
        results = list(tqdm(utils.to_iterator(futures), total=reps, desc=(desc or "Attack")))
