import asyncio
import logging

import numpy as np
import pandas as pd
import ray

from privacypark.generators.provider import Provider
from privacypark.modules.membership_inference.utils import (
    featurize_df_ensemble,
    get_histogram_domain,
)
from privacypark.utils import deterministic, load_df


log = logging.getLogger(__name__)


@ray.remote
@deterministic
def gen_training_sample(ref, histogram_domain, synth_count: int, user, gen_config):
    orig_df = ref.sample(synth_count - 1, replace=True)

    orig_df_0 = pd.concat([orig_df, ref.sample(1)], ignore_index=True)  # TODO: check if this is correct
    orig_df_1 = pd.concat([orig_df, user], ignore_index=True)

    actor = Provider.get_model_from_config(gen_config)
    synth_df_0, synth_df_1 = ray.get([
        actor.fit_and_generate.remote(orig_df_0, synth_count),
        actor.fit_and_generate.remote(orig_df_1, synth_count)
    ])

    feat_0 = featurize_df_ensemble(synth_df_0, MIAAttack.bins_hist_features, histogram_domain)
    feat_1 = featurize_df_ensemble(synth_df_1, MIAAttack.bins_hist_features, histogram_domain)

    return feat_0, feat_1

class MIAAttack:
    bins_hist_features = 5

    def __init__(self, ref, synth_count, training_iterations, gen_config, user):
        self.ref = load_df(ref)
        self.synth_count = synth_count
        self.training_iterations = training_iterations
        self.gen_config = gen_config
        self.user = load_df(user)

    async def gen_training_samples(self):
        histogram_domain = get_histogram_domain(self.ref, MIAAttack.bins_hist_features)

        futures = [
            gen_training_sample.remote(
                ref=self.ref,
                histogram_domain=histogram_domain,
                synth_count=self.synth_count,
                user=self.user,
                gen_config=self.gen_config,
                _random_seed_offset=i
            )
            for i in range(self.training_iterations)
        ]
        # features_0, features_1 = await ray.get(*futures)  # BUG: need to pivot the list of futures
        features = await asyncio.gather(*futures)
        features_0, features_1 = zip(*features)

        X = np.vstack([np.vstack(features_0), np.vstack(features_1)])
        y = np.concatenate([[0] * self.training_iterations, [1] * self.training_iterations])
        return X, y, histogram_domain

    async def attack(self, synth, classifier):
        import importlib

        clf_pkg, clf_name = classifier['name'].rsplit(".", 1)
        clf_mod = importlib.import_module(clf_pkg, __package__)
        clf = getattr(clf_mod, clf_name)(**classifier.get("params", {}))

        X, y, histogram_domain = await self.gen_training_samples()
        clf.fit(X, y)

        synth_df = load_df(synth)
        X_test = featurize_df_ensemble(synth_df, MIAAttack.bins_hist_features, histogram_domain).reshape(1, -1)
        return clf.predict(X_test)[0], clf.predict_proba(X_test)[0, 1]
