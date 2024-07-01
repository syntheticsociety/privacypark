import asyncio
import logging

import numpy as np
import pandas as pd

from privacypark import utils
from privacypark.modules.membership_inference.utils import (
    featurize_df_ensemble,
    get_histogram_domain,
)


log = logging.getLogger(__name__)


class MIAAttack:
    bins_hist_features = 5

    def __init__(self, ref, synth_count, training_iterations, gen_actor_handle, user):
        self.ref = utils.load_df(ref)
        self.synth_count = synth_count
        self.training_iterations = training_iterations
        self.gen_actor_handle = gen_actor_handle
        self.user = utils.load_df(user)

    async def _gen(self, data):
        return asyncio.wrap_future(self.gen_actor_handle.fit_and_generate.remote(data, self.synth_count).future())

    @utils.deterministic
    async def gen_training_sample(self):
        orig_df = self.ref.sample(self.synth_count - 1, replace=True)
        self.histogram_domain = get_histogram_domain(orig_df, MIAAttack.bins_hist_features)

        orig_df_0 = pd.concat([orig_df, self.ref.sample(1)], ignore_index=True)
        orig_df_1 = pd.concat([orig_df, self.user], ignore_index=True)

        synth_df_0, synth_df_1 = await asyncio.gather(self._gen(orig_df_0), self._gen(orig_df_1))

        feat_0 = featurize_df_ensemble(await synth_df_0, MIAAttack.bins_hist_features, self.histogram_domain)
        feat_1 = featurize_df_ensemble(await synth_df_1, MIAAttack.bins_hist_features, self.histogram_domain)

        return feat_0, feat_1

    async def gen_training_samples(self):
        futures = await asyncio.gather(*[self.gen_training_sample(_random_seed_offset=i) for i in range(self.training_iterations)])

        features_0, features_1 = zip(*futures)
        X = np.vstack([np.vstack(features_0), np.vstack(features_1)])  # noqa: N806
        y = np.concatenate([[0] * self.training_iterations, [1] * self.training_iterations])
        return X, y

    async def attack(self, synth, classifier):
        import importlib

        clf_pkg, clf_name = classifier['name'].rsplit(".", 1)
        clf_mod = importlib.import_module(clf_pkg, __package__)
        clf = getattr(clf_mod, clf_name)(**classifier.get("params", {}))

        X, y = await self.gen_training_samples()
        clf.fit(X, y)

        synth_df = utils.load_df(synth)
        X_test = featurize_df_ensemble(synth_df, MIAAttack.bins_hist_features, self.histogram_domain).reshape(1, -1)
        return clf.predict(X_test)[0], clf.predict_proba(X_test)[0, 1]
