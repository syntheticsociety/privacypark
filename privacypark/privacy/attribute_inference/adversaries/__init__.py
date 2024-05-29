import importlib
import json
import logging
import os

import pandas as pd
import ray

from privacypark.utils import to_iterator
from tqdm import tqdm


log = logging.getLogger(__name__)


def get_adversary(adversary):
    if adversary not in ("recon", "infer", "dcr"):
        raise KeyError(f"Adversary not found: {adversary}")

    module = importlib.import_module(f".{adversary}", package=__package__)
    return module.attack


@ray.remote
def rep_attack(
    adversary,
    orig_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    bit_score_path: str,
    user_id,
    secret_attr,
    *,
    params=None,
):
    attack_fn = get_adversary(adversary)
    bit, score = attack_fn(orig_df, synth_df, user_id, secret_attr, **(params or {}))

    user_secret = int(orig_df.iloc[user_id, :][secret_attr])
    result = {"user": user_id, "secret": user_secret, "bit": bit, "score": score}

    # Create parent directory if it does not exist and save result
    os.makedirs(os.path.dirname(bit_score_path), exist_ok=True)
    with open(bit_score_path, "w") as f:
        json.dump(result, f)
    return result


def run_each(adversary, cfg, desc=None, params=None):
    # Parse configuration
    secret_attr = cfg.dataset.secret_attr
    cfg_ai = cfg.privacy.attribute_inference
    reps = cfg_ai.reps
    orig_sample_path = cfg_ai.prepare.orig_sample_path
    synth_sample_path = cfg_ai.generators.synth_sample_path
    user_path = cfg_ai.prepare.user_path
    bit_score_path = cfg_ai.adversaries.bit_score_path
    results_path = cfg_ai.adversaries.results_path

    futures = []
    for i in range(reps):
        # Skip if the bit score already exists
        bit_score_path_rep_model = bit_score_path.format(rep=i, model=adversary)
        if os.path.exists(bit_score_path_rep_model):
            continue

        # Load the original data into the Ray object store
        orig_sample_rep = pd.read_csv(orig_sample_path.format(rep=i))
        orig_sample_rep = ray.put(orig_sample_rep)

        # Load the synthetic data into the Ray object store
        synth_sample_rep = pd.read_csv(synth_sample_path.format(rep=i))
        synth_sample_rep = ray.put(synth_sample_rep)

        # Get the user id
        with open(user_path.format(rep=i)) as userfile:
            user_id = int(userfile.read())

        params_rep = {
            key: val.format(rep=i) if isinstance(val, str) else val
            for key, val in (params or {}).items()
        }

        futures.append(
            rep_attack.remote(
                adversary,
                orig_sample_rep,
                synth_sample_rep,
                bit_score_path_rep_model,
                user_id,
                secret_attr,
                params=params_rep,
            )
        )

    # Use tqdm to display progress
    if not futures:
        log.info(f"Skipping {adversary} attack")
        return

    results = list(tqdm(to_iterator(futures), total=reps, desc=(desc or "Attack")))

    # Save the results
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    df_bits_scores = pd.DataFrame(results, columns=["user", "secret", "bit", "score"])
    df_bits_scores.to_csv(results_path.format(model=adversary), index=False)


def run(cfg):
    for name in cfg.generators:
        for model in cfg.privacy.attribute_inference.adversaries.models:
            tqdm_desc = f"privacy.attribute_inference: Attack ({name}, {model.model})"
            run_each(model.model, cfg, tqdm_desc, model.get("params"))
