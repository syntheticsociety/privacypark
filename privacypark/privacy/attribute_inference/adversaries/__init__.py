import json
import logging
import os

import pandas as pd
import ray

from privacypark.utils import to_iterator
from tqdm import tqdm


log = logging.getLogger(__name__)


def get_adversary(adversary):
    if adversary == "recon":
        from .recon import attack
    elif adversary == "infer":
        from .infer import attack
    elif adversary == "dcr":
        from .dcr import attack
    else:
        raise KeyError(f"Adversary not found: {adversary}")
    return attack


def attack(adversary, orig_df, synth_df, user_id, secret_attr, params=None):
    attack = get_adversary(adversary)
    return attack(orig_df, synth_df, user_id, secret_attr, **(params or {}))


@ray.remote
def rep_attack(adversary, orig_df: pd.DataFrame, synth_df: pd.DataFrame, bit_score_path: str, user_id, secret_attr, params=None):
    bit, score = attack(adversary, orig_df, synth_df, user_id, secret_attr, params)

    user_secret = int(orig_df.iloc[user_id, :][secret_attr])
    d = {"user": user_id, "secret": user_secret, "bit": bit, "score": score}

    with open(bit_score_path, "w") as f:
        json.dump(d, f)

    return d


def run_each(
        adversary, cfg, desc=None, params=None):
    # Parse configuration
    secret_attr = cfg.dataset.secret_attr
    reps = cfg.privacy.attribute_inference.reps
    orig_sample_path = cfg.privacy.attribute_inference.prepare.orig_sample_path
    synth_sample_path = cfg.privacy.attribute_inference.generators.synth_sample_path
    user_path = cfg.privacy.attribute_inference.prepare.user_path
    bit_score_path = cfg.privacy.attribute_inference.adversaries.bit_score_path
    results_path = cfg.privacy.attribute_inference.adversaries.results_path

    futures = []
    for i in range(reps):
        # Skip if the bit score already exists
        bit_score_path_rep_model = bit_score_path.format(rep=i, model=adversary)
        if os.path.exists(bit_score_path_rep_model):
            continue
        # Otherwise, create the parent folder
        os.makedirs(os.path.dirname(bit_score_path_rep_model), exist_ok=True)

        # Load the original data into the Ray object store
        orig_sample_rep = pd.read_csv(orig_sample_path.format(rep=i))
        orig_sample_rep = ray.put(orig_sample_rep)

        # Load the synthetic data into the Ray object store
        synth_sample_rep = pd.read_csv(synth_sample_path.format(rep=i))
        synth_sample_rep = ray.put(synth_sample_rep)

        # Get the user id
        with open(user_path.format(rep=i)) as userfile:
            user_id = int(userfile.read())

        params_rep = params and {
            key: val.format(rep=i) if isinstance(val, str) else val
            for (key, val) in params.items()}

        futures.append(rep_attack.remote(adversary, orig_sample_rep, synth_sample_rep, bit_score_path_rep_model, user_id,
            secret_attr, params_rep))

    # Use tqdm to display progress
    if len(futures) == 0:
        log.info(f"Skipping {adversary} attack")
        return
    
    ds = list(tqdm(to_iterator(futures), total=reps, desc=(desc or "Attack")))

    # Save the results
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    df_bits_scores = pd.DataFrame(ds, columns=["user", "secret", "bit", "score"])
    df_bits_scores.to_csv(results_path.format(model=adversary), index=False)


def run(cfg):
    for name in cfg.generators:
        for model in cfg.privacy.attribute_inference.adversaries.models:
            run_each(
                model.model,
                cfg,
                f"privacy.attribute_inference: Attack ({name}, {model.model})",
                model.get("params"))