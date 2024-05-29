import importlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import ray

from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm

from privacypark.utils import to_iterator, checkpoint, deterministic, load_int
from privacypark.utils import collect_reps, collect_all


log = logging.getLogger(__name__)


def get_adversary(adversary):
    if adversary not in ("recon", "infer", "dcr"):
        raise KeyError(f"Adversary not found: {adversary}")

    module = importlib.import_module(f".{adversary}", package=__package__)
    return module.attack


@ray.remote
@checkpoint
@deterministic
def rep_attack(
    adversary,
    orig_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    results_path: str,
    user_id,
    secret_attr,
    params=None,
    _random_seed_offset=None,
    _checkpoint=None,
):
    attack_fn = get_adversary(adversary)
    bit, score = attack_fn(orig_df, synth_df, secret_attr, user_id, **(params or {}))

    user_secret = int(orig_df.iloc[user_id][secret_attr])
    result = {"secret": user_secret, "bit": int(bit), "score": float(score)}

    # Create parent directory if it does not exist and save result
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(result, f)
    return result


def run_each(name, adversary, use_queries, cfg, desc=None, params=None):
    params = params or {}
    if isinstance(params, DictConfig):
        params = OmegaConf.to_container(params, resolve=True)

    # Parse configuration
    secret_attr = cfg.dataset.secret_attr
    cfg_ai = cfg.privacy.attribute_inference
    reps = cfg_ai.reps
    output_path = cfg.privacy.attribute_inference.output_path

    futures = []
    for i in range(reps):
        output_path_rep = os.path.join(output_path, "rep", str(i))
        orig_sample_path = os.path.join(output_path_rep, "orig_df.csv")
        synth_sample_path = os.path.join(output_path_rep, f"synth_df_{name}.csv")
        user_path = os.path.join(output_path_rep, "user.txt")
        results_path = os.path.join(output_path_rep, f"result_{adversary}.json")
        queries_path = os.path.join(output_path_rep, "queries.npy")

        # Load the original data into the Ray object store
        orig_sample_rep = pd.read_csv(orig_sample_path)
        orig_sample_rep = ray.put(orig_sample_rep)

        # Load the synthetic data into the Ray object store
        synth_sample_rep = pd.read_csv(synth_sample_path)
        synth_sample_rep = ray.put(synth_sample_rep)

        # Get the user id
        user_id = load_int(user_path.format(rep=i))

        # Lazy load queries if they are required
        if use_queries:
            params['queries'] = np.load(queries_path, allow_pickle=True)

        checkpoint_path_rep = Path(results_path).with_suffix(".chk")
        futures.append(
            rep_attack.remote(
                adversary,
                orig_sample_rep,
                synth_sample_rep,
                results_path,
                user_id,
                secret_attr,
                params=params,
                _random_seed_offset=i,
                _checkpoint=checkpoint_path_rep,
            )
        )

    # Use tqdm to display progress
    if not futures:
        log.info(f"Skipping {adversary} attack")
    else:
        results = list(tqdm(to_iterator(futures), total=reps, desc=(desc or "Attack")))

    collect_reps(
        reps,
        os.path.join(output_path, f"rep/{{rep}}/result_{adversary}.json"),
        os.path.join(output_path, "rep/{rep}/answer.txt"),
        os.path.join(output_path, f"{name}_{adversary}.csv"),
        _checkpoint=f"{output_path}/{name}_{adversary}.csv.chk",
    )


def run(cfg):
    for name in cfg.generators:
        for attack_name, attack in cfg.privacy.attribute_inference.adversaries.items():
            tqdm_desc = f"privacy.attribute_inference: Attack ({name}, {attack_name})"
            run_each(name, attack_name, attack.get('use_queries', False), cfg, tqdm_desc, attack.get("params"))

    output_path = cfg.privacy.attribute_inference.output_path
    results_path = os.path.join(output_path, "results.csv")
    collect_all(
        os.path.join(output_path, "{generator}_{adversary}.csv"),
        results_path,
        generator=cfg.generators.keys(),
        adversary=cfg.privacy.attribute_inference.adversaries.keys(),
        _checkpoint=Path(results_path).with_suffix(".chk"),
    )
