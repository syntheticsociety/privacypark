import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ray

from privacypark.utils import to_iterator, checkpoint, deterministic, save_int
from tqdm import tqdm


log = logging.getLogger(__name__)


def randomize_secret_bit(df: pd.DataFrame, secret_attr: str, inplace=False):
    quasi_id = df.columns.drop(secret_attr)
    unambiguous = df.drop_duplicates(subset=quasi_id, keep=False)
    if len(unambiguous):
        new_df = df.copy(deep=True) if inplace else df
        user = np.random.choice(unambiguous.index)
        secret = np.random.randint(2)
        new_df.loc[user, secret_attr] = secret
        return new_df, user, secret
    raise KeyError("No user has unique quasi-id")


def prepare(orig_df: pd.DataFrame, secret_attr, count):
    if count != -1:
        sample = orig_df.sample(count, ignore_index=True)
    return randomize_secret_bit(sample, secret_attr, inplace=True)


@ray.remote
@checkpoint
@deterministic
def rep_prepare(
    orig_df,
    secret_attr,
    count,
    output_df,
    output_user,
    output_ans,
    _random_seed_offset=None,
    _checkpoint=None,
):
    df, user_id, ans = prepare(orig_df, secret_attr, count)

    # Make sure parent folders exist
    Path(output_df).parent.mkdir(parents=True, exist_ok=True)
    Path(output_user).parent.mkdir(parents=True, exist_ok=True)
    Path(output_ans).parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_df, index=False)
    save_int(output_user, user_id)
    save_int(output_ans, ans)


def run(cfg: str):
    # Parse configuration
    orig_df_path = cfg.dataset.filename
    secret_attr = cfg.dataset.secret_attr
    count = cfg.privacy.attribute_inference.orig_count
    reps = cfg.privacy.attribute_inference.reps
    output_path = Path(cfg.privacy.attribute_inference.output_path)

    # Load the original data into the Ray object store
    orig_df = pd.read_csv(orig_df_path)
    orig_df = ray.put(orig_df)

    futures = []
    for i in range(reps):
        output_path_rep = output_path / f"rep/{i}"
        output_path_rep.mkdir(parents=True, exist_ok=True)

        sample_path_rep = output_path_rep / "orig_df.csv"
        user_path_rep = output_path_rep / "user.txt"
        answer_path_rep = output_path_rep / "answer.txt"
        checkpoint_path_rep = output_path_rep / "prepare.chk"

        futures.append(
            rep_prepare.remote(
                orig_df,
                secret_attr,
                count,
                sample_path_rep,
                user_path_rep,
                answer_path_rep,
                _random_seed_offset=i,
                _checkpoint=checkpoint_path_rep,
            )
        )

    # Use tqdm to display progress
    if len(futures) == 0:
        log.info("Skipping preparation for attribute inference experiments")
        return

    # Use tqdm to display progress
    tqdm_desc = "privacy.attribute_inference: Prepare dataset for experiments"
    for _ in tqdm(to_iterator(futures), total=reps, desc=tqdm_desc):
        pass
