import logging
import os

import numpy
import pandas as pd
import ray

from privacypark.utils import to_iterator
from tqdm import tqdm


log = logging.getLogger(__name__)


def randomize_secret_bit(df: pd.DataFrame, secret_attr: str, inplace=False):
    quasi_id = df.columns.drop(secret_attr)
    unambiguous = df.drop_duplicates(subset=quasi_id, keep=False)
    if len(unambiguous):
        new_df = df
        if not inplace:
            new_df = df.copy(deep=True)
        user = numpy.random.choice(unambiguous.index)
        new_df.loc[user, secret_attr] = numpy.random.randint(2)
        return df, user
    # Failure: no user has unique quasi-id
    return None


def prepare(orig_df: pd.DataFrame, secret_attr, count):
    if count != -1:
        sample = orig_df.sample(count, ignore_index=True)
    return randomize_secret_bit(sample, secret_attr, inplace=True)


@ray.remote
def rep_prepare(orig_df, secret_attr, count, output_df, output_user):

    df, user = prepare(orig_df, secret_attr, count)

    # Make sure parent folders exist
    os.makedirs(os.path.dirname(output_df), exist_ok=True)
    os.makedirs(os.path.dirname(output_user), exist_ok=True)

    df.to_csv(output_df, index=False)
    with open(output_user, "w", encoding="utf-8") as userfile:
        userfile.write(str(user))


def run(cfg: str):
    # Parse configuration
    orig_df_path = cfg.dataset.filename
    secret_attr = cfg.dataset.secret_attr
    count = cfg.privacy.attribute_inference.orig_count
    reps = cfg.privacy.attribute_inference.reps
    orig_sample_path = cfg.privacy.attribute_inference.prepare.orig_sample_path
    user_path = cfg.privacy.attribute_inference.prepare.user_path
    
    # Load the original data into the Ray object store
    orig_df = pd.read_csv(orig_df_path)
    orig_df = ray.put(orig_df)

    futures = []
    for i in range(reps):
        orig_sample_path_rep = orig_sample_path.format(rep=i)
        user_path_rep = user_path.format(rep=i)
        if os.path.exists(orig_sample_path_rep) and os.path.exists(user_path_rep):
            continue
        
        futures.append(rep_prepare.remote(
            orig_df, secret_attr, count,
            orig_sample_path_rep,
            user_path_rep
        ))

    # Use tqdm to display progress
    if len(futures) == 0:
        log.info("Skipping preparation for attribute inference experiments")
        return

    # Use tqdm to display progress
    tqdm_desc = "privacy.attribute_inference: Prepare dataset for experiments"
    for _ in tqdm(to_iterator(futures), total=reps, desc=tqdm_desc):
        pass
