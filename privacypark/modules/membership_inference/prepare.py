import logging
from pathlib import Path

import numpy as np
import ray
from tqdm import tqdm

from privacypark import utils


log = logging.getLogger(__name__)


def randomize_record(orig_df, sample_df, ref):
    # Flip coin to decide whether to include a record from the sample or from the remaining
    # records in the whole dataset
    include = np.random.rand() > .5
    candidates = sample_df.index if include else orig_df.index.difference(sample_df.index)

    # Randomly select a canary user from all candidates excluding the separate reference (validation) set
    user = np.random.choice(candidates.difference(ref.index))

    # Reset indexes to ensure no leakage between datasets
    return (
        sample_df.reset_index(drop=True),  # sample dataset
        ref.reset_index(drop=True),  # reference validation dataset (excluding sample and canary user)
        orig_df.loc[[user]],  # user row which may or may not be in the sample dataset…
        include,  # … and ground truth
    )

def prepare(orig_df, count, ref_count, disjoint_ref=False):
    if disjoint_ref:
        samples = orig_df.sample(count + ref_count)
        sample = samples.head(count)
        ref = samples.tail(ref_count)
    else:
        sample = orig_df.sample(count)
        ref = orig_df.sample(ref_count)

    return randomize_record(orig_df, sample, ref)


@ray.remote
@utils.checkpoint
@utils.deterministic
def rep(
    orig_df,
    count,
    ref_count,
    output_df,
    output_ref,
    output_user,
    output_ans,
    disjoint_ref=False
):
    df, ref, user, user_included = prepare(utils.load_df(orig_df), count, ref_count, disjoint_ref)
    df.to_csv(output_df, index=False)
    ref.to_csv(output_ref, index=False)
    user.to_csv(output_user, index=False)
    utils.save_int(output_ans, user_included)


def run(cfg):
    output_path = Path(cfg.modules.membership_inference.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    orig_df = cfg.dataset.filename
    count = cfg.modules.membership_inference.orig_count
    ref_count = cfg.modules.membership_inference.ref_count
    reps = cfg.modules.membership_inference.reps
    disjoint_ref = cfg.modules.membership_inference.get("disjoint_ref")

    futures = []
    for i in range(reps):
        output_dir_rep = Path(output_path) / f"rep={i}"
        output_dir_rep.mkdir(parents=True, exist_ok=True)

        futures.append(
            rep.remote(
                orig_df,
                count,
                ref_count,
                f"{output_dir_rep}/orig_df.csv",
                f"{output_dir_rep}/ref_df.csv",
                f"{output_dir_rep}/user.csv",
                f"{output_dir_rep}/answer.txt",
                disjoint_ref,
                _random_seed_offset=i,
                _checkpoint=f"{output_dir_rep}/prepare.chk",
            )
        )

    # Use tqdm to display progress
    if len(futures) == 0:
        log.info("Skipping preparation for membership inference experiments")
        return

    # Use tqdm to display progress
    tqdm_desc = "privacy.attribute_inference: Prepare dataset for experiments"
    for _ in tqdm(utils.to_iterator(futures), total=reps, desc=tqdm_desc):
        pass
