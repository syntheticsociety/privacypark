import logging

from pathlib import Path

import ray

from tqdm import tqdm

from privacypark import utils


log = logging.getLogger(__name__)
    


@ray.remote
@utils.checkpoint
@utils.deterministic
def rep(
    original_df,
    symlink_original,
    sample_count,
    sample_df_path,
):
    if symlink_original and sample_count is not None:
        raise ValueError("Cannot create symlink and sample the dataset at the same time")
    if symlink_original:
        log.info(f"Creating symlink from {original_df} to {sample_df_path}")
        Path(sample_df_path).symlink_to(Path(original_df).resolve())

    else:
        df = utils.load_df(original_df)

        if sample_count is None:
            sample_count = len(df)
            original_df = df
        elif sample_count > len(df):
            raise ValueError(f"Impossible to sample {sample_count}) records from an original dataset of {len(original_df)} records")
        else:
            original_df = df.sample(n=sample_count, replace=False)

        original_df.to_csv(sample_df_path, index=False)
    

def run(cfg):
    output_path = Path(cfg.modules.evaluation.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    orig_df = cfg.dataset.filename
    symlink_orig = cfg.modules.evaluation.symlink_orig
    orig_count = cfg.modules.evaluation.orig_count
    reps = cfg.modules.evaluation.reps

    futures = []
    for i in range(reps):
        output_dir_rep = Path(output_path) / f"rep={i}"
        output_dir_rep.mkdir(parents=True, exist_ok=True)

        futures.append(
            rep.remote(
                orig_df,
                symlink_orig,
                orig_count,
                f"{output_dir_rep}/orig_df.csv",
                _random_seed_offset=i,
                _checkpoint=f"{output_dir_rep}/prepare.chk",
            )
        )

    # Use tqdm to display progress
    if len(futures) == 0:
        log.info("Skipping preparation for evaluation")
        return

    # Use tqdm to display progress
    tqdm_desc = "evaluation: Prepare dataset for experiments"
    for _ in tqdm(utils.to_iterator(futures), total=reps, desc=tqdm_desc):
        pass
