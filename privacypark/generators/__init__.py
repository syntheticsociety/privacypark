import logging
import os

import pandas as pd
import ray

from tqdm import tqdm

from privacypark.generators.base import Provider
from privacypark.utils import to_iterator


log = logging.getLogger(__name__)


def generate(model, count, orig_df, model_params=None, fit_params=None, gen_params=None):
    model = Provider.get_model(model, **(model_params or {}))
    model.fit(orig_df, **(fit_params or {}))
    synth_df = model.generate(count, **(gen_params or {}))
    return synth_df


@ray.remote(num_cpus=1)
def rep_generate(
    model,
    count,
    orig_df: pd.DataFrame,
    output,
    model_params=None,
    fit_params=None,
    gen_params=None,
):
    synth_df = generate(model, count, orig_df, model_params, fit_params, gen_params)
    synth_df.to_csv(output, index=False)


def run_each(
    model,
    count,
    sample_df_path,
    synth_df_path,
    reps,
    desc=None,
    model_params=None,
    fit_params=None,
    gen_params=None,
):
    futures = []
    for i in range(reps):
        # Load the original data into the Ray object store
        sample_df_rep_path = sample_df_path.format(rep=i)
        sample_df_rep = pd.read_csv(sample_df_rep_path)
        sample_df_rep = ray.put(sample_df_rep)

        # Format output path and ensure parent folder exists
        synth_df_rep_path = synth_df_path.format(rep=i)
        if os.path.exists(synth_df_rep_path):
            continue
        os.makedirs(os.path.dirname(synth_df_rep_path), exist_ok=True)

        futures.append(
            rep_generate.remote(
                model, count, sample_df_rep, synth_df_rep_path, model_params, fit_params, gen_params
            )
        )

    if len(futures) == 0:
        log.info("Skipping synthetic data generation")
        return

    # Use tqdm to display progress
    for _ in tqdm(to_iterator(futures), total=reps, desc=(desc or "Generate")):
        pass


def run(cfg):
    sample_path = cfg.privacy.attribute_inference.prepare.orig_sample_path
    synth_path = cfg.privacy.attribute_inference.generators.synth_sample_path

    for name, generator in cfg.generators.items():
        run_each(
            generator.model,
            cfg.privacy.attribute_inference.synth_count,
            sample_path,
            synth_path,
            cfg.privacy.attribute_inference.reps,
            f"privacy.attribute_inference: Generate synthetic dataset ({name})",
            generator.get("model_params"),
            generator.get("fit_params"),
            generator.get("gen_params"),
        )
