import logging

from pathlib import Path

import pandas as pd
import ray

from tqdm import tqdm

from privacypark.generators.base import Provider
from privacypark.utils import checkpoint
from privacypark.utils import deterministic
from privacypark.utils import to_iterator


log = logging.getLogger(__name__)


def generate(model, count, orig_df, model_params=None, fit_params=None, gen_params=None):
    actor = Provider.get_model(
        model, model_params=model_params, fit_params=fit_params, gen_params=gen_params
    )
    (_, synth_df) = ray.get(actor.fit_and_generate.remote(orig_df, count))
    return synth_df


@ray.remote(num_cpus=1)
@checkpoint
@deterministic
def rep_generate(
    model,
    count,
    orig_df: pd.DataFrame,
    output,
    model_params=None,
    fit_params=None,
    gen_params=None
):
    synth_df = generate(model, count, orig_df, model_params, fit_params, gen_params)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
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
    runtime_env=None,
):
    futures = []
    for i in range(reps):
        # Load the original data into the Ray object store
        sample_df_rep_path = str(sample_df_path).format(rep=i)
        sample_df_rep = pd.read_csv(sample_df_rep_path)
        
        if count is None:
            count = len(sample_df_rep)

        sample_df_rep = ray.put(sample_df_rep)

        # Format output path and ensure parent folder exists
        synth_df_rep_path = Path(str(synth_df_path).format(rep=i))

        if synth_df_rep_path.exists():
            continue
        synth_df_rep_path.parent.mkdir(parents=True, exist_ok=True)

        # Use specified Ray runtime environment for the actor (if any)
        from omegaconf import DictConfig
        from omegaconf import OmegaConf

        if runtime_env:
            if isinstance(runtime_env, DictConfig):
                runtime_env = OmegaConf.to_container(runtime_env, resolve=True)

            rep_generate_fn = rep_generate.options(runtime_env=runtime_env).remote
        else:
            rep_generate_fn = rep_generate.remote

        futures.append(
            rep_generate_fn(
                model,
                count,
                sample_df_rep,
                synth_df_rep_path,
                model_params,
                fit_params,
                gen_params,
                _random_seed_offset=i,
                _checkpoint=f"{synth_df_rep_path}.chk",
            )
        )

    if len(futures) == 0:
        log.info("Skipping synthetic data generation")
        return

    # Use tqdm to display progress
    for _ in tqdm(to_iterator(futures), total=reps, desc=(desc or "Generate")):
        pass


def run(cfg, module_name):
    """
    Run synthetic data generation for the specified module, e.g.,
    privacy.attribute_inference or privacy.membership_inference.
    """
    output_path = Path(cfg.modules.get(module_name).output_path)
    sample_path = output_path / "rep={rep}/orig_df.csv"

    for name, generator in cfg.generators.items():
        synth_path = output_path / "rep={rep}" / f"model={name}" / "synth_df.csv"

        run_each(
            generator.model,
            cfg.modules.get(module_name).synth_count,
            sample_path,
            synth_path,
            cfg.modules.get(module_name).reps,
            f"privacy.{module_name}: Generate synthetic dataset ({name})",
            generator.get("model_params"),
            generator.get("fit_params"),
            generator.get("gen_params"),
            generator.get("runtime_env"),
        )
