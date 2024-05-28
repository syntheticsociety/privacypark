from . import prepare
from . import attack
from ... import generators
from ... import utils

import os


def run(workdir, executor, modcfg, cfg):
    output_dir = f"{workdir}/output"
    os.makedirs(output_dir, exist_ok=True)
    prepare.run(
        cfg.dataset.filename,
        modcfg.orig_count,
        modcfg.ref_count,
        workdir,
        modcfg.reps,
        executor,
        "privacy.membership_inference: Prepare dataset for experiments",
        modcfg.get("disjoint_ref"),
    )
    rep_dir = f"{workdir}/{{rep}}"
    for name, generator in cfg.generators.items():
        generators.run(
            generator.model,
            modcfg.synth_count,
            f"{rep_dir}/orig_df.csv",
            f"{rep_dir}/synth_df_{name}.csv",
            modcfg.reps,
            executor,
            f"privacy.membership_inference: Generate synthetic dataset ({name})",
            generator.get("model_params"),
            generator.get("fit_params"),
            generator.get("gen_params"),
        )
    for name, generator in cfg.generators.items():
        attack.run(
            f"{rep_dir}/ref_df.csv",
            f"{rep_dir}/synth_df_{name}.csv",
            modcfg.orig_count,
            modcfg.synth_count,
            modcfg.sample_count,
            generator,
            modcfg.classifier,
            f"{rep_dir}/user.csv",
            f"{rep_dir}/result_{name}.csv",
            modcfg.reps,
            executor,
            f"privacy.membership_inference: Attack ({name})",
        )
        utils.collect_reps(
            modcfg.reps,
            f"{rep_dir}/result_{name}.csv",
            f"{rep_dir}/answer.txt",
            f"{output_dir}/{name}.csv",
            _checkpoint=f"{output_dir}/{name}.csv.chk",
        )
    utils.collect_all(
        f"{output_dir}/{{generator}}.csv",
        modcfg.output,
        generator=cfg.generators.keys(),
        _checkpoint=f"{modcfg.output}.chk",
    )
