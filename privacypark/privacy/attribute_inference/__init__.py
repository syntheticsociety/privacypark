from . import prepare
from . import queries
from . import adversaries
from ... import generators
from ... import utils

import os
import pandas


def run(workdir, executor, modcfg, cfg):
    output_dir = f"{workdir}/output"
    os.makedirs(output_dir, exist_ok=True)
    prepare.run(
        cfg.dataset.filename,
        cfg.dataset.secret_attr,
        modcfg.orig_count,
        workdir,
        modcfg.reps,
        executor,
        "privacy.attribute_inference: Prepare dataset for experiments",
    )
    for spec in modcfg.get("queries", []):
        queries.run(
            spec.k,
            spec.count,
            cfg.dataset.filename,
            spec.output,
            cfg.dataset.get("secret_attr"),
            cfg.dataset.get("secret_val"),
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
            f"privacy.attribute_inference: Generate synthetic dataset ({name})",
            generator.get("model_params"),
            generator.get("fit_params"),
            generator.get("gen_params"),
        )
    for name in cfg.generators.keys():
        for advname, adversary in modcfg.adversaries.items():
            adversaries.run(
                adversary.adversary,
                f"{rep_dir}/orig_df.csv",
                f"{rep_dir}/synth_df_{name}.csv",
                cfg.dataset.secret_attr,
                f"{rep_dir}/user.csv",
                f"{rep_dir}/result_{name}_{advname}.csv",
                modcfg.reps,
                executor,
                f"privacy.attribute_inference: Attack ({name}, {advname})",
                adversary.get("params"),
            )
            utils.collect_reps(
                modcfg.reps,
                f"{rep_dir}/result_{name}_{advname}.csv",
                f"{rep_dir}/answer.txt",
                f"{output_dir}/{name}_{advname}.csv",
                _checkpoint=f"{output_dir}/{name}_{advname}.csv.chk",
            )
    utils.collect_all(
        f"{output_dir}/{{generator}}_{{adversary}}.csv",
        modcfg.output,
        generator=cfg.generators.keys(),
        adversary=modcfg.adversaries.keys(),
        _checkpoint=f"{modcfg.output}.chk",
    )
