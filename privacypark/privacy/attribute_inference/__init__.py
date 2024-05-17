from . import prepare
from . import queries
from . import adversaries
from ... import generators


def run(workdir, executor, modcfg, cfg):
    prepare.run(
        cfg.dataset.filename,
        cfg.dataset.secret_attr,
        modcfg.orig_count,
        workdir,
        modcfg.reps,
        executor,
        "privacy.attribute_inference: Prepare dataset for experiments")
    queries.run(
        modcfg.queries.k,
        modcfg.queries.count,
        cfg.dataset.filename,
        modcfg.queries.output,
        cfg.dataset.get("secret_attr"),
        cfg.dataset.get("secret_val"))
    rep_dir = f"{workdir}/{{rep}}"
    for (name, generator) in cfg.generators.items():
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
            generator.get("gen_params"))
    for name in cfg.generators.keys():
        for (advname, adversary) in modcfg.adversaries.items():
            adversaries.run(
                adversary.adversary,
                f"{rep_dir}/orig_df.csv",
                f"{rep_dir}/synth_df_{name}.csv",
                cfg.dataset.secret_attr,
                f"{rep_dir}/result_{name}_{advname}",
                modcfg.reps,
                executor,
                f"privacy.attribute_inference: Attack ({name}, {advname})",
                adversary.get("params"))
