import os

from privacypark import generators
from privacypark import utils

from . import attack
from . import prepare


def run(cfg):
    modcfg = cfg.privacy.membership_inference
    os.makedirs(modcfg.output_path, exist_ok=True)

    prepare.run(
        cfg.dataset.filename,
        modcfg.orig_count,
        modcfg.ref_count,
        modcfg.output_path,
        modcfg.reps,
        "privacy.membership_inference: Prepare dataset for experiments",
        modcfg.get("disjoint_ref"),
    )

    generators.run(cfg, "membership_inference")

    rep_dir = os.path.join(modcfg.output_path, "rep", "{rep}")
    for name, generator in cfg.generators.items():
        attack.run(
            os.path.join(rep_dir, "ref_df.csv"),
            os.path.join(rep_dir, f"synth_df_{name}.csv"),
            modcfg.orig_count,
            modcfg.synth_count,
            modcfg.sample_count,
            generator,
            modcfg.classifier,
            os.path.join(rep_dir, "user.csv"),
            os.path.join(rep_dir, f"result_{name}.json"),
            modcfg.reps,
            f"privacy.membership_inference: Attack ({name})",
        )
        utils.collect_reps(
            modcfg.reps,
            os.path.join(rep_dir, f"result_{name}.json"),
            os.path.join(rep_dir, "answer.txt"),
            os.path.join(modcfg.output_path, f"{name}.csv"),
            _checkpoint=f"{modcfg.output_path}/{name}.csv.chk",
        )

    results_path = os.path.join(modcfg.output_path, "result.csv")
    utils.collect_all(
        os.path.join(modcfg.output_path, "{generator}.csv"),
        results_path,
        generator=cfg.generators.keys(),
        _checkpoint=f"{results_path}.chk",
    )
