from pathlib import Path

from privacypark import generators
from privacypark import utils

from . import attack
from . import prepare


def run(cfg):
    modcfg = cfg.privacy.membership_inference
    output_path = Path(modcfg.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    prepare.run(
        cfg.dataset.filename,
        modcfg.orig_count,
        modcfg.ref_count,
        output_path,
        modcfg.reps,
        "privacy.membership_inference: Prepare dataset for experiments",
        modcfg.get("disjoint_ref"),
    )

    generators.run(cfg, "membership_inference")

    rep_dir = output_path / "rep/{rep}"
    for name, generator in cfg.generators.items():
        attack.run(
            rep_dir / "ref_df.csv",
            rep_dir / f"synth_df_{name}.csv",
            modcfg.orig_count,
            modcfg.synth_count,
            modcfg.sample_count,
            generator,
            modcfg.classifier,
            rep_dir / "user.csv",
            rep_dir / f"result_{name}.json",
            modcfg.reps,
            f"privacy.membership_inference: Attack ({name})",
        )
        utils.collect_reps(
            modcfg.reps,
            rep_dir / f"result_{name}.json",
            rep_dir / "answer.txt",
            output_path / f"{name}.csv",
            _checkpoint=f"{modcfg.output_path}/{name}.csv.chk",
        )

    results_path = output_path / "results.csv"
    utils.collect_all(
        output_path / "{generator}.csv",
        results_path,
        generator=cfg.generators.keys(),
        _checkpoint=results_path.with_suffix(".chk"),
    )
