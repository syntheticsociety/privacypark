import asyncio
import json
import logging
from pathlib import Path

import ray
from omegaconf import OmegaConf
from tqdm.asyncio import tqdm, trange

from privacypark.generators import GeneratorFlow, generator_config_from_omegaconf
from privacypark.generators.provider import Provider
from privacypark.utils import checkpoint, collect_all, deterministic, load_df, load_int, save_int

from .attack import MIAAttack
from .estimate_eps import PrivacyEstimatorFlow
from .prepare import prepare


log = logging.getLogger(__name__)


class MIAFlow:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reps = cfg.modules.membership_inference.reps
        self.output_path = Path(cfg.modules.membership_inference.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        self.classifier = OmegaConf.to_container(cfg.modules.membership_inference.classifier, resolve=True)

        self.synth_count = cfg.modules.membership_inference.synth_count
        self.training_iterations = cfg.modules.membership_inference.training_iterations

    # Prepare dataset for experiments

    @checkpoint(track="output_path")
    @deterministic
    def rep_prepare(self, output_path):
        orig_df = self.cfg.dataset.filename
        count = self.cfg.modules.membership_inference.orig_count
        ref_count = self.cfg.modules.membership_inference.ref_count
        disjoint_ref = self.cfg.modules.membership_inference.get("disjoint_ref", False)

        df, ref, user, user_included = prepare(load_df(orig_df), count, ref_count, disjoint_ref)
        df.to_csv(output_path / "orig_df.csv", index=False)
        ref.to_csv(output_path / "ref_df.csv", index=False)
        user.to_csv(output_path / "user.csv", index=False)
        save_int(output_path / "answer.txt", user_included)

    def run_prepare(self):
        tqdm_desc = "privacy.attribute_inference: Prepare dataset for experiments"
        for i in trange(self.reps, desc=tqdm_desc):
            output_dir_rep = self.output_path / f"rep={i}"
            output_dir_rep.mkdir(parents=True, exist_ok=True)
            self.rep_prepare(output_dir_rep, _random_seed_offset=i)

    # Run membership inference attacks

    @checkpoint(track="output")
    async def rep_attack(
        self,
        ref,
        ans,
        synth,
        gen_actor_handle,
        user,
        output,
    ):
        mia_attack = MIAAttack(ref, self.synth_count, self.training_iterations, gen_actor_handle, user)
        bit, score = await mia_attack.attack(synth, self.classifier)

        ans = load_int(ans)
        result = {"secret": ans, "bit": int(bit), "score": float(score)}
        
        with open(output, "w") as f:
            json.dump(result, f)


    async def run_each_attack(self, name, generator):
        gen_config = generator_config_from_omegaconf(name, generator)
        gen_actor_handle = Provider.get_model_from_config(gen_config)

        futures = []
        for i in range(self.reps):
            rep_dir = self.output_path / f"rep={i}"
            Path(rep_dir).mkdir(parents=True, exist_ok=True)

            output_rep = rep_dir / f"model={name}/result.json"
            output_rep.parent.mkdir(exist_ok=True)

            futures.append(
                self.rep_attack(
                    ref=rep_dir / "ref_df.csv",
                    ans=rep_dir / "answer.txt",
                    synth=rep_dir / f"model={name}/synth_df.csv",
                    gen_actor_handle=gen_actor_handle,
                    user=rep_dir / "user.csv",
                    output=output_rep,
                )
            )

        tqdm_desc = f"privacy.membership_inference: Attack ({name})"
        await tqdm.gather(*futures, total=self.reps, desc=tqdm_desc)


    def run_attack(self):
        asyncio.run(GeneratorFlow(self.cfg).run("membership_inference"))  # TODO: is that actually needed?

        for name, generator in self.cfg.generators.items():
            asyncio.run(self.run_each_attack(name, generator))

        results_path = self.output_path / "results.csv"

        collect_all(
            self.output_path / "rep={rep}/model={model}/result.json",
            results_path,
            keys={"rep": range(self.reps),
                "model": self.cfg.generators.keys()}
        )

    def run(self):
        self.run_prepare()
        self.run_attack()


def run(cfg):
    MIAFlow(cfg).run()

    OmegaConf.resolve(cfg)
    pem = PrivacyEstimatorFlow.remote(cfg)
    ray.get(pem.run.remote())
