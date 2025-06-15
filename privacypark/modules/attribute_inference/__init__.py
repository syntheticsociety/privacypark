import asyncio
import logging

from pathlib import Path

import numpy as np
import pandas as pd
import ray

from tqdm import tqdm

from .prepare import randomize_secret_bit
from .queries import generate_queries
from privacypark.generators import GeneratorFlow
from privacypark.modules.attribute_inference import adversaries
from privacypark.modules.base.module import AbstractModule
from privacypark.utils import checkpoint, deterministic, save_int


log = logging.getLogger(__name__)


class AIAFlow(AbstractModule):
    def __init__(self, name, cfg, ui):
        super().__init__(name, cfg, ui)

        # Parse configuration
        self.orig_df_path = cfg.dataset.filename
        self.secret_attr = cfg.dataset.secret_attr
        self.count = self.cfg_aia.orig_count
        self.reps = self.cfg_aia.reps
        self.output_path = Path(self.cfg_aia.output_path)
        self.secret_attr = self.cfg.dataset.secret_attr

    @property
    def cfg_aia(self):
        if self.cfg.modules.attribute_inference is None:
            raise ValueError("Membership Inference configuration is not set")
        return self.cfg.modules.attribute_inference

    @checkpoint(absolute_path="{output_folder_path}")
    @deterministic
    def rep_prepare(
        self,
        orig_df,
        output_folder_path,
    ):
        sample_path = output_folder_path / "orig_df.csv"
        user_path = output_folder_path / "user.txt"
        answer_path = output_folder_path / "answer.txt"

        sample = orig_df.sample(self.count, ignore_index=True)

        if self.secret_attr is None:
            raise ValueError("Secret attribute is not set")
        df, user_id, ans = randomize_secret_bit(sample, self.secret_attr, inplace=True)

        df.to_csv(sample_path, index=False)
        save_int(user_path, user_id)
        save_int(answer_path, ans)

    @checkpoint(absolute_path="{output_path_rep}")
    @deterministic
    def rep_queries(self, output_path_rep: Path, k: int, count: int, secret_attr: None | str):
        sample_path = output_path_rep / "orig_df.csv"
        queries_path = output_path_rep / "queries.npy"

        queries = ray.get(generate_queries.remote(sample_path, k, count, secret_attr))
        np.save(queries_path, queries)

    def run_queries(self):
        # Parse configuration
        k = self.cfg_aia.queries.k
        nb_of_queries = self.cfg_aia.queries.count

        # Generate queries for all reps
        tqdm_desc = "privacy.attribute_inference: generate queries for 'recon' adversary"
        for i in tqdm(range(self.reps), tqdm_desc):
            output_path_rep = self.output_path / f"rep={i}"
            self.rep_queries(output_path_rep, k, nb_of_queries, self.secret_attr)

    def run_prepare(self):
        orig_df = pd.read_csv(self.orig_df_path)

        # Run prepare step
        tqdm_desc = "privacy.attribute_inference: Prepare dataset for experiments"
        for i in tqdm(range(self.reps), desc=tqdm_desc):
            output_path_rep = self.output_path / f"rep={i}"
            output_path_rep.mkdir(parents=True, exist_ok=True)
            self.rep_prepare(orig_df, output_path_rep, _random_seed_offset=i)

    def run(self):
        self.run_prepare()
        self.run_queries()
        asyncio.run(GeneratorFlow(self.name, self.cfg, self.ui).run())
        adversaries.run(self.cfg)


def run(cfg, ui):
    flow = AIAFlow("attribute_inference", cfg, ui)
    flow.run()
