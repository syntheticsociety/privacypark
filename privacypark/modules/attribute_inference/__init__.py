import asyncio
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from privacypark.generators import GeneratorFlow
from privacypark.modules.attribute_inference import adversaries
from privacypark.utils import checkpoint, deterministic, save_int

from .prepare import randomize_secret_bit
from .queries import generate_queries


log = logging.getLogger(__name__)



class AIAFlow:
    def __init__(self, cfg):
        self.cfg = cfg

        # Parse configuration
        self.orig_df_path = cfg.dataset.filename
        self.secret_attr = cfg.dataset.secret_attr
        self.count = cfg.modules.attribute_inference.orig_count
        self.reps = cfg.modules.attribute_inference.reps
        self.output_path = Path(cfg.modules.attribute_inference.output_path)
        self.secret_attr = self.cfg.dataset.get("secret_attr")

    @checkpoint(track="output_folder_path")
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
        df, user_id, ans = randomize_secret_bit(sample, self.secret_attr, inplace=True)

        df.to_csv(sample_path, index=False)
        save_int(user_path, user_id)
        save_int(answer_path, ans)

    @checkpoint(track="output_path_rep")
    @deterministic
    def rep_queries(
        self,
        output_path_rep: Path,
        k: int,
        count: int,
        secret_attr: None | str
    ):
        sample_path = output_path_rep / "orig_df.csv"
        queries_path = output_path_rep / "queries.npy"

        queries = generate_queries.remote(sample_path, k, count, secret_attr)
        np.save(queries_path, queries)

    def run_queries(self):
        # Parse configuration
        k = self.cfg.modules.attribute_inference.queries.k
        nb_of_queries = self.cfg.modules.attribute_inference.queries.count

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
        asyncio.run(GeneratorFlow(self.cfg).run("attribute_inference"))
        adversaries.run(self.cfg)


def run(cfg):
    flow = AIAFlow(cfg)
    flow.run()

