import logging
import os

from itertools import combinations
from itertools import product

import numpy as np
import pandas as pd
import ray

from privacypark.utils import to_iterator
from tqdm import tqdm


log = logging.getLogger(__name__)


def generate_all(k: int, df: pd.DataFrame, secret_attr=None, secret_val=None):
    if secret_attr is None:
        k += 1
    elif secret_attr in df:
        df = df.drop(secret_attr, axis=1)
    queries = []
    uniq_vals = {attr: df[attr].unique() for attr in df.columns}

    # Generate all combinations of attributes and values
    for attrs in combinations(df.columns, k - 1):
        for vals in product(*(uniq_vals[attr] for attr in attrs)):
            query = dict(zip(attrs, vals))
            if secret_attr is None:
                queries.append(query)
            elif secret_val is not None:
                query[secret_attr] = secret_val
                queries.append(query)
            else:
                # secret_val is None, generate both secret_attr = 0 and 1
                query[secret_attr] = 0
                queries.append(query)
                query = query.copy()
                query[secret_attr] = 1
                queries.append(query)
    return queries


def generate(k: int, count: int, df: pd.DataFrame, secret_attr=None, secret_val=None):
    if count == -1:
        return generate_all(k, df, secret_attr, secret_val)
    if secret_attr is None:
        k += 1
    elif secret_attr in df:
        df = df.drop(secret_attr, axis=1)
    queries = []
    uniq_vals = {attr: df[attr].unique() for attr in df.columns}

    seen = set()
    while len(queries) < count:
        attrs = tuple(sorted(np.random.permutation(df.columns)[:k - 1]))
        vals = tuple(np.random.choice(uniq_vals[attr]) for attr in attrs)
        if secret_attr is None:
            if (attrs, vals) in seen:
                # Drop duplicates
                continue
            seen.add((attrs, vals))
            queries.append(dict(zip(attrs, vals)))
        else:
            secret = secret_val
            if secret is None:
                secret = np.random.randint(2)
            if (attrs, vals, secret) in seen:
                # Drop duplicates
                continue
            seen.add((attrs, vals, secret))
            query = dict(zip(attrs, vals))
            query[secret_attr] = secret
            queries.append(query)
    return queries


@ray.remote
def rep_queries(orig_sample_path, queries_output_path, k, count, secret_attr, secret_val):
    orig_df = pd.read_csv(orig_sample_path)
    queries = generate(k, count, orig_df, secret_attr, secret_val)

    # Make sure parent folder exist
    os.makedirs(os.path.dirname(queries_output_path), exist_ok=True)
    np.save(queries_output_path, queries)


def run(cfg):
    # Parse configuration
    k = cfg.privacy.attribute_inference.queries.k
    count = cfg.privacy.attribute_inference.queries.count
    reps = cfg.privacy.attribute_inference.reps
    orig_sample_path = cfg.privacy.attribute_inference.prepare.orig_sample_path
    queries_output_path = cfg.privacy.attribute_inference.queries.output
    secret_attr = cfg.dataset.get("secret_attr")
    secret_val = cfg.dataset.get("secret_val")
    
    # Generate queries for all reps
    futures = []
    for i in range(reps):
        orig_sample_path = orig_sample_path.format(rep=i)
        queries_output_path_rep = queries_output_path.format(rep=i)
        if os.path.exists(queries_output_path_rep):
            continue

        futures.append(rep_queries.remote(
            orig_sample_path,
            queries_output_path_rep,
            k, count, secret_attr, secret_val
        ))

    # Use tqdm to display progress
    if len(futures) == 0:
        log.info("Skipping query generation for 'recon' adversary")
        return

    # Use tqdm to display progress
    tqdm_desc = "privacy.attribute_inference: generate queries for 'recon' adversary"
    for _ in tqdm(to_iterator(futures), total=reps, desc=tqdm_desc):
        pass
