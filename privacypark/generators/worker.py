"""Subprocess worker for generator execution."""

from __future__ import annotations

import argparse
import json

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from privacypark import utils
from privacypark.generators import actor as actor_module
from privacypark.generators.preprocessing import ensure_numpy_dtypes
from privacypark.generators.registry import GeneratorRegistry
from privacypark.utils.random import seed_random


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a PrivacyPark generator in a subprocess.")
    parser.add_argument("params_file", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    params = json.loads(args.params_file.read_text(encoding="utf-8"))

    provider_config, model_name = GeneratorRegistry.resolve_provider(params["model"])
    actor_class = getattr(actor_module, provider_config.actor_class_name)

    seed = params.get("seed")
    strict = params.get("strict", False)
    utils.random.RANDOM_SEED = seed
    utils.random.STRICT_DETERMINISM = strict
    seed_random(seed, strict=strict)

    input_df = pd.read_parquet(params["input"])
    input_df = ensure_numpy_dtypes(input_df, encode_categorical=provider_config.actor_class_name == "TabPFNActor")
    actor = actor_class(
        model_name,
        model_params=params.get("model_params", {}),
        fit_params=params.get("fit_params", {}),
        gen_params=params.get("gen_params", {}),
    )

    bounds = params.get("bounds")
    if bounds:
        if not hasattr(actor, "set_bounds"):
            msg = f"{actor_class.__name__} does not support bounds, but bounds were provided"
            raise TypeError(msg)
        actor.set_bounds(bounds)

    synth_df = actor.fit_and_generate(
        input_df,
        count=params.get("count"),
        _random_seed=seed,
    )
    synth_df.to_parquet(params["output"], index=False)


if __name__ == "__main__":
    main()
