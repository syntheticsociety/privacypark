"""Subprocess worker for generator execution."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from privacypark import utils
from privacypark.generators import actor as actor_module
from privacypark.generators.preprocessing import ensure_numpy_dtypes
from privacypark.generators.registry import GeneratorRegistry
from privacypark.utils.random import seed_random


def _json_arg(value: str | None) -> dict:
    return {} if value is None else json.loads(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a PrivacyPark generator in a subprocess.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--model-params")
    parser.add_argument("--fit-params")
    parser.add_argument("--gen-params")
    parser.add_argument("--bounds")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    provider_config, model_name = GeneratorRegistry.resolve_provider(args.model)
    actor_class = getattr(actor_module, provider_config.actor_class_name)

    utils.random.RANDOM_SEED = args.seed
    seed_random(args.seed + args.seed_offset)

    input_df = pd.read_parquet(args.input)
    input_df = ensure_numpy_dtypes(input_df, encode_categorical=provider_config.actor_class_name == "TabPFNActor")
    actor = actor_class(
        model_name,
        model_params=_json_arg(args.model_params),
        fit_params=_json_arg(args.fit_params),
        gen_params=_json_arg(args.gen_params),
    )

    if args.bounds:
        if not hasattr(actor, "set_bounds"):
            msg = f"{actor_class.__name__} does not support bounds, but --bounds was provided"
            raise TypeError(msg)
        actor.set_bounds(json.loads(args.bounds))

    synth_df = actor.fit_and_generate(
        input_df,
        count=args.count,
        _random_seed=args.seed,
        _random_seed_offset=args.seed_offset,
    )
    synth_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
