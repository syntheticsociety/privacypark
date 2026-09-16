#!/usr/bin/env python3
"""Summarize timing profiles from the generation module.

From every `*.profile.json` file in a given directory, this script writes median timings and IQRs
for generation timings, across CPU vs GPU, and arms, to a CSV file.
Failures and CPU/GPU arm comparisons are printed to stderr as diagnostic text.

Usage:
    pixi run python scripts/summarize_profiles.py <output_csv> <profile_dir> [<profile_dir> ...]
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import pandas as pd


PHASES = ("queue_wait", "startup", "import", "fit", "generate", "process")
COMPARED_PHASES = ("fit", "generate", "process")


def _read_profile(file: Path) -> dict | None:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"Skipping unreadable profile: {file}", file=sys.stderr)
        return None


def load_profiles(paths: list[Path]) -> pd.DataFrame:
    files = [file for path in paths for file in ([path] if path.is_file() else sorted(path.glob("**/*.profile.json")))]
    records = [record for file in files if (record := _read_profile(file)) is not None]
    if not records:
        return pd.DataFrame()
    frame = pd.json_normalize(records)
    for phase in PHASES:
        column = f"phases.{phase}"
        frame[phase] = frame[column] if column in frame else float("nan")
    frame["device"] = ["gpu" if pd.notna(gpu_id) else "cpu" for gpu_id in frame.get("gpu_id", [None] * len(frame))]
    return frame


def _spread(series: pd.Series) -> str:
    values = series.dropna()
    if values.empty:
        return "-"
    #q25, median, q75 = values.quantile([0.25, 0.5, 0.75])
    return f"{values.mean():.2f}s [{values.min():.2f}-{values.max():.2f}]"


def build_summary(succeeded: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (generator, device), group in succeeded.groupby(["generator", "device"]):
        rows.append(
            {
                "generator": generator,
                "device": device,
                "runs": len(group),
                **{phase: _spread(group[phase]) for phase in PHASES},
                "max_rss": f"{group['max_rss_mb'].median():.0f}MB" if group["max_rss_mb"].notna().any() else "-",
            }
        )
    return pd.DataFrame(rows)


def write_summary_csv(succeeded: pd.DataFrame, output_file: Path) -> None:
    summary = build_summary(succeeded)
    summary.to_csv(output_file, index=False)
    print(f"Wrote summary for {len(summary)} generator/device group(s) to {output_file}", file=sys.stderr)


def print_failures(profiles: pd.DataFrame) -> None:
    failed = profiles[profiles["status"] != "succeeded"]
    if failed.empty:
        return
    print(f"\n{len(failed)} run(s) did not succeed and are left out of the timings:")
    outcomes = failed.get("outcome")  # for older profiles
    failed = failed.assign(outcome=failed["status"] if outcomes is None else outcomes.fillna(failed["status"]))
    counts = failed.groupby(["generator", "device", "outcome"]).size()
    for (generator, device, outcome), count in counts.items():
        print(f"  {generator} ({device}): {count} {outcome}")


def _overlaps(one: pd.Series, other: pd.Series) -> bool:
    return one.quantile(0.25) <= other.quantile(0.75) and other.quantile(0.25) <= one.quantile(0.75)


def print_arm_comparisons(succeeded: pd.DataFrame) -> None:
    for model, group in succeeded.groupby("model"):
        arms = {device: arm for device, arm in group.groupby("device")}  # noqa: C416 -- GroupBy is not dict()-able
        if set(arms) != {"cpu", "gpu"}:
            continue
        names = " vs ".join(sorted(group["generator"].unique()))
        print(f"\n{model} ({names}, {len(arms['cpu'])} CPU / {len(arms['gpu'])} GPU run(s)):", file=sys.stderr)
        threads = {device: sorted(arm["threads"].dropna().unique()) for device, arm in arms.items()}
        if threads["cpu"] != threads["gpu"]:
            print(f"  note: the arms ran with different thread pins ({threads['cpu']} vs {threads['gpu']}),", file=sys.stderr)
            print("  so part of any difference below is cores, not the device.", file=sys.stderr)
        for phase in COMPARED_PHASES:
            cpu, gpu = arms["cpu"][phase].dropna(), arms["gpu"][phase].dropna()
            if cpu.empty or gpu.empty or not gpu.median():
                continue
            detail = f"CPU {_spread(cpu)} vs GPU {_spread(gpu)}"
            if _overlaps(cpu, gpu):
                print(f"  {phase:>8}: no measurable difference (the IQRs overlap; {detail})", file=sys.stderr)
            elif (ratio := cpu.median() / gpu.median()) >= 1:
                print(f"  {phase:>8}: GPU x{ratio:.1f} faster ({detail})", file=sys.stderr)
            else:
                print(f"  {phase:>8}: CPU x{1 / ratio:.1f} faster ({detail})", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_file", type=Path, help="path to write the summary CSV to")
    parser.add_argument("paths", nargs="+", type=Path, help="workflow output directories (or single profile files)")
    args = parser.parse_args(argv)

    profiles = load_profiles(args.paths)
    if profiles.empty:
        print("No *.profile.json file found in the given paths.", file=sys.stderr)
        return 1

    succeeded = profiles[profiles["status"] == "succeeded"]
    if succeeded.empty:
        print("No successful runs to summarize.", file=sys.stderr)
    else:
        write_summary_csv(succeeded, args.output_file)
        print_arm_comparisons(succeeded)
    print_failures(profiles)
    return 0


if __name__ == "__main__":
    sys.exit(main())
