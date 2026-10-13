#!/usr/bin/env python3
"""Summarize timing profiles from the generation module.

Read `*.profile.json` files and compare CPU and GPU timings using medians and quartiles.

Usage:
    pixi run python scripts/summarize_profiles.py <output_path> [<output_path> ...]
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
    q25, median, q75 = values.quantile([0.25, 0.5, 0.75])
    return f"{median:.2f}s [{q25:.2f}-{q75:.2f}]"


def _row_counts(group: pd.DataFrame) -> dict[str, str]:
    counts = {}
    for name in ("rows_requested", "rows_returned"):
        series = group.get(f"metadata.{name}", pd.Series(dtype=float))
        values = series.dropna()
        if values.empty:
            counts[name] = "unknown"
        else:
            low, high = int(values.min()), int(values.max())
            counts[name] = str(low) if low == high else f"{low}-{high}"
            if values.size < len(group):
                counts[name] += " (+unknown)"
    return counts


def print_summary(succeeded: pd.DataFrame) -> None:
    rows = []
    for (generator, device), group in succeeded.groupby(["generator", "device"]):
        rows.append(
            {
                "generator": generator,
                "device": device,
                "runs": len(group),
                **_row_counts(group),
                **{phase: _spread(group[phase]) for phase in PHASES},
                "max_rss": f"{group['max_rss_mb'].median():.0f}MB" if group["max_rss_mb"].notna().any() else "-",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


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


def print_device_comparisons(succeeded: pd.DataFrame) -> None:
    for model, group in succeeded.groupby("model"):
        by_device = {device: rows for device, rows in group.groupby("device")}  # noqa: C416 -- GroupBy is not dict()-able
        if set(by_device) != {"cpu", "gpu"}:
            continue
        names = " vs ".join(sorted(group["generator"].unique()))
        print(f"\n{model} ({names}, {len(by_device['cpu'])} CPU / {len(by_device['gpu'])} GPU run(s)):")
        for device, rows in by_device.items():
            counts = _row_counts(rows)
            print(f"  {device.upper()} rows: requested={counts['rows_requested']}, returned={counts['rows_returned']}")
        threads = {device: sorted(rows["threads"].dropna().unique()) for device, rows in by_device.items()}
        if threads["cpu"] != threads["gpu"]:
            print(f"  Different thread counts may affect timings (CPU {threads['cpu']}, GPU {threads['gpu']}).")
        for phase in COMPARED_PHASES:
            cpu, gpu = by_device["cpu"][phase].dropna(), by_device["gpu"][phase].dropna()
            if cpu.empty or gpu.empty or not gpu.median():
                continue
            detail = f"CPU {_spread(cpu)} vs GPU {_spread(gpu)}"
            overlap = "; IQRs overlap" if _overlaps(cpu, gpu) else ""
            print(f"  {phase:>8}: CPU/GPU median time ratio: {cpu.median() / gpu.median():.2f} ({detail}{overlap})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        print("Timings: median [Q1-Q3], in seconds.")
        print_summary(succeeded)
        print_device_comparisons(succeeded)
    print_failures(profiles)
    return 0


if __name__ == "__main__":
    sys.exit(main())
