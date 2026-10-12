"""Series of checks a sample must pass before being sent to a generator."""

from __future__ import annotations

import csv
import logging

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from privacypark.core.exceptions import PrivacyParkError
from privacypark.datatypes import DomainConfig, FeatureType


if TYPE_CHECKING:
    from collections.abc import Sequence


log = logging.getLogger(__name__)

MAX_REPORTED_VALUES = 5
MAX_LISTED_COLUMNS = 10

REJECTS_MISSING: dict[str, dict[str, str]] = {
    "dpart": {"*": "its bounds refuse a missing value in the encoded data"},
    "privatepgm": {"*": "its own check refuses missing and infinite codes"},
    "rap": {"*": "a missing value encodes to a negative code RAP cannot represent"},
    "synthcity": {"ctgan": "the plugin does nothing about missing values"},
    "ctabgan": {"*": "CTAB-GAN+'s transformer does not handle missing values"},
    "tablediffusion": {"*": "TableDiffusion's quantile transformer does not handle missing values"},
}

WARNS_MISSING: dict[str, dict[str, str]] = {
    "sdv": {"*": "SDV imputes missing values in its own transformers, but CTGAN can drop them"},
    "synthcity": {"*": "synthcity does not model missing data; impute missing values first"},
    "tabpfn": {"*": "TabPFN warns and passes missing values straight to torch"},
}


class SingleColumnDatasetError(PrivacyParkError, ValueError):
    def __init__(self, dataset_path: Path) -> None:
        msg = (
            f"Dataset {dataset_path} has a single column, and privacypark needs at least two. "
            "Most generators model how columns relate to each other, and either fail outright "
            "or return meaningless output when given one column."
        )
        super().__init__(msg)


class DuplicateColumnError(PrivacyParkError, ValueError):
    def __init__(self, dataset_path: Path, duplicates: list[str]) -> None:
        msg = (
            f"Dataset {dataset_path} has duplicate column(s) {duplicates}. Reading it "
            "renames the second one, so the two would be modelled as separate columns and the "
            "synthetic file would not match the original. Rename or drop the repeats."
        )
        super().__init__(msg)


class InvalidSampleError(PrivacyParkError, ValueError):
    def __init__(self, dataset_path: Path, problem: str) -> None:
        super().__init__(f"Dataset {dataset_path} {problem}")


def read_header(dataset_path: Path) -> list[str]:
    """Return the column names of a CSV file, in order, as they appear in the file."""
    with dataset_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if any(field.strip() for field in row):
                return [field.strip() or f"Unnamed: {index}" for index, field in enumerate(row)]
    return []


def check_column_count(column_count: int, dataset_path: Path) -> None:
    """Reject a dataset with fewer than two columns."""
    if column_count < 2:
        raise SingleColumnDatasetError(dataset_path)


def check_columns(columns: list[str], dataset_path: Path) -> None:
    """Reject a dataset with fewer than two columns, or with duplicate column names."""
    check_column_count(len(columns), dataset_path)
    if duplicates := sorted({name for name in columns if columns.count(name) > 1}):
        raise DuplicateColumnError(dataset_path, duplicates)


def validate_sample(
    data: pd.DataFrame, dataset_path: Path, domain: DomainConfig | None = None, *, allow_empty_columns: bool = False
) -> None:
    """Check that the data has some rows, at least two columns, and valid numeric values.

    Reject entirely missing columns unless ``allow_empty_columns`` is True.
    """
    check_column_count(data.shape[1], dataset_path)
    if data.shape[0] == 0:
        raise InvalidSampleError(dataset_path, "has no rows, so there is nothing to model.")

    converted = {column: pd.to_numeric(data[column], errors="coerce") for column in _continuous_columns(data, domain)}

    _reject_non_numeric(data, converted, dataset_path)
    _reject_unusable_ranges(converted, dataset_path)
    if not allow_empty_columns:
        _reject_empty_columns(data, dataset_path)


def _continuous_columns(data: pd.DataFrame, domain: DomainConfig | None) -> list[str]:
    if domain is None:
        return []
    return [
        column
        for column, feature in domain.features.items()
        if feature == FeatureType.continuous and column in data.columns
    ]


def _reject_non_numeric(data: pd.DataFrame, converted: dict[str, pd.Series], dataset_path: Path) -> None:
    offending = []
    for column, numeric in converted.items():
        unconvertible = numeric.isna() & data[column].notna()
        if not unconvertible.any():
            continue
        values = sorted({repr(value) for value in data[column][unconvertible]})
        shown = ", ".join(values[:MAX_REPORTED_VALUES]) + (", ..." if len(values) > MAX_REPORTED_VALUES else "")
        offending.append(f"{column!r} has {unconvertible.sum()} ({shown})")
    if offending:
        raise InvalidSampleError(
            dataset_path,
            f"has continuous column(s) holding values that are not numbers: {'; '.join(offending)}. "
            "Clean them, or declare them as nominal or ordinal features in the domain configuration.",
        )


def _reject_unusable_ranges(converted: dict[str, pd.Series], dataset_path: Path) -> None:
    offending = []
    for column, numeric in converted.items():
        values = numeric.astype("float64").to_numpy()
        if np.isnan(values).all():
            continue
        if np.isinf(values).any():
            offending.append(column)
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            span = np.nanmax(values) - np.nanmin(values)
        if not np.isfinite(span):
            offending.append(column)
    if offending:
        raise InvalidSampleError(
            dataset_path,
            f"has continuous column(s) {offending} holding infinities, or values too far apart "
            "to rescale; scale them down, or drop the extreme values, before generating.",
        )


def _reject_empty_columns(data: pd.DataFrame, dataset_path: Path) -> None:
    empty = [column for column in data.columns if data[column].isna().all()]
    if empty:
        raise InvalidSampleError(
            dataset_path,
            f"has column(s) {empty} that are missing everywhere; drop them, or impute their values.",
        )


HIGH_CARDINALITY_MINIMUM = 50
HIGH_CARDINALITY_SHARE = 0.5


def warn_high_cardinality(data: pd.DataFrame, dataset_path: Path, domain: DomainConfig | None = None) -> None:
    """Warn about a category column with nearly as many values as rows."""
    if domain is None or data.empty:
        return
    categorical = [
        column
        for column, feature in domain.features.items()
        if feature != FeatureType.continuous and column in data.columns
    ]
    offending = []
    for column in categorical:
        distinct = data[column].nunique(dropna=True)
        if distinct >= HIGH_CARDINALITY_MINIMUM and distinct >= len(data) * HIGH_CARDINALITY_SHARE:
            offending.append((column, distinct))
    if not offending:
        return

    ranked = sorted(offending, key=lambda item: -item[1])
    listed = ", ".join(f"{column} ({distinct})" for column, distinct in ranked[:MAX_LISTED_COLUMNS])
    suffix = ", ..." if len(ranked) > MAX_LISTED_COLUMNS else ""
    log.warning(
        "%s: category column(s) with almost one value per row: %s%s (out of %d rows). This might "
        "be an identifier, or a continuous feature incorrectly declared as categorical. Generators "
        "will struggle to model them, and might run out of memory or not terminate. Consider "
        "removing such features or binning them into a smaller number of categories.",
        dataset_path.name,
        listed,
        suffix,
        len(data),
    )


def warn_missing_values(data: pd.DataFrame, dataset_path: Path, models: Sequence[str]) -> None:
    """Warn which columns hold missing values, and which generators will reject or struggle with them."""
    counts = {column: count for column in data.columns if (count := data[column].isna().sum())}
    if not counts:
        return
    ranked = sorted(counts.items(), key=lambda item: -item[1])
    listed = ", ".join(f"{column} ({count})" for column, count in ranked[:MAX_LISTED_COLUMNS])
    suffix = ", ..." if len(ranked) > MAX_LISTED_COLUMNS else ""
    lines = [f"{dataset_path.name}: missing values in {len(counts)} of {len(data.columns)} column(s): {listed}{suffix}"]

    rejecting = _configured(models, REJECTS_MISSING)
    rejected = {model for model, _ in rejecting}
    lines += [f"  {m} will reject them: {r}" for m, r in rejecting]
    lines += [f"  {m} cannot model them: {r}" for m, r in _configured(models, WARNS_MISSING) if m not in rejected]

    for line in lines:
        log.warning("%s", line)


def _configured(models: Sequence[str], table: dict[str, dict[str, str]]) -> list[tuple[str, str]]:
    """Return the configured models a provider/model table lists, each with its reason."""
    found = []
    for model in models:
        provider, _, name = model.partition(":")
        reasons = table.get(provider, {})
        if reason := reasons.get(name) or reasons.get("*"):
            found.append((model, reason))
    return found
