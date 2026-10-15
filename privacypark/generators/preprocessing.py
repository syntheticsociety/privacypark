"""Prepare data for generators and invert generated data back to its original form."""

from __future__ import annotations

import logging

from itertools import cycle, islice
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OrdinalEncoder

from privacypark.datatypes import ContinuousEncoderType, DomainConfig, FeatureType, NominalEncoderType
from privacypark.generators.columns import Prefixes, fits_integer_dtype


log = logging.getLogger(__name__)

DPartBound: TypeAlias = dict[str, float | list]

#: Do not round columns that need more than this many decimal places.
MAX_DECIMALS = 6


class _ReversibleKBinsDiscretizer(KBinsDiscretizer):
    """Encode values as bin numbers while preserving constant and missing values.

    ``edges`` supplies bin boundaries for each column. Use None for evenly spaced bins between its minimum and maximum.
    Decoding restores constant and missing values, and draws other values at random within their bins.
    """

    def __init__(self, n_bins: int = 5, *, edges: list[list[float] | None] | None = None, random_state=None) -> None:
        # Fit on all rows so random subsampling cannot change the bin edges.
        # With subsampling disabled, random_state only controls decoding.
        super().__init__(n_bins, encode="ordinal", strategy="uniform", subsample=None, random_state=random_state)
        self.edges = edges

    @staticmethod
    def _fill_nan(X, mask, fill_values):
        # Keep the input type unchanged. If fitting receives a DataFrame and a
        # later conversion receives an array, scikit-learn warns about column names.
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(np.where(mask, fill_values, X), index=X.index, columns=X.columns)
        return np.where(mask, fill_values, X)

    def fit(self, X, y=None, **fit_params):
        values = pd.DataFrame(X).to_numpy(dtype=float, na_value=np.nan)
        mask = np.isnan(values)
        if mask.any():
            # Filling missing values with the column's minimum leaves the bin edges unchanged.
            X = self._fill_nan(X, mask, np.nanmin(values, axis=0))
        super().fit(X, y, **fit_params)
        self.constant_values_ = {}
        # Nearly equal values can produce repeated bin edges in scikit-learn.
        for index, edges in enumerate(self.bin_edges_):
            distinct = np.unique(edges)
            if distinct.size < edges.size:
                self.bin_edges_[index] = distinct if distinct.size > 1 else np.array([-np.inf, np.inf])
                self.n_bins_[index] = max(distinct.size - 1, 1)
            if self.n_bins_[index] == 1:
                self.constant_values_[index] = values[~mask[:, index], index][0]
        for index, edges in enumerate(self.edges or []):
            if edges is not None:
                self.bin_edges_[index] = np.asarray(edges, dtype=float)
                self.n_bins_[index] = len(edges) - 1
                self.constant_values_.pop(index, None)
        return self

    def transform(self, X):
        mask = np.isnan(pd.DataFrame(X).to_numpy(dtype=float, na_value=np.nan))
        if not mask.any():
            return super().transform(X)
        # A constant column has the edges [-inf, inf], so any finite replacement
        # falls in its only bin. The original gaps are restored below.
        fill_values = np.array([edges[0] if np.isfinite(edges[0]) else 0.0 for edges in self.bin_edges_])
        result = super().transform(self._fill_nan(X, mask, fill_values))
        result[mask] = np.nan
        return result

    def inverse_transform(self, Xt):
        codes = np.asarray(Xt, dtype=float)
        mask = np.isnan(codes)
        codes = np.where(mask, 0, codes).astype(int)
        rng = np.random.default_rng(self.random_state)
        values = np.empty(codes.shape, dtype=float)
        for index, edges in enumerate(self.bin_edges_):
            if index in self.constant_values_:
                values[:, index] = self.constant_values_[index]
            else:
                values[:, index] = rng.uniform(edges[codes[:, index]], edges[codes[:, index] + 1])
        values[mask] = np.nan
        return values


class _BoundedPassthrough(FunctionTransformer):
    """Pass continuous columns through unchanged and clip decoded values to the fitted range."""

    def __init__(self) -> None:
        super().__init__(feature_names_out="one-to-one")

    def fit(self, X, y=None):
        super().fit(X, y)
        values = pd.DataFrame(np.asarray(X, dtype=float))
        # A column with only missing values is not clipped
        self.lower_ = values.min().fillna(-np.inf).to_numpy()
        self.upper_ = values.max().fillna(np.inf).to_numpy()
        return self

    def inverse_transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


def _label_text(value: Any) -> str:
    # CSV columns with missing values may read integers as floats (1000.0 must still match 1000)
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


class _TextPassthrough(FunctionTransformer):
    """Encode labels as text and decode unknown labels as missing values.

    Some libraries treat numeric labels as continuous values. Strings keep them categorical
    across worker environments, which do not all support pandas' category type.
    """

    def __init__(self) -> None:
        super().__init__(feature_names_out="one-to-one")

    def fit(self, X, y=None):
        super().fit(X, y)
        self.labels_ = [
            {_label_text(value): value for value in column.dropna().drop_duplicates()}
            for _, column in pd.DataFrame(X).items()
        ]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        return pd.DataFrame(
            {name: column.map(_label_text, na_action="ignore") for name, column in frame.items()}, index=frame.index
        )

    def inverse_transform(self, X):
        frame = pd.DataFrame(X)
        return np.column_stack(
            [
                column.map(_label_text, na_action="ignore").map(labels).to_numpy(dtype=object)
                for (_, column), labels in zip(frame.items(), self.labels_, strict=True)
            ]
        )


def _integer_bin_edges(column: str, values: dict[str, Any], n_bins: int) -> list[float] | None:
    """Partition an integer domain into at most n_bins nonempty, nearly equal groups."""
    if not values["integer"] or values["min"] == values["max"]:
        return None
    lower, upper = int(np.ceil(values["min"])), int(np.floor(values["max"]))
    if max(abs(lower), abs(upper)) >= 2**52:
        raise ValueError(
            f"Integer column {column!r} is too large for exact half-integer bin edges. Configure features_bin_edges."
        )
    size = upper - lower + 1
    bins = min(n_bins, size)
    return [lower + i * size // bins - 0.5 for i in range(bins + 1)]


def make_preprocessor_from_domain_config(
    domain_conf: DomainConfig,
    nominal_encoder: NominalEncoderType,
    continuous_encoder: ContinuousEncoderType,
    seed: int | None = None,
    *,
    summary: dict[str, dict[str, Any]],
) -> ColumnTransformer:
    """Build the ColumnTransformer that prepares a dataset using a given domain configuration.

    ``seed`` makes the decoding of binned columns reproducible.
    Integer columns in ``summary`` use half-integer bin edges unless explicit edges are configured.
    """
    transformers = []

    def add_ordinal_transformers(name: str, columns: list[str], categories: dict[str, list[str]] | None = None) -> None:
        categories = categories or {}
        manual = [col for col in columns if categories.get(col)]
        for suffix, cols, values in (
            ("manual", manual, [categories[col] for col in manual]),
            ("auto", [col for col in columns if col not in manual], "auto"),
        ):
            if cols:
                # Unknown categories and missing values share code -1 and decode to NaN
                encoder = OrdinalEncoder(
                    categories=values,
                    dtype=int,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                )
                transformers.append((f"{name}_{suffix}", encoder, cols))

    features = domain_conf.features.items()
    continuous_cols = [col for col, feat in features if feat == FeatureType.continuous]
    ordinal_cols = [col for col, feat in features if feat == FeatureType.ordinal]
    nominal_cols = [col for col, feat in features if feat == FeatureType.nominal]

    if continuous_cols:
        if continuous_encoder == "minmax":
            transformers.append((Prefixes.MINMAX.value, MinMaxScaler(), continuous_cols))
        elif continuous_encoder == "kbin":
            bins = domain_conf.preprocessing.continuous_binning
            edges = [
                domain_conf.features_bin_edges.get(col) or _integer_bin_edges(col, summary[col], bins)
                for col in continuous_cols
            ]
            encoder = _ReversibleKBinsDiscretizer(bins, edges=edges, random_state=seed)
            transformers.append((Prefixes.KBIN.value, encoder, continuous_cols))
        elif continuous_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH_EXTRA.value, _BoundedPassthrough(), continuous_cols))

    add_ordinal_transformers(Prefixes.ORDINAL.value, ordinal_cols, domain_conf.features_categories)

    if nominal_cols:
        if nominal_encoder == "OrdinalEncoder":
            add_ordinal_transformers(Prefixes.NOMINAL_AS_ORDINAL.value, nominal_cols)
        elif nominal_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH.value, _TextPassthrough(), nominal_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    preprocessor.set_output(transform="pandas")
    return preprocessor


def _decimals(values: np.ndarray) -> int | None:
    """Return the fewest decimal places that leave every value unchanged.

    Return None if more than MAX_DECIMALS are needed.
    """
    return next((count for count in range(MAX_DECIMALS + 1) if np.array_equal(np.round(values, count), values)), None)


def domain_summary(dataset: pd.DataFrame, domain_conf: DomainConfig) -> dict[str, dict[str, Any]]:
    """Collect column ranges, categories, and the number of decimal places.

    Use configured ranges and categories where provided; otherwise use the full dataset.
    Determine decimal places from the full dataset.
    """
    declared = domain_conf.declared_bounds()
    summary: dict[str, dict[str, Any]] = {}
    for column in dataset.columns:
        observed = dataset[column].dropna()
        if domain_conf.features.get(column) == FeatureType.continuous:
            observed = observed.astype(float)
            lower, upper = declared.get(column, (observed.min(), observed.max()))
            decimals = _decimals(observed.to_numpy()) if not observed.empty else None
            summary[column] = {"min": float(lower), "max": float(upper), "integer": decimals == 0, "decimals": decimals}
        else:
            summary[column] = {
                "categories": domain_conf.features_categories.get(column) or observed.drop_duplicates().tolist()
            }
    return summary


def population_types(
    decoded: pd.DataFrame, dtypes: pd.Series, summary: dict[str, dict[str, Any]]
) -> tuple[pd.DataFrame, pd.Series]:
    """Round generated numbers to the full dataset's decimal places and choose their data types.

    Columns of whole numbers, including integer category labels, use an integer type.
    Use the full dataset because missing values can make a sample's integers appear as floats.
    """
    decoded, dtypes = decoded.copy(), dtypes.copy()
    for column, values in summary.items():
        if dtypes[column].kind == "b":
            continue
        if "integer" in values:
            dtypes[column] = np.dtype("int64" if values["integer"] else "float64")
            if values["decimals"] is not None:
                decimals = values["decimals"]
                lower, upper = np.round([values["min"], values["max"]], decimals)
                step = 10.0**-decimals
                # Account for rounding when clipping, so not to go outside the bounds
                if lower < values["min"]:
                    lower = np.round(lower + step, decimals)
                if upper > values["max"]:
                    upper = np.round(upper - step, decimals)
                decoded[column] = decoded[column].round(decimals).clip(lower, upper)
        elif all(isinstance(label, int) and not isinstance(label, bool) for label in values["categories"]):
            dtypes[column] = np.dtype("int64")
    return decoded, dtypes


def domain_rows(summary: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Repeat summary values into equal-length columns for fitting encoders."""
    column_values = {
        column: values["categories"] if "categories" in values else [values["min"], values["max"]]
        for column, values in summary.items()
    }
    row_count = max(len(values) for values in column_values.values())
    return pd.DataFrame({column: list(islice(cycle(values), row_count)) for column, values in column_values.items()})


def transform_data(
    df: pd.DataFrame,
    domain_conf: DomainConfig,
    nominal_encoder: NominalEncoderType,
    continuous_encoder: ContinuousEncoderType,
    seed: int | None = None,
    *,
    summary: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Encode data and return it with the preprocessor fitted on the full domain.

    Fit using column bounds and categories from the population dataset.
    """
    domain_conf.validate_dataset(df)

    preprocessor = make_preprocessor_from_domain_config(
        domain_conf, nominal_encoder, continuous_encoder, seed, summary=summary
    )
    preprocessor.fit(domain_rows(summary))
    encoded: pd.DataFrame = preprocessor.transform(df)  # type: ignore[assignment]

    return encoded, preprocessor


def constant_columns(
    encoded: pd.DataFrame, preprocessor: ColumnTransformer, fit_rows: pd.DataFrame, sample: pd.DataFrame
) -> dict[str, Any]:
    """Return the encoded values needed to restore constant and entirely missing columns.

    Constant columns must have the same value in the sample and the encoder's fitting rows.
    Columns with both observed and missing values stay with the generator.
    """
    encoded_rows: pd.DataFrame = preprocessor.transform(fit_rows)  # type: ignore[assignment]
    constants = {
        column: values.iloc[0]
        for column, values in encoded_rows.items()
        if values.eq(values.iloc[0]).all() and encoded[column].eq(values.iloc[0]).all()
    }
    # Keep the encoder's missing-value representation so decoding restores the missing values.
    empty = [
        f"{name}__{column}"
        for name, _, columns in preprocessor.transformers_
        for column in columns
        if sample[column].isna().all()
    ]
    return constants | {column: encoded[column].iloc[0] for column in empty}


def inverse_transform_data(
    data: pd.DataFrame, processor: ColumnTransformer, *, metadata: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Restore the original columns and optionally record clipped values and unknown labels."""
    expected_columns = list(processor.get_feature_names_out())
    if list(data.columns) != expected_columns:
        msg = (
            "Encoded data columns do not match the fitted encoder output; positional inverse "
            f"transform would mis-decode. Expected {expected_columns}, got {list(data.columns)}."
        )
        raise ValueError(msg)

    clamped_shares: dict[str, float] = {}
    minmax_clamped_shares: dict[str, float] = {}
    unknown_shares: dict[str, float] = {}
    if metadata is not None:
        metadata["passthrough_clamped_share"] = clamped_shares
        metadata["minmax_clamped_share"] = minmax_clamped_shares
        metadata["passthrough_unknown_label_share"] = unknown_shares

    if data.empty:
        # synth_count: 0 is allowed, but scikit-learn rejects zero-row arrays.
        return pd.DataFrame(columns=list(processor.feature_names_in_), index=data.index)

    decoded_parts = []
    for name, transformer, columns in processor.transformers_:
        if len(columns) == 0 or transformer == "drop":
            continue
        encoded_frame = data.iloc[:, processor.output_indices_[name]]
        is_text = name == Prefixes.PASSTHROUGH.value
        encoded_values = encoded_frame.to_numpy().copy() if is_text else _as_numeric_array(encoded_frame, name)
        decoded_parts.append(_inverse_transform_columns(data, transformer, columns, encoded_values))
        if metadata is None:
            continue
        if isinstance(transformer, _BoundedPassthrough):
            clamped_shares.update(_clamped_shares(columns, encoded_values, transformer.lower_, transformer.upper_))
        elif isinstance(transformer, MinMaxScaler):
            # Constant and nearly constant columns can also be clipped after inverse scaling.
            scaled = np.clip(encoded_values, *transformer.feature_range)
            unbounded = transformer.inverse_transform(scaled)
            changed = (encoded_values != scaled) | (unbounded != decoded_parts[-1].to_numpy())
            observed = ~np.isnan(encoded_values)
            shares = (changed & observed).sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
            minmax_clamped_shares.update(zip(columns, shares.tolist(), strict=True))
        elif isinstance(transformer, _TextPassthrough):
            has_label = pd.notna(encoded_values)
            unknown_counts = (has_label & decoded_parts[-1].isna().to_numpy()).sum(axis=0)
            unknown_shares.update(
                zip(columns, (unknown_counts / np.maximum(has_label.sum(axis=0), 1)).tolist(), strict=True)
            )

    return pd.concat(decoded_parts, axis=1)[processor.feature_names_in_]


def _clamped_shares(
    columns: list[str], values: np.ndarray, lower: float | np.ndarray, upper: float | np.ndarray
) -> dict[str, float]:
    """Return each column's share of nonmissing values outside the bounds."""
    clamped_counts = ((values < lower) | (values > upper)).sum(axis=0)
    shares = clamped_counts / np.maximum((~np.isnan(values)).sum(axis=0), 1)
    return dict(zip(columns, shares.tolist(), strict=True))


def _as_numeric_array(frame: pd.DataFrame, step: str) -> np.ndarray:
    converted = frame.apply(pd.to_numeric, errors="coerce")
    unusable = (converted.isna() & frame.notna()).any().to_numpy()
    if unusable.any():
        offending = ", ".join(repr(str(column)) for column in frame.columns[unusable])
        msg = (
            f"The generator returned values that are not numbers in the '{step}' column(s) "
            f"{offending}, so its output cannot be decoded back to the original data."
        )
        raise ValueError(msg)
    return converted.to_numpy(dtype=float)


def _restore_category_dtypes(inv_cols: pd.DataFrame, t_cols: list, categories: list[np.ndarray]) -> None:
    """Change restored category columns back to their original data types.

    scikit-learn may give several restored columns a generic type. For example, a group containing ``int64`` and
    ``float64`` columns becomes ``float64``. If values no longer fit their original type, keep the shared type rather
    than failing or changing the values.
    """
    for col, cats in zip(t_cols, categories, strict=True):
        dtype = cats.dtype
        if dtype.kind in "iub" and inv_cols[col].isna().any():
            continue  # Standard NumPy integer and Boolean types cannot hold missing values
        if (
            dtype.kind in "iu"
            and pd.api.types.is_float_dtype(inv_cols[col])
            and not fits_integer_dtype(inv_cols[col], dtype)
        ):
            log.warning("Could not restore dtype %s for column %s: the decoded values do not fit it.", dtype, col)
            continue
        try:
            inv_cols[col] = inv_cols[col].astype(dtype)
        except (OverflowError, TypeError, ValueError):
            log.warning("Could not restore dtype %s for column %s.", dtype, col)


def _inverse_transform_columns(
    data: pd.DataFrame, transformer: str | BaseEstimator, columns: list, encoded_values: np.ndarray
) -> pd.DataFrame:
    """Decode the columns handled by one fitted encoder."""
    if isinstance(transformer, FunctionTransformer):
        values = transformer.inverse_transform(encoded_values)
    elif isinstance(transformer, KBinsDiscretizer):
        # Keep bin numbers as floats so missing values remain representable.
        values = transformer.inverse_transform(np.clip(np.round(encoded_values), 0, transformer.n_bins_ - 1))
    elif isinstance(transformer, MinMaxScaler):
        # MinMaxScaler can decode a constant column to other values unless we clip the result.
        values = np.clip(
            transformer.inverse_transform(np.clip(encoded_values, *transformer.feature_range)),
            transformer.data_min_,
            transformer.data_max_,
        )
    elif isinstance(transformer, OrdinalEncoder):
        # Map negative and missing codes to the unknown code, which decodes to a missing value.
        rounded = np.round(encoded_values)
        missing = np.isnan(rounded) | (rounded < 0)
        # Clip before casting to avoid integer overflow turning a large code into a negative one.
        upper = np.array([len(categories) - 1 for categories in transformer.categories_], dtype=float)
        codes = np.clip(np.where(np.isnan(rounded), 0.0, rounded), 0, upper).astype(int)
        codes[missing] = transformer.unknown_value
        values = transformer.inverse_transform(codes)
    else:
        raise TypeError(f"Unsupported transformer type: {type(transformer)}")

    decoded = pd.DataFrame(values, columns=columns, index=data.index)
    if isinstance(transformer, _TextPassthrough):
        decoded = decoded.infer_objects()
    if isinstance(transformer, OrdinalEncoder):
        _restore_category_dtypes(decoded, columns, transformer.categories_)
    return decoded


def _validate_numeric_bound(column: pd.Series, bound: DPartBound, *, allow_missing: bool = False) -> DPartBound:
    """Validate a numeric bound against its data."""
    lower, upper = float(bound["min"]), float(bound["max"])
    values = column.to_numpy(dtype=float)
    if allow_missing:
        values = values[~np.isnan(values)]
    if np.isnan(values).any():
        msg = f"Encoded column {column.name!r} contains missing values. Impute or drop them before fitting."
        raise ValueError(msg)
    if not np.isfinite(values).all():
        msg = f"Encoded column {column.name!r} contains non-finite values."
        raise ValueError(msg)
    # Rounding can put a converted value just beyond the stated range. For
    # example, MinMaxScaler can return 1.0000000000000002 instead of 1.
    tolerance = max(abs(lower), abs(upper), upper - lower, 1.0) * 1e-9
    outside = (values < lower - tolerance) | (values > upper + tolerance)
    if outside.any():
        invalid_values = sorted(np.unique(values[outside]).tolist())
        msg = (
            f"Encoded column {column.name!r} contains values {invalid_values} outside its bounds "
            f"[{lower}, {upper}]. Impute or drop missing and unknown values before fitting."
        )
        raise ValueError(msg)
    return {"min": lower, "max": upper}


def get_bounds_from_preprocessor(
    encoded_data: pd.DataFrame, preprocessor: ColumnTransformer, *, allow_missing: bool = False
) -> dict[str, DPartBound]:
    """Return fitted ranges or category lists for providers that declare ``needs_bounds``.

    Use the fitted encoders so values absent from the sample remain allowed.
    With ``allow_missing``, skip category validation and ignore numeric missing values.
    Numeric values must still be finite and within their fitted range.
    """
    output_columns = list(preprocessor.get_feature_names_out())
    bounds: dict[str, DPartBound] = {}

    for name, transformer, _ in preprocessor.transformers_:
        columns = output_columns[preprocessor.output_indices_[name]]
        if not columns:
            continue

        if isinstance(transformer, OrdinalEncoder):
            column_bounds = [{"categories": list(range(len(categories)))} for categories in transformer.categories_]
        elif isinstance(transformer, MinMaxScaler):
            lower, upper = transformer.feature_range
            column_bounds = [{"min": float(lower), "max": float(upper)} for _ in columns]
        elif isinstance(transformer, KBinsDiscretizer):
            column_bounds = [{"categories": list(range(int(n_bins)))} for n_bins in transformer.n_bins_]
        elif isinstance(transformer, _BoundedPassthrough):
            column_bounds = [
                {"min": float(lower), "max": float(upper)}
                for lower, upper in zip(transformer.lower_, transformer.upper_, strict=True)
            ]
        else:  # _TextPassthrough
            column_bounds = [{"categories": sorted(labels)} for labels in transformer.labels_]

        bounds.update(zip(columns, column_bounds, strict=True))

    return _validate_bounds(
        encoded_data, {column: bounds[column] for column in encoded_data}, allow_missing=allow_missing
    )


def get_domain_from_preprocessor(preprocessor: ColumnTransformer) -> dict[str, int]:
    """Return the number of categories or bins in each encoded column.

    Use the fitted encoders to include categories absent from the sample.
    """
    output_columns = list(preprocessor.get_feature_names_out())
    domain: dict[str, int] = {}
    for name, transformer, _ in preprocessor.transformers_:
        columns = output_columns[preprocessor.output_indices_[name]]
        if isinstance(transformer, KBinsDiscretizer):
            sizes = [int(n_bins) for n_bins in transformer.n_bins_]  # numpy ints do not survive to_json
        elif isinstance(transformer, OrdinalEncoder):
            sizes = [len(categories) for categories in transformer.categories_]
        else:
            continue
        domain.update(zip(columns, sizes, strict=True))

    if unsized := [column for column in output_columns if column not in domain]:
        raise ValueError(
            f"These encoded columns have no discrete domain: {unsized}. A provider that declares "
            "needs_domain has to encode every column with 'kbin' or 'OrdinalEncoder'."
        )
    return domain


def _reject_codes_outside_categories(column: pd.Series, bound: DPartBound) -> None:
    allowed = set(bound["categories"])
    invalid = sorted({value for value in pd.unique(column) if value not in allowed})
    if invalid:
        msg = (
            f"Encoded column {column.name!r} contains values {invalid} outside its categories "
            f"{bound['categories']}; impute or drop missing and unknown values before fitting."
        )
        raise ValueError(msg)


def _validate_bounds(
    encoded_data: pd.DataFrame, bounds: dict[str, DPartBound], *, allow_missing: bool = False
) -> dict[str, DPartBound]:
    """Validate encoded values and return their bounds."""
    for column, bound in bounds.items():
        if "min" in bound:
            bounds[column] = _validate_numeric_bound(encoded_data[column], bound, allow_missing=allow_missing)
        elif not allow_missing:
            _reject_codes_outside_categories(encoded_data[column], bound)

    return bounds
