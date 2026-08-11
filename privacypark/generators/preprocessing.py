"""Prepare data for generators and invert generated data back to its original form."""

from __future__ import annotations

import logging
import warnings

from typing import TypeAlias

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OneHotEncoder, OrdinalEncoder

from privacypark.datatypes import ContinuousEncoderType, DomainConfig, FeatureType, NominalEncoderType
from privacypark.generators.columns import Prefixes, fits_integer_dtype


log = logging.getLogger(__name__)

DPartBound: TypeAlias = dict[str, float | list]


def _refuse_overflowing_spans(values: np.ndarray, encoder: str) -> None:
    """Reject columns whose value range does not fit float64, which no encoder can scale or bin."""
    has_values = ~np.isnan(values).all(axis=0)
    with np.errstate(over="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns are checked separately
        spans = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
    if overflowing := np.flatnonzero(has_values & ~np.isfinite(spans)).tolist():
        raise ValueError(
            f"Cannot fit {encoder}: column(s) at position(s) {overflowing} have a value "
            f"range that overflows float64 (or contain infinity); rescale the data first."
        )


class _ReversibleKBinsDiscretizer(KBinsDiscretizer):
    """A binning encoder (KBinsDiscretizer) that can restore constant and missing values."""

    @staticmethod
    def _fill_nan(X, mask, fill_values):
        # Keep the input type unchanged. If fitting receives a DataFrame and a
        # later conversion receives an array, scikit-learn warns about column names.
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(np.where(mask, fill_values, X), index=X.index, columns=X.columns)
        return np.where(mask, fill_values, X)

    def fit(self, X, y=None, **fit_params):
        values = np.asarray(X, dtype=float)
        mask = np.isnan(values)
        if mask.all(axis=0).any():
            all_nan = [index for index in range(values.shape[1]) if mask[:, index].all()]
            raise ValueError(f"Cannot fit KBinsDiscretizer: column(s) at position(s) {all_nan} contain only NaN.")
        _refuse_overflowing_spans(values, "KBinsDiscretizer")
        if mask.any():
            # These bin edges depend only on the smallest and largest values.
            # Filling a gap with the smallest value therefore does not change them.
            X = self._fill_nan(X, mask, np.nanmin(values, axis=0))
        fitted = super().fit(X, y, **fit_params)
        # When a column's values are so close together for dividing them into evenly spaced bins,
        # scikit-learn still returns 33 edges with repeats. In that case, we use only one single bin.
        for index, edges in enumerate(self.bin_edges_):
            distinct = np.unique(edges)
            if distinct.size < edges.size:
                self.bin_edges_[index] = distinct if distinct.size > 1 else np.array([-np.inf, np.inf])
                self.n_bins_[index] = max(distinct.size - 1, 1)
        self.constant_values_ = {
            index: values[~mask[:, index], index][0] for index, bin_count in enumerate(self.n_bins_) if bin_count == 1
        }
        return fitted

    def transform(self, X):
        mask = np.isnan(np.asarray(X, dtype=float))
        if not mask.any():
            return super().transform(X)
        # A constant column has the edges [-inf, inf], so any finite replacement
        # falls in its only bin. The original gaps are restored below.
        fill_values = np.array([edges[0] if np.isfinite(edges[0]) else 0.0 for edges in self.bin_edges_])
        result = super().transform(self._fill_nan(X, mask, fill_values))
        result[mask] = np.nan
        return result

    def inverse_transform(self, Xt):
        values_t = np.asarray(Xt, dtype=float)
        mask = np.isnan(values_t)
        if mask.any():
            Xt = np.where(mask, 0, values_t)
        with np.errstate(invalid="ignore"):
            values = super().inverse_transform(Xt)
        for index, constant in self.constant_values_.items():
            values[:, index] = constant
        values[mask] = np.nan
        return values


class _CheckedMinMaxScaler(MinMaxScaler):
    """A MinMaxScaler that rejects a column whose value range overflows float64.

    An infinite range makes the scale zero: every value would encode to 0.0 and decode to NaN.
    """

    def fit(self, X, y=None):
        _refuse_overflowing_spans(np.atleast_2d(np.asarray(X, dtype=float)), "MinMaxScaler")
        return super().fit(X, y)


class _ReversibleOneHotEncoder(OneHotEncoder):
    """A one-hot encoder that supports a column with a single label."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        if self.drop == "first" and any(frame[col].nunique(dropna=False) <= 1 for col in frame.columns):
            self.drop = None
        return super().fit(X, y)


def make_preprocessor_from_domain_config(
    domain_conf: DomainConfig, nominal_encoder: NominalEncoderType, continuous_encoder: ContinuousEncoderType
) -> ColumnTransformer:
    """Build the ColumnTransformer that prepares a dataset using a given domain configuration."""
    transformers = []

    def add_ordinal_transformers(name: str, columns: list[str], categories: dict[str, list[str]] | None = None) -> None:
        categories = categories or {}
        manual = [col for col in columns if categories.get(col)]
        for suffix, cols, values in (
            ("manual", manual, [categories[col] for col in manual]),
            ("auto", [col for col in columns if col not in manual], "auto"),
        ):
            if cols:
                # Unknown categories encode to -1, missing values to -2; both
                # decode back to NaN in inverse_transform_columns
                encoder = OrdinalEncoder(
                    categories=values,
                    dtype=int,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                )
                transformers.append((f"{name}_{suffix}", encoder, cols))

    features = domain_conf.features.items()
    continuous_cols = [col for col, feat in features if feat == FeatureType.continuous]
    ordinal_cols = [col for col, feat in features if feat == FeatureType.ordinal]
    nominal_cols = [col for col, feat in features if feat == FeatureType.nominal]

    if continuous_cols:
        if continuous_encoder == "minmax":
            transformers.append((Prefixes.MINMAX.value, _CheckedMinMaxScaler(), continuous_cols))
        elif continuous_encoder == "kbin":
            transformers.append(
                (
                    Prefixes.KBIN.value,
                    _ReversibleKBinsDiscretizer(
                        n_bins=domain_conf.preprocessing.continuous_binning,
                        encode="ordinal",
                        strategy="uniform",
                        # sklearn's default subsampling draws from the global numpy
                        # RNG, making bin edges nondeterministic on large datasets
                        subsample=None,
                    ),
                    continuous_cols,
                )
            )
        elif continuous_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH_EXTRA.value, "passthrough", continuous_cols))

    add_ordinal_transformers(Prefixes.ORDINAL.value, ordinal_cols, domain_conf.features_categories)

    if nominal_cols:
        if nominal_encoder == "OneHotEncoder":
            transformers.append(
                (
                    Prefixes.ONEHOT.value,
                    _ReversibleOneHotEncoder(dtype=int, drop="first", handle_unknown="ignore", sparse_output=False),
                    nominal_cols,
                )
            )
        elif nominal_encoder == "OrdinalEncoder":
            add_ordinal_transformers(Prefixes.NOMINAL_AS_ORDINAL.value, nominal_cols)
        elif nominal_encoder == "passthrough":
            transformers.append((Prefixes.PASSTHROUGH.value, "passthrough", nominal_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    preprocessor.set_output(transform="pandas")
    return preprocessor


def transform_data(
    df: pd.DataFrame,
    domain_conf: DomainConfig,
    nominal_encoder: NominalEncoderType,
    continuous_encoder: ContinuousEncoderType,
) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Prepare a DataFrame as configured and return it with the fitted converter.

    We assume the data has already been validated by ``privacypark.modules.generation.validation``.
    """
    domain_conf.validate_dataset(df)

    processor = make_preprocessor_from_domain_config(domain_conf, nominal_encoder, continuous_encoder)
    preprocessed_df: pd.DataFrame = processor.fit_transform(df)  # type: ignore[assignment]

    return preprocessed_df, processor


def inverse_transform_data(data: pd.DataFrame, processor: ColumnTransformer) -> pd.DataFrame:
    """Restore prepared data to the original columns and column order."""
    expected_columns = list(processor.get_feature_names_out())
    if list(data.columns) != expected_columns:
        msg = (
            "Encoded data columns do not match the fitted encoder output; positional inverse "
            f"transform would mis-decode. Expected {expected_columns}, got {list(data.columns)}."
        )
        raise ValueError(msg)

    if data.empty:
        # scikit-learn's encoders reject a zero-row array, and there is nothing to decode
        # anyway: no rows in the encoded columns means no rows in the original ones. This
        # happens with synth_count: 0, which the workflow schema allows.
        return pd.DataFrame(columns=list(processor.feature_names_in_), index=data.index)

    pieces = []
    for name, t, t_cols in processor.transformers_:
        if len(t_cols) == 0 or t == "drop":
            continue
        slice_frame = data.iloc[:, processor.output_indices_[name]]
        keeps_labels = name == Prefixes.PASSTHROUGH.value
        slice_data = slice_frame.to_numpy().copy() if keeps_labels else _as_numeric_array(slice_frame, name)
        pieces.append(inverse_transform_columns(data, t, t_cols, slice_data))

    return pd.concat(pieces, axis=1)[processor.feature_names_in_]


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


def inverse_transform_columns(
    data: pd.DataFrame, t: str | BaseEstimator, t_cols: list, slice_data: np.ndarray
) -> pd.DataFrame:
    """Restore the columns produced by one fitted converter."""
    if t == "passthrough":
        values = slice_data
    elif isinstance(t, KBinsDiscretizer):
        # Keep bin numbers as floats because missing floats cannot safely become
        # integers. The binning converter accepts them and restores the gaps.
        values = t.inverse_transform(np.clip(np.round(slice_data), 0, t.n_bins_ - 1))
    elif isinstance(t, MinMaxScaler):
        values = t.inverse_transform(np.clip(slice_data, *t.feature_range))
    elif isinstance(t, OrdinalEncoder):
        # Negative and missing numbers use unknown (-1) or missing (-2) labels. Remember their
        # positions, then use a number that scikit-learn changes back to a missing value.
        rounded = np.round(slice_data)
        negatives = np.isnan(rounded) | (rounded < 0)
        # Clip before casting: an overshoot like 1e308 overflows int64 into a negative number,
        # which would decode to missing instead of the last category.
        upper = np.array([len(cats) - 1 for cats in t.categories_], dtype=float)
        codes = np.clip(np.where(np.isnan(rounded), 0.0, rounded), 0, upper).astype(int)
        codes[negatives] = t.unknown_value if t.handle_unknown == "use_encoded_value" else t.encoded_missing_value
        values = t.inverse_transform(codes)
    elif isinstance(t, OneHotEncoder):
        slice_data = np.clip(slice_data, 0, 1)
        # Choose only the largest one-hot value for each original column. If the
        # first label was dropped, all zeroes correctly mean that first label.
        start = 0
        missing = []
        for i, cats in enumerate(t.categories_):
            dropped = t.drop_idx_ is not None and t.drop_idx_[i] is not None
            stop = start + len(cats) - dropped
            block = slice_data[:, start:stop]
            # A missing value cannot vote for a label, so remember it and restore it after decoding.
            missing.append(np.isnan(block).any(axis=1))
            if block.shape[1]:
                block[missing[-1]] = 0
                strongest = np.argmax(block, axis=1)
                select = block.max(axis=1) > 0 if dropped else ~missing[-1]
                block[:] = 0
                block[np.arange(len(block))[select], strongest[select]] = 1
            start = stop
        values = t.inverse_transform(slice_data)
        if any(rows.any() for rows in missing):
            # Whole-number labels cannot hold a missing value, so widen the type before writing it back.
            values = values.astype(object)
            for i, rows in enumerate(missing):
                values[rows, i] = np.nan
    elif isinstance(t, FunctionTransformer):
        values = t.inverse_transform(slice_data)
    else:
        raise ValueError(f"Unsupported transformer type: {type(t)}")

    inv_cols = pd.DataFrame(values, columns=t_cols, index=data.index)
    if isinstance(t, OrdinalEncoder | OneHotEncoder):
        _restore_category_dtypes(inv_cols, t_cols, t.categories_)
    return inv_cols


def _infer_dpart_bound(column: pd.Series) -> DPartBound:
    """Infer a JSON-serializable bound from one prepared column's allowed values."""
    if column.isna().any():
        msg = f"Encoded column {column.name!r} contains missing values; impute or drop them before fitting."
        raise ValueError(msg)

    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        lower, upper = float(column.min()), float(column.max())
        if not np.isfinite([lower, upper]).all():
            msg = f"Encoded column {column.name!r} contains non-finite values."
            raise ValueError(msg)
        return {"min": lower, "max": upper}

    categories = []
    for value in column.unique():
        category = value.item() if isinstance(value, np.generic) else value
        if isinstance(category, float) and not np.isfinite(category):
            msg = f"Encoded column {column.name!r} contains non-finite values."
            raise ValueError(msg)
        categories.append(category)

    all_strings = all(isinstance(value, str) for value in categories)
    all_numbers = all(isinstance(value, int | float | bool) for value in categories)
    if not all_strings and not all_numbers:
        msg = f"Encoded categorical column {column.name!r} mixes strings and numbers."
        raise TypeError(msg)
    return {"categories": sorted(categories)}  # ordered for scikit-learn


def _prepare_dpart_range(column: pd.Series, bound: DPartBound) -> DPartBound:
    """Validate a numeric bound against its data."""
    lower, upper = float(bound["min"]), float(bound["max"])
    values = column.to_numpy(dtype=float)
    # Rounding can put a converted value just beyond the stated range. For
    # example, MinMaxScaler can return 1.0000000000000002 instead of 1.
    tolerance = max(abs(lower), abs(upper), upper - lower, 1.0) * 1e-9
    outside = (values < lower - tolerance) | (values > upper + tolerance)
    if outside.any():
        invalid_values = sorted(np.unique(values[outside]).tolist())
        msg = (
            f"Encoded column {column.name!r} contains values {invalid_values} outside its bounds "
            f"[{lower}, {upper}]; impute or drop missing and unknown values before fitting."
        )
        raise ValueError(msg)

    if lower < upper:
        return {"min": lower, "max": upper}

    # DPart feeds these bounds to MinMaxScaler, which rejects an empty range.
    # Pad proportionally so the padding survives float64 for tiny and huge values
    padding = max(abs(lower), 1.0) * 1e-8
    padded_upper = lower + padding
    if np.isfinite(padded_upper) and padded_upper > lower:
        return {"min": lower, "max": padded_upper}

    padded_lower = lower - padding
    if np.isfinite(padded_lower) and padded_lower < lower:
        return {"min": padded_lower, "max": upper}

    msg = f"Could not construct finite DPart bounds for constant column {column.name!r}."
    raise ValueError(msg)


def _as_python_scalar(value: object) -> object:
    """Return a value NumPy types cannot smuggle past JSON serialization."""
    return value.item() if isinstance(value, np.generic) else value


def _is_constant(column: pd.Series) -> bool:
    """Return whether every value in a column is the same.

    Deliberately not ``nunique``: this runs once per encoded column and only needs to know
    whether a second distinct value exists. Missing values cannot reach here because
    ``_infer_dpart_bound`` rejects them first.
    """
    values = column.to_numpy()
    return bool(values.size) and bool((values == values[0]).all())


def get_bounds_from_preprocessor(encoded_data: pd.DataFrame, preprocessor: ColumnTransformer) -> dict[str, DPartBound]:
    """Return one bound per encoded output column, for providers that declare ``needs_bounds``.

    A continuously encoded column gets ``{"min", "max"}``; a discretely encoded one gets
    ``{"categories"}``. A fitted converter takes priority
    over the values present in the sample, because a small sample may not contain every allowed
    value. Encoded columns
    must not contain missing values: bounds cannot describe them, so impute or drop missing
    values before fitting a provider that needs bounds.

    A column holding a single repeated value is always described as one category. DPart bins
    numeric columns with scikit-learn's KBinsDiscretizer, which reports the edges
    ``[-inf, inf]`` for a constant column; sampling then draws ``np.random.uniform(-inf, inf)``
    and fails with "Range exceeds valid bounds". One category has the same information and
    round-trips correctly through DPart's OrdinalEncoder instead.
    """
    output_columns = list(preprocessor.get_feature_names_out())
    bounds = {column: _infer_dpart_bound(encoded_data[column]) for column in output_columns}

    for name, transformer, _ in preprocessor.transformers_:
        output_cols = output_columns[preprocessor.output_indices_[name]]
        if not output_cols:
            continue

        if isinstance(transformer, OrdinalEncoder):
            column_bounds = [{"categories": list(range(len(categories)))} for categories in transformer.categories_]
        elif isinstance(transformer, OneHotEncoder):
            column_bounds = [{"categories": [0, 1]} for _ in output_cols]
        elif isinstance(transformer, MinMaxScaler):
            lower, upper = transformer.feature_range
            column_bounds = [{"min": float(lower), "max": float(upper)} for _ in output_cols]
        elif isinstance(transformer, KBinsDiscretizer):
            column_bounds = [{"categories": list(range(int(n_bins)))} for n_bins in transformer.n_bins_]
        else:
            continue

        bounds.update(zip(output_cols, column_bounds, strict=True))

    return _finalize_bounds(encoded_data, bounds)


def get_domain_from_preprocessor(preprocessor: ColumnTransformer) -> dict[str, int]:
    """Generate a domain for each encoded column.

    Generating from the preprocessor and not the encoded sample ensures that rare values are still accounted for.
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


def _finalize_bounds(encoded_data: pd.DataFrame, bounds: dict[str, DPartBound]) -> dict[str, DPartBound]:
    """Validate numeric ranges and describe every constant column as a single category."""
    for column, bound in bounds.items():
        if "min" in bound:
            bounds[column] = _prepare_dpart_range(encoded_data[column], bound)
        else:
            _reject_codes_outside_categories(encoded_data[column], bound)

    for column in bounds:
        if _is_constant(encoded_data[column]):
            bounds[column] = {"categories": [_as_python_scalar(encoded_data[column].iloc[0])]}

    return bounds


def infer_bounds(encoded_data: pd.DataFrame) -> dict[str, DPartBound]:
    """Return one bound per column of an already-encoded dataframe, without a fitted converter.

    ``get_bounds_from_preprocessor`` should be preferred: a fitted converter knows the full allowed
    range, while a sample may not contain every value. Use this only when encoded data is available
    but its converter is not.
    """
    bounds = {column: _infer_dpart_bound(encoded_data[column]) for column in encoded_data.columns}
    return _finalize_bounds(encoded_data, bounds)
