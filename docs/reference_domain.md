# Domain file reference

The domain describes the dataset and the preprocessing configuration that will be applied.

**Default** gives the value used when a field is omitted. Fields are optional unless marked **Required**.

## features

**Type:** mapping from column names to `continuous`, `ordinal`, or `nominal`<br>
**Required:** Yes

Defines the type of each feature.

Example:
```json
{
  "features": {
    "age": "continuous",
    "sleep_quality": "ordinal",
    "gender": "nominal"
  }
}
```

## features_categories

**Type:** mapping from column names to category lists, or `null`<br>
**Default:** `{}`

Specifies the categories for categorical features. For ordinal categories are described from 'low' to 'high'. If a nominal feature is not specified, the categories observed in the dataset are used. If an ordinal feature is not specified, the lexicographic order of categories is used. See also: [`missing_ordinal_categories`](#missing_ordinal_categories) and [`missing_ordinal_categories_in_data`](#missing_ordinal_categories_in_data).

Example:
```json
{
  "features_categories": {
    "sleep_quality": ["poor", "fair", "good"]
  }
}
```

## features_bounds

**Type:** mapping from continuous column names to `[min, max]` pairs, or `null`<br>
**Default:** `{}`

Specifies the inclusive finite minimum and maximum for continuous features. If for a continuous feature neither bounds nor bin edges are supplied, the observed minimum and maximum values are used as bounds.

Example:
```json
{
  "features_bounds": {
    "age": [0, 100] 
  }
}
```

## features_bin_edges

**Type:** mapping from continuous column names to lists of bin edges, or `null`<br>
**Default:** `{}`

Specifies the boundaries used when a generator groups a continuous feature into bins. Edges must be finite and strictly increasing. When both `features_bounds` and `features_bin_edges` are supplied, the minimum and maximum must be consistent across entries. Takes precedence over `continuous_binning`.

Example:
```json
{
  "features_bin_edges": {
    "age": [0, 18, 65, 100]
  }
}
```

## preprocessing

**Type:** mapping<br>
**Default:** `{}`

Defines the preprocessing behaviour.

Example:
```json
{
  "preprocessing": {
    "missing_ordinal_categories": "error",
    "missing_ordinal_categories_in_data": "warn",
    "continuous_binning": 16
  }
}
```

### missing_ordinal_categories

**Type:** `warn`, `error`, or `ignore`<br>
**Default:** `warn`

Controls what happens when a column is marked ordinal, but the corresponding `features_categories` is not defined. `error` stops the processing, `warn` produces a warning in the log. 


### missing_ordinal_categories_in_data

**Type:** `warn`, `error`, or `ignore`<br>
**Default:** `error`

Controls  happens when for a ordinal or nominal feature:
- a value is observed which was not defined in `features_categories`,
- a category was defined in `features_categories`, yet is not observed.


| Condition | error (default) | warn | ignore |
|---|---|---|---|
| observed, undefined | Raise an error | Warn | Continue silently |
| unobserved, defined | Warn | Warn | Continue silently |


### continuous_binning

**Type:** integer ≥ `2`<br>
**Default:** `32`

Sets the requested number of bins for generators that bin continuous features. `features_bin_edges` takes precedence over `continuous_binning`.
