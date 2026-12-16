# Domain file reference

The domain describes the dataset and the preprocessing configuration that will be applied.

**Default** gives the value used when a field is omitted. Fields are optional unless marked **Required**.

## features

**Type:** mapping from column names to `continuous`, `ordinal`, or `nominal`<br>
**Required:** Yes

Defines the type of each feature.

Here is an example:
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

Lists the labels for each categorical column. For an ordinal column, the list defines their order from lowest to highest. A missing or empty ordinal list is an error by default. A missing or empty nominal list uses the labels observed in the dataset. See [ordinal and nominal validation](#ordinal-and-nominal).

Here is an example:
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

Here is an example:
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

Here is an example:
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

Here is an example:
```json
{
  "preprocessing": {
    "ordinal": {"category_definition": "error", "unobserved_categories": "warn"},
    "nominal": {"category_definition": "warn", "unobserved_categories": "warn"},
    "continuous_binning": 16
  }
}
```

### ordinal and nominal

The `ordinal` and `nominal` objects configure validation of their respective column types. Both accept the following fields.

#### category_definition

**Type:** `error`, `warn`, or `ignore`<br>
**Default:** `error` for ordinal, `warn` for nominal

Sets the level of warning when values are sampled that are not defined in the domain file. `error` stops processing, `warn` logs a warning, and `ignore` suppresses the warning. For ordinal columns, this action also applies when the list is missing or empty. If set to `warn` or `ignore` for ordinal, the encoder uses lexicographic order.

#### unobserved_categories

**Type:** `error`, `warn`, or `ignore`<br>
**Default:** `warn`

Sets the level of warning when a category is absent from a sample. `error` stops processing, `warn` logs a warning, and `ignore` suppresses the warning. 
### continuous_binning

**Type:** integer ≥ `2`<br>
**Default:** `32`

Sets the requested number of bins for generators that bin continuous features. `features_bin_edges` takes precedence over `continuous_binning`.
