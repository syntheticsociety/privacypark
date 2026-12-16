# Workflow configuration file reference

The workflow configuration describes the modules that will be run, and their respective parameters. The configuration follows the yaml standard, and supports the following four top-level fields:
 - `settings`,
 - `dataset`,
 - `generators`, and
 - `modules`.

**Default** gives the value used when a field is omitted. Fields are optional unless marked **Required**.

## settings

`settings` sets parameters that are true throughout the execution.

Here is an example:
```yaml
settings:
  num_cpus: 4
  num_gpus: 0
  seed: 42
  deterministic: true
  modules:
    - modules.generation
  log_dir: ./logs/
  timeout: 300
  attempts: 1
```

### num_cpus

**Type:** integer ≥ `1`, or `null`<br>
**Default:** `null`

Set the number of CPU scheduling slot pool that the worker processes use. If null, the number of available threads is autodetected. If autodetection fails, 1 is used as fallback.

### num_gpus

**Type:** integer ≥ `0`, or `null`<br>
**Default:** `null`

Set the size of the CUDA device pool that the worker processes use. If null, the number of available CUDA devices is autodetected. Use 0 to explicitely disable.

### seed

**Type:** integer from `0` through `2^{32} - 1`, or `null`<br>
**Default:** `null`

`seed` provides a base seed. The actual used seed is based on thebase seed, repetition number, dataset filename stem, and, when applicable, the generation configuration. Sets Python, NumPy, and PyTorch RNGs where available. If null, the RNGs remain unseeded.

### deterministic

**Type:** boolean<br>
**Default:** `false`

With a seed, PrivacyPark enables deterministic cuDNN convolutions. Setting `deterministic: true` also requests deterministic algorithms for other PyTorch operations. PyTorch warns when one is unavailable. With `seed: null`, PrivacyPark skips these PyTorch settings. Provider-specific determinism options can still apply.

### modules

**Type:** module name (string), list of module names, or `null`<br>
**Default:** `[]`

Modules that will be executed, in order. Include `generation` or `modules.generation` to run generation.

### log_dir

**Type:** directory path (string)<br>
**Default:** `./logs/`

Directory for workflow logs. Relative paths resolve from the directory containing the workflow file.

### timeout

**Type:** integer ≥ `1` (seconds), or `null`<br>
**Default:** `3600`

Seconds a generator may run for once it starts, before it is stopped. null disables the timeout.

### attempts

**Type:** integer ≥ `1`<br>
**Default:** `3`

Total worker attempts per generator, repetition and sample. The number of attempts are maintained across privacypark invocations.

## dataset

`dataset` sets parameters concerning with the location of dataset and domain files. For multiple datasets, the filenames and domain files are matched based on order.


Here is an example:
```yaml
dataset:
  filename: ${config_dir:}/data/dataset.csv
  domain: ${config_dir:}/data/dataset_domain.json
```

### filename

**Type:** path or glob pattern (string), or a list of these<br>
**Required:** At least one matching dataset for generation.

path(s) to the dataset files in CSV format. Paths may be absolute or may use glob. ${config_dir:} expands to the location of the config file.

### domain

**Type:** path or glob pattern (string), or a list of these<br>
**Required:** One matching domain file per dataset.

path(s) to the dataset domain files in json format. See [domain file reference](reference_domain.md) for the syntax. Paths may be absolute or may use glob. ${config_dir:} expands to the directory of the config file.

## generators
**Type:** nonempty, single folder name as string<br>
**Required:** At least one named generator for generation.

`generators` contains generator configuration.

Here is an example:
```yaml
generators:
  tabular-baseline:
    model: realtabformer:tabular
    model_params:
      epochs: 10
    fit_params:
      n_critic: 0
    gen_params:
      gen_batch: 32
    gpu_share: 0.4
    timeout: 300
```

### model

**Type:** string in `provider:model` format<br>
**Required:** Yes, for each named generator.

Defines the synthetic generator model. See ==TODO: synthetic data generators overview== for an overview.

### model_params

**Type:** mapping<br>
**Default:** `{}`

Set the model specific parameters at creation time. See the respective models for options.

### fit_params

**Type:** mapping<br>
**Default:** `{}`

Set the model specific parameters at fit time. See the respective models for options.

### gen_params

**Type:** mapping<br>
**Default:** `{}`

Set the model specific parameters at gen time. See the respective models for options.

### gpu_share

**Type:** float from `0` to `1` inclusive, or `null`<br>
**Default:** `null`

Overwrites the GPU-share that the generator uses. If null, the provider's default share for that model is used.

### timeout

**Type:** integer ≥ `1` (seconds), or `null`<br>
**Default:** `null`

Per worker timeout in seconds. Overwrites the settings.timeout on a per-generator level. null sets the timeout to settings.

## modules

`modules` sets the module-specific parameters.

### generation

**Required:** A mapping when `settings.modules` selects generation. An empty mapping (`{}`) can be assigned to use the default values.

Here is an example:
```yaml
modules:
  generation:
    output_dir: ./generation/
    reps: 1
    synth_count: null
    sample_count: null
```

#### output_dir

**Type:** directory path (string)<br>
**Default:** `./generation/`

Directory for generation files. Relative paths resolve from the directory containing the workflow file.

#### reps

**Type:** integer ≥ `1`<br>
**Default:** `1`

The number of repetitions per dataset.

#### synth_count

**Type:** integer ≥ `0`, or `null`<br>
**Default:** `null`

The number of synthetically generated sample rows requested. null sets the target equal to the input sample count.

#### sample_count

**Type:** integer ≥ `1` up to the dataset’s row count, or `null`<br>
**Default:** `null`

The number of sample rows taken from the dataset. If null, each dataset will be sampled fully.
