# Workflow file reference

## Overview

The workflow file

### settings

`settings` sets parameters that are true throughout the execution.

#### num_cpus

**Type:** integer ≥ `0`, or `null`<br>
**Default:** `null`

Set the number of CPU scheduling slot pool that the worker processes use. If null, the number of available threads is autodetected. If autodetection fails, 1 is used as fallback.

#### num_gpus

**Type:** integer ≥ `0`, or `null`<br>
**Default:** `null`

Set the size of the CUDA device pool that the worker processes use. If null, the number of available CUDA devices is autodetected. Use 0 to explicitely disable.

#### seed

**Type:** integer from `0` through `2^{32} - 1`, or `null`<br>
**Default:** `null`

`seed` provides a base seed. The actual used seed is based on thebase seed, repetition number, dataset filename stem, and, when applicable, the generation configuration. Sets Python, NumPy, and PyTorch RNGs where available. If null, the RNGs remain unseeded.

#### deterministic

**Type:** boolean<br>
**Default:** `false`

Enables deterministic kernels for torch/cuDNN. Without them, jobs on the GPU may give different results, even for a fixed seed. Enabling comes with determinism for all supported kernels, at the cost of increased execution time.

#### modules

**Type:** module name (string), list of module names, or `null`<br>
**Default:** `[]`

Modules that will be executed, in order.

#### log_dir

**Type:** directory path (string), or `null`<br>
**Default:** `null`

The directory used for logs. If `null`, the defaults to `${workdir:}/logs/`. For each invocation of privacypark a log file will be created.

#### timeout

**Type:** integer ≥ `1` (seconds), or `null`<br>
**Default:** `3600`

Seconds a generator may run for once it starts, before it is stopped. null disables the timeout.

#### attempts

**Type:** integer ≥ `1`<br>
**Default:** `3`

Total worker attempts per generator, repetition and sample. The number of attempts are maintained across privacypark invocations.

### dataset

`dataset` sets parameters concerning with the location of dataset and domain files.

Example:
```yaml
dataset:
  filename: ${workdir:}/data/dataset.csv
  domain: ${workdir:}/data/dataset_domain.json
```

#### filename

**Type:** path or glob pattern (string), or a list of these<br>
**Default:** `[]`

path(s) to the dataset files in CSV format. Paths may be absolute or may use glob. ${workdir:} expands to the location of the config file.
# TODO: What are the path syntax

#### domain

**Type:** path or glob pattern (string), or a list of these<br>
**Default:** `[]`

path(s) to the dataset domain files in json format. See ==TODO: Domain JSON reference== for the syntax. Paths may be absolute or may use glob. ${workdir:} expands to the location of the config file.

### generators

`generators` contains generator configuration. Each generator must be given a nonempty, single folder name.

Example:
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
    num_gpus: 0.4
    timeout: 300
```

#### model

**Type:** string in `provider:model` format<br>
**Default:** Required

Defines the synthetic generator model. See ==TODO: synthetic data generators overview== for an overview.

#### model_params

**Type:** mapping<br>
**Default:** `{}`

Set the model specific parameters at creation time. See the respective models for options.

#### fit_params

**Type:** mapping<br>
**Default:** `{}`

Set the model specific parameters at fit time. See the respective models for options.

#### gen_params

**Type:** mapping<br>
**Default:** `{}`

Set the model specific parameters at gen time. See the respective models for options.

#### num_gpus

**Type:** float from `0` to `1` inclusive, or `null`<br>
**Default:** `null`

Overwrites the GPU-share that the generator uses. If null, the default amount is used.

#### timeout

**Type:** integer ≥ `1` (seconds), or `null`<br>
**Default:** `null`

Timeout in seconds. Overwrites the settings.timeout on a per-generator level. null sets the timeout to settings.timeout.

### modules

`modules` sets the module-specific parameters.

#### generation

Example:
```yaml
modules:
  generation:
    output_path: ${workdir:}/generation/
    reps: 1
    synth_count: null
    sample_count: null
```

##### output_path

**Type:** directory path (string)<br>
**Default:** `./evaluation/`

Directory used for the generation files.

##### reps

**Type:** integer ≥ `1`<br>
**Default:** `1`

The number of repetitions per dataset.

##### synth_count

**Type:** integer ≥ `0`, or `null`<br>
**Default:** `null`

The number of synthetically generated sample rows requested. null sets the target equal to the input sample count.

##### sample_count

**Type:** integer ≥ `1` up to the dataset’s row count, or `null`<br>
**Default:** `null`

The number of sample rows taken from the dataset. If null, each dataset will be sampled fully.
