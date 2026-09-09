# PrivacyPark

**PrivacyPark** is a Python framework for evaluating and comparing privacy-preserving synthetic data generators in isolated environments. It provides a flexible environment for running experiments with synthetic data generators and privacy evaluation metrics.

## Features

- **Workflow-Based Generation**: YAML workflows configure datasets, domains, repetitions, and generators
- **Multiple Generators**: Support for several synthetic data generator families in isolated environments
- **Subprocess Isolation**: Generator workers run through pixi-backed subprocesses, each with their own dependencies
- **Resource Scheduling**: Async CPU/GPU resource scheduling with fractional GPU assignment

## Prerequisites

Before installing PrivacyPark, ensure you have:

- [pixi](https://pixi.prefix.dev/latest/) package manager
- Git
- For GPU support: a CUDA driver (13+) on Linux x86-64

## Installation

### Development Installation

```bash
git clone https://github.com/synthetic-society/privacypark.git
cd privacypark
pixi install --frozen
```

> [!NOTE]
> By default, this installs the CPU-only `default` environment. Pixi installs other environments when they are first used. Run `pixi info` to list every environment, and `pixi task list` to see the tasks each one provides.
>
> Each CUDA provider environment has a `-cpu` version with CPU-only PyTorch or JAX. PrivacyPark selects it automatically when no GPU is available.
>
> To install a specific environment ahead of time, run `pixi install --frozen -e <environment>`.

## Usage

### Creating a Workflow

1. Create a new directory for your workflow
2. Add your data files and a configuration file (workflow.yaml)
3. Run the workflow using pixi

### Example Folder Structure

```
example-workflow/
  workflow.yaml
  data/
    df.csv
    df-domain.json
```

### Running a Workflow

```bash
pixi run privacypark example-workflow/workflow.yaml
```

The `default` environment only orchestrates: every model runs in its own provider environment, so there is
nothing to switch between on a GPU machine. GPUs are detected from the driver (`nvidia-smi`), narrowed to
whatever `CUDA_VISIBLE_DEVICES` exposes, and each provider is then dispatched to its CUDA environment, or
to its CPU-only one when the machine has no GPU. Set `settings.num_gpus` in the workflow file to override
the detected count (`0` disables GPUs entirely).

## Configuration

The `workflow.yaml` file is the main configuration file, structured as follows:

### Settings

```yaml
settings:
  num_cpus: null  # null auto-detects the available CPUs
  num_gpus: null  # null auto-detects CUDA GPUs; use 0 to disable GPU scheduling
  seed: 12345678
  deterministic: false  # opt-in deterministic GPU kernels (slower)
  timeout: 3600  # seconds a generator may run once started (use null to wait forever)
  modules:
    - modules.generation
```

- `num_cpus`: CPUs available to generator workers. Setting it to`null` uses all available CPUs.
- `num_gpus`: CUDA GPUs available to generator workers. Setting it to `null` uses every visible GPU; set to `0` to disable GPU
  scheduling, or an integer to override the detected count.
- `seed`: Random seed for reproducibility. Use `null` to leave every run unseeded.
- `deterministic`: Run GPU kernels deterministically (torch/cuDNN, and XLA for private-PGM), trading
  speed for reproducibility. See [Reproducibility](#reproducibility).
- `timeout`: Maximum duration (in seconds) a single generator may run for. Defaults to one hour. Set it to `null` to let generators run for as long as needed. Individual generators can override it with their own `timeout` field.
- `modules`: List of modules to run. The code currently supports `modules.generation`.

### Dataset

```yaml
dataset:
  filename: ${workdir:}/data/df.csv
  domain: ${workdir:}/data/df-domain.json
```

- `filename`: Path to the input dataset(s) (use wildcard (*) for multiple files)
- `domain`: Path to the domain specification file(s). For multiple input datasets, ensure the domains match the same order.

### Domain

Domain files describe the columns in each dataset:

```json
{
  "features": {
    "age": "continuous",
    "education": "ordinal",
    "occupation": "nominal"
  },
  "features_categories": {
    "education": ["primary", "secondary", "university"]
  },
  "preprocessing": {
    "missing_ordinal_categories": "warn",
    "missing_ordinal_categories_in_data": "error",
    "continuous_binning": 32
  }
}
```

Feature types are `continuous`, `ordinal`, and `nominal`. `features_categories` is required for ordinal features
when category ordering must be enforced.

### Generators

```yaml
generators:
  # Built-in resampling generator
  nonprivate:
    model: builtin:resample
    gen_params:
      replace: true

  # Models from SDV
  sdv-copula:
    model: sdv:GaussianCopulaSynthesizer

  # Models from SynthCity
  synthcity-privbayes:
    model: synthcity:privbayes
    model_params:
      epsilon: 0.1

  # Differentially-private RAP model
  rap-dp:
    model: rap:rapsoftmax
    fit_params:
      epsilon: 1.0
      T: 200

  # num_gpus can also override the provider's default GPU requirements: 0 switches to
  # a CPU environment, and 1 reserves a whole GPU
  synthcity-privbayes-cpu:
    model: synthcity:privbayes
    num_gpus: 0

  # timeout (in seconds) overrides settings.timeout for one generator
  synthcity-ddpm:
    model: synthcity:ddpm
    timeout: 43200
```

### Supported Generators

| Provider | Generator | Naming | Privacy Parameters |
|----------|-----------|--------|-------------------|
| builtin | Head | builtin:head | - |
| builtin | Resample | builtin:resample | - |
| builtin | Independent Histograms | builtin:indhist | - |
| RAP | RAP | rap:rap | - |
| RAP | RAP-DP | rap:rapsoftmax | epsilon (fit_params) |
| SDV | CTGAN | sdv:CTGANSynthesizer | - |
| SDV | GaussianCopula | sdv:GaussianCopulaSynthesizer | - |
| SDV | TVAE | sdv:TVAESynthesizer | - |
| SDV | CopulaGAN | sdv:CopulaGANSynthesizer | - |
| SDV | (any other model) | sdv:<model> | - |
| synthcity | PrivBayes | synthcity:privbayes | epsilon (model_params) |
| synthcity | PATEGAN | synthcity:pategan | - |
| synthcity | CTGAN | synthcity:ctgan | - |
| synthcity | RTVAE | synthcity:rtvae | - |
| synthcity | GReaT | synthcity:great | - |
| synthcity | (any other model) | synthcity:<model> | - |
| PrivatePGM | AIM | privatepgm:aim | epsilon, delta (model_params) |
| PrivatePGM | MST | privatepgm:mst | epsilon, delta (model_params) |
| dpart | Independent | dpart:independent | epsilon (model_params) |
| dpart | PrivBayes | dpart:privbayes | epsilon (model_params) |
| dpart | DPSynthpop | dpart:dpsynthpop | epsilon (model_params) |
| CTAB-GAN | CTAB-GAN+ | ctabgan:ctabganplus | - |
| TableDiffusion | TableDiffusion | tablediffusion:tablediffusion | epsilon_target, delta (model_params) |
| TabPFN | TabPFN | tabpfn:tabpfn_unsupervised | - |
| dpmm | AIM | dpmm:aim | epsilon, delta (model_params) |
| dpmm | MST | dpmm:mst | epsilon, delta (model_params) |
| dpmm | PrivBayes | dpmm:privbayes | epsilon, delta (model_params) |
| RAP++ | RAP++ | rappp:rappp | epsilon (fit_params) |
| Synthyverse | arf, cdtd, ctgan, smote, synthpop, tabcascade, tabddpm, tabdiff, tabsyn, tvae, univariate, xgbddpm, xgbdiffusion | synthyverse:<model> | - |
| MOSTLY AI | TabularARGN | mostlyai:argn | differential_privacy (model_params) |
| MOSTLY AI | LanguageModel | mostlyai:lm | differential_privacy (model_params) |
| be-great | GReaT | begreat:great | - |
| REaLTabFormer | REaLTabFormer | realtabformer:tabular | - |

### Modules Configuration

```yaml
modules:
  generation:
    reps: 3  # number of independent repetitions
    sample_count: null  # rows sampled from each input dataset; null means all rows
    synth_count: 1000  # synthetic rows to generate per sample and generator
    output_path: ${workdir:}/generation/
```

### Output Layout

For each repetition, `modules.generation` creates:

```text
generation/
  workflow.manifest.json
  rep=0/
    df.sample.csv
    df.sample.csv.json
    model=<generator-name>/
      df.sample.encoded.parquet
      df.sample.synthetic.csv
      df.sample.profile.json
```

Sample files are symlinked to the source dataset when `sample_count` is `null`; otherwise a CSV sample is written. Each run also writes a `*.profile.json` summary with status, outcome, timings, and resource usage. You can run `scripts/summarize_profiles.py` to aggregate them.

A small manifest file will be created in the output directory to record the configuration used for the run, to detect when the config has changed and prevent mixing results from different configurations. When the configuration changes, the CLI shows a diff and asks `Override the manifest and continue? [y/N]`. Pass `--force` to override the manifest and continue without prompting.

## Reproducibility

Setting `settings.seed` gives every run a seed derived from the workflow seed, the repetition, the generator name, and the sample file, so two runs of the same workflow output the same synthetic files while repetitions stay independent.

Some providers need more:

- `numpy.random.seed` only seeds numpy's *legacy* global; a library calling
  `numpy.random.default_rng()` (synthcity in
  `plugins/core/distribution.py`, diffprivlib in several mechanisms).
- synthcity's `Plugin.fit` re-seeds `random`, numpy and pytorch from the plugin's own `random_state`
  (default `0`), so we also pass the run seed in as `random_state`.
- diffprivlib, which is used by dpart's `dpsynthpop`, draws its DP noise from `secrets` (a better source of randomness for production use), which cannot be seeded. Because privacypark is a benchmark, our dpart actor replaces that noise with a PRNG derived from our seed.
- SDV seeds its sampling from a hard-coded constant (`FIXED_RNG_SEED`) unless a random state is
set. Every repetition would return the same rows and for GaussianCopula, whose fit is
  deterministic, the entire run.

The host machine is another source of nondeterminism, so a seeded run pins the worker's
environment: `PYTHONHASHSEED` is set from the run seed (overriding CI runners that export
`PYTHONHASHSEED=random`), and `OMP_NUM_THREADS` and the MKL, OpenBLAS and NumExpr equivalents
are set to the CPUs reserved for the worker, because BLAS and torch results depend on the
thread count.

GPU execution is an additional source: parallel floating-point operations can accumulate in a
different order on every run. `settings.deterministic: true` selects deterministic torch/cuDNN
kernels and, for private-PGM, excludes nondeterministic XLA ops and disables XLA autotuning. This
is slower, but two runs of the same workflow then produce the same synthetic files.

`dpmm` draws DP noise samples through [opendp](https://github.com/opendp/opendp), which reads
the operating system's entropy source. The model pipeline itself accepts ``random_state``, but
the DP noise samples cannot be seeded, so two runs of dpmm will always differ.


## Architecture

PrivacyPark follows a subprocess-based architecture:

- **Core**: Central framework for registry, workflow execution, and configuration
- **Generators**: Provider registry, preprocessing, worker command construction, and actor adapters
- **Modules**: First-party workflow modules; currently `modules.generation`
- **Datatypes**: Configuration and domain specifications
- **Utils**: Checkpointing, seeding, pixi command helpers, stream parsing, and resource scheduling
- **UI**: Textual progress and runtime monitor

## Troubleshooting

- **Supported systems:** The CPU environments support Linux x86-64 and ARM64. CUDA environments require Linux
  x86-64 and a CUDA 13-compatible driver.
- **Environment compatibility:** Provider environments target a range of Python versions (3.10–3.14). The default and test environments use Python 3.14.
- **CUDA Issues:** If you encounter CUDA errors, check the compatibility of PyTorch/TensorFlow with your CUDA version
  and test that the CUDA version is correctly installed. You can test CUDA with the following command:
  ```bash
  pixi run -e env-rap python -c "import torch; print(torch.cuda.is_available())"
  ```
- **PyKeOps:** If you encounter compilation issues with PyKeOps using synthcity, ensure you have
  `nvidia-cuda-toolkit` installed and try running the following commands to compile PyKeOps kernels for all your CUDA
  devices:
  ```bash
  pixi run -e env-synthcity synthcity-compile-pykeops
  pixi run -e env-synthcity synthcity-test-pykeops
  ```

- **TabPFN:** To run TabPFN, you first need to get access to the model through HuggingFace, as per the original
  developers' [instructions](https://github.com/PriorLabs/tabpfn). You'll need a HuggingFace account.
  1. Accept the model's [license terms](https://huggingface.co/Prior-Labs/tabpfn_2_5).
  2. Create an access token in your HuggingFace account, in read mode.
  3. In terminal, run
      ```bash
      pixi global install huggingface_hub
      hf auth login
      ```
      and follow the instructions. You'll be prompted to copy the access token from HuggingFace.

  4. (Optional) Download the TabPFN models for offline use:
      ```bash
      pixi run download-models
      ```

  5. You should now be able to run TabPFN!


## Contributing

We welcome contributions to PrivacyPark! Please follow these steps:

1. Fork the repository
2. Create a new branch for your feature or bug fix
3. Make your changes with clear commit messages
4. Push your changes and create a pull request

Before submitting, please ensure that tests are running, and add new tests to capture your changes.

```bash
pixi run test-cpu
pixi run test-vendors  # run generator tests (slow) on CPU
```

## License

privacypark is released under the Apache License 2.0. See LICENSES/Apache-2.0.txt for the full text.

## Support

- Check the [GitHub Issues](https://github.com/synthetic-society/privacypark/issues) for existing problems or report a
  new one
- Contact luc.rocher@oii.ox.ac.uk for assistance
