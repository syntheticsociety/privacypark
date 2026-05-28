# PrivacyPark

**PrivacyPark** is a Python framework for evaluating and comparing privacy-preserving synthetic data generators in isolated environments. It provides a flexible environment for running experiments with synthetic data generators and privacy evaluation metrics.

## Features

- **Workflow-Based Generation**: YAML workflows configure datasets, domains, repetitions, and generators
- **Multiple Generators**: Support for several synthetic data generator families in isolated environments
- **Subprocess Isolation**: Generator workers run through pixi-backed subprocesses, each with their own dependencies
- **Resource Scheduling**: Async CPU/GPU resource scheduling with fractional GPU assignment

## Prerequisites

Before installing PrivacyPark, ensure you have:

- [pixi](https://pixi.sh/latest/) package manager
- Git
- For GPU support: CUDA drivers

## Installation

### Development Installation

```bash
git clone https://github.com/synthetic-society/privacypark.git
cd privacypark
pixi install --frozen --all
```

> [!NOTE]
> Pixi creates separate Python environments for packages with incompatible dependencies:
> - default: For core packages, as well as builtin and RAP-based generators
> - env-tests: For first-party tests
> - env-sdv: For SDV-based generators
> - env-synthcity: For SynthCity-based generators
> - env-dpart: For DPart-based generators
> - env-ctabgan: For CTAB-GAN+ with differential privacy
> - env-privatepgm: For Private-PGM models
> - env-tablediffusion: For TableDiffusion models
> - env-tabpfn: For TabPFN models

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
pixi run privacypark -c example-workflow/workflow.yaml
```

## Configuration

The `workflow.yaml` file is the main configuration file, structured as follows:

### Settings

```yaml
settings:
  seed: 12345678
  modules:
    - modules.generation
```

- `seed`: Random seed for reproducibility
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
    "missing_ordinal_categories": "ignore",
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
| dpart | Independent | dpart:independent | - |
| dpart | PrivBayes | dpart:privbayes | epsilon (model_params) |
| dpart | DPSynthpop | dpart:dpsynthpop | epsilon (model_params) |
| CTAB-GAN | CTAB-GAN+ DP | ctabgan:ctabganplusdp | eps, delta (fit_params) |
| TableDiffusion | TableDiffusion | tablediffusion:tablediffusion | epsilon_target, delta (model_params) |
| TabPFN | TabPFN | tabpfn:tabpfn_unsupervised | - |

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
  rep=0/
    df.sample.csv
    df.sample.csv.json
    model=<generator-name>/
      df.sample.encoded.parquet
      df.sample.synthetic.csv
```

Sample files are symlinked to the source dataset when `sample_count` is `null`; otherwise a CSV sample is written.

## Architecture

PrivacyPark follows a subprocess-based architecture:

- **Core**: Central framework for registry, workflow execution, and configuration
- **Generators**: Provider registry, preprocessing, worker command construction, and actor adapters
- **Modules**: First-party workflow modules; currently `modules.generation`
- **Datatypes**: Configuration and domain specifications
- **Utils**: Checkpointing, seeding, pixi command helpers, stream parsing, and resource scheduling
- **UI**: Textual progress and runtime monitor

## Troubleshooting

- **Supported OS and libraries:** PrivacyPark has been tested on macOS and GNU/Linux, with GPU support on GNU/Linux
  with CUDA. Some generators may not work on macOS.
- **Environment compatibility:** Core/default/test environments use Python 3.14. Most provider environments use
  Python 3.10 because their dependencies are incompatible with each other.
- **CUDA Issues:** If you encounter CUDA errors, check the compatibility of PyTorch/TensorFlow with your CUDA version
  and test that the CUDA version is correctly installed. You can test CUDA with the following command:
  ```bash
  pixi run -e [ENVIRONMENT NAME] python -c "import torch; print(torch.cuda.is_available())"
  ```
- **PyKeOps:** If you encounter compilation issues with PyKeOps using synthcity, ensure you have
  `nvidia-cuda-toolkit` installed and try running the following commands to compile PyKeOps kernels for all your CUDA
  devices:
  ```bash
  pixi synthcity-compile-pykeops
  pixi synthcity-test-pykeops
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
      pixi run download-tabpfn-models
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
pixi run test-vendors
```

## License

privacypark is released under the Apache License 2.0. See LICENSES/Apache-2.0.txt for the full text.

## Support

- Check the [GitHub Issues](https://github.com/synthetic-society/privacypark/issues) for existing problems or report a
  new one
- Contact luc.rocher@oii.ox.ac.uk for assistance
