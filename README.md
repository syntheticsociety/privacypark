# PrivacyPark

**PrivacyPark** is a Python framework for evaluating and comparing different privacy-preserving data generation techniques. It provides a flexible environment for running experiments with various synthetic data generators and privacy evaluation metrics.

## Features

- **Modular Architecture**: Core modules for workflow management, generators, and privacy evaluation
- **Multiple Generators**: Support for various synthetic data generators in isolated environments
- **Privacy Attacks**: Built-in membership inference and attribute inference attack modules
- **Distributed Processing**: Ray-based parallel execution for scalable experiments across multiple CPUs/GPUs
- **Extensible Framework**: Easy to add new generators, attacks, and evaluation metrics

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
> - default: For core packages, as well as for builtin and RAP-based generators
> - env-sdv: For SDV-based generators
> - env-synthcity: For SynthCity-based generators
> - env-dpart: For DPart-based generators
> - env-ctabgan: For CTAB-GAN+ with differential privacy
> - env-privatepgm: For Private-PGM models
> - env-tablediffusion: For TableDiffusion models
> - env-tests: For running tests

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
pixi run python -m privacypark -c example-workflow/workflow.yaml
```

## Configuration

The `workflow.yaml` file is the main configuration file, structured as follows:

### Settings

```yaml
settings:
  seed: 12345678
  modules:
    - modules.evaluation
    - modules.membership_inference
```

- `seed`: Random seed for reproducibility
- `modules`: List of modules to run

### Dataset

```yaml
dataset:
  filename: ${workdir:}/data/df.csv
  secret_attr: SECRET-ATTR
  secret_val: 1
  domain: ${workdir:}/data/df-domain.json
```

- `filename`: Path to the input dataset(s) (use wildcard (*) for multiple files)
- `secret_attr`: Attribute containing sensitive information
- `secret_val`: Value of the sensitive attribute to protect
- `domain`: Path to the domain specification file(s) (if multiple input dataset, ensure the domains match the same order)

### Generators

```yaml
generators:
  # Built-in resampling generator
  nonprivate:
    model: builtin:resample
    gen_params:
      replace: true

  # Models from SDV (requires env-sdv environment)
  sdv-copula:
    model: sdv:GaussianCopulaSynthesizer
    runtime_env: {"pixi": {"env": "env-sdv"}}

  # Models from SynthCity (requires env-synthcity environment)
  synthcity-privbayes:
    model: synthcity:privbayes
    model_params:
      epsilon: 0.1
    runtime_env: {"pixi": {"env": "env-synthcity"}}

  # Differentially private histograms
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
| PrivatePGM | AIM | ppgm:aim | epsilon, delta (model_params) |
| PrivatePGM | MST | ppgm:mst | epsilon, delta (model_params) |
| dpart | Independent | dpart:independent | - |
| dpart | PrivBayes | dpart:privbayes | epsilon (model_params) |
| dpart | DPSynthpop | dpart:dpsynthpop | epsilon (model_params) |
| CTAB-GAN | CTAB-GAN+ DP | ctabgan:ctabganplusdp | eps, delta (fit_params) |
| TableDiffusion | TableDiffusion | tablediffusion:tablediffusion | epsilon_target, delta (model_params) |
| TabPFN | TabPFN | tabpfn:tabpfn_unsupervised | - |

### Modules Configuration

```yaml
modules:
  evaluation:
    reps: 1  # number of repetitions
    symlink_orig: false  # symlink vs. copy original data
    orig_count: 1000  # samples from original dataset (null for all)
    synth_count: 1000  # samples to generate
    output_path: ${workdir:}/evaluation/
  
  membership_inference:
    reps: 3  # number of attack repetitions 
    target_size: 200  # size of the target dataset
    synth_count: 1000  # samples to generate for the attack
    output_path: ${workdir:}/mia/
    classifier:
      name: sklearn.ensemble.RandomForestClassifier
      params:
        n_estimators: 100
```

## Architecture

PrivacyPark follows a modular architecture:

- **Core**: Central framework for registry, workflow execution, and configuration
- **Generators**: Synthetic data generators with standardized interfaces
- **Modules**: Privacy attacks and evaluation metrics
- **Datatypes**: Configuration and domain specifications
- **Utils**: Common utilities for logging, randomization, etc.

## Troubleshooting

- **Supported OS and libraries:** PrivacyPark has been tested on macOS and GNU/Linux, with GPU support on GNU/Linux with CUDA. Some generators may not work on macOS.
- **Environment compatibility:** All environments use Python 3.10 and Ray 2.41.0 for compatibility.
- **CUDA Issues:** If you encounter CUDA errors, check the compatibility of PyTorch/TensorFlow with your CUDA version and test that the CUDA version is correctly installed. You can test CUDA with the following command:
  ```bash
  pixi run -e [ENVIRONMENT NAME] python -c "import torch; print(torch.cuda.is_available())"
  ```
- **PyKeOps:** If you encounter compilation issues with PyKeOps using synthcity (including in the logs), ensure you have `nvidia-cuda-toolkit` installed and try running the following commands to compile PyKeOps kernels for all your CUDA devices:
  ```bash
  pixi synthcity-compile-pykeops
  pixi synthcity-test-pykeops
  ```

- **TabPFN:** To run TabPFN, you first need to get access to the model through HuggingFace, as per original developers [instructions][https://github.com/PriorLabs/tabpfn]. You'll need a HuggingFace account. 
  1. Accept the model's [license terms][https://huggingface.co/Prior-Labs/tabpfn_2_5].
  2. Create an access token in your HuggingFace account, in read mode. 
  3. In terminal, run 
      ```bash
      pixi global install huggingface_hub
      hf auth login
      ```
      and follow the instructions. You'll be prompted to copy the access token from HuggingFace.

  4. You should now be able to run TabPFN!


## Contributing

We welcome contributions to PrivacyPark! Please follow these steps:

1. Fork the repository
2. Create a new branch for your feature or bug fix
3. Make your changes with clear commit messages
4. Push your changes and create a pull request

Before submitting, please ensure that tests are running, and add new tests to capture your changes.

```bash
pixi run pytest
```

## License

privacypark is released under the Apache License 2.0. See LICENSES/Apache-2.0.txt for the full text.

## Support

- Check the [GitHub Issues](https://github.com/synthetic-society/privacypark/issues) for existing problems or report a new one
- Contact luc.rocher@oii.ox.ac.uk for assistance
