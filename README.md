**privacypark** is a Python tool for evaluating and comparing different privacy-preserving data generation techniques. It provides a flexible framework for running experiments with various synthetic data generators (in isolation) and evaluation metrics.

## Features

- Support for multiple synthetic data generators (in their own separated Python environment)
- Customizable evaluation modules
- Easy-to-use configuration system
- HPC and parallel processing

## Prerequisites

Before installing privacypark, ensure you have the following:

- [pixi](https://pixi.sh/latest/) package manager
- Git

## Installation

### Development installation

To install privacypark for development, follow these steps:

```bash
git clone https://github.com/synthetic-society/privacypark.git
cd privacypark
pixi install --all
```

> [!NOTE]
> pixi will automatically create separate environments for two packages (sdv and synthcity) that have incompatible dependencies. The environments are called: env-sdv and env-synthcity, and must be specified in the workflow file.

### Production installation

Not yet implemented.

## Usage

Here's a quick example to start using privacypark:

1. Create a new directory for your workflow.
2. Add your data files and a configuration file (workflow.yaml) to this directory.
3. Run the workflow

### Folder structure

```
example-workflow/
  workflow.yaml
  data/
    df.csv
    df-domain.json
```

### Running a workflow

To run a workflow, use the following command:

```bash
pixi run python -m privacypark -c example-workflow/workflow.yaml
```

## Configuration

The `workflow.yaml` file is the main configuration file for privacypark. It consists of several sections:

### Settings

```yaml
settings:
  nprocs: 2
  seed: 12345678
  modules:
    - modules.evaluation
```

- `nprocs`: Number of processes to use for parallel execution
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

- `filename`: Path to the input dataset
- `secret_attr`: Name of the attribute containing sensitive information
- `secret_val`: Value of the sensitive attribute to protect
- `domain`: Path to the domain specification file

### Generators

```yaml
generators:
  # Built-in resampling generator
  nonprivate:
    model: builtin:resample
    gen_params:
      replace: true

  # Gaussian copula and CTGAN from SDV
  sdv-copula:
    model: sdv:GaussianCopulaSynthesizer
    runtime_env: {"pixi": {"env": "env-sdv"}}
  sdv-ctgan:
    model: sdv:CTGANSynthesizer
    runtime_env: {"pixi": {"env": "env-sdv"}}

  # PrivBayes from SynthCity
  synthcity-privbayes:
    model: synthcity:privbayes
    runtime_env: {"pixi": {"env": "env-synthcity"}}

  # ... other generators ...
```

Examples of generators included:

| Module | Generator | Naming | Key parameters |
|--------|-----------|--------| ---------------|
| RAP    | RAP       | rap:rap | |
| RAP    | RAP-DP    | rap:rapsoftmax | epsilon (fit_params) |
| SDV    | CTGAN     | sdv:CTGANSynthesizer | |
| SDV    | Gaussian Copula | sdv:GaussianCopulaSynthesizer | |
| SDV    | TVAE | sdv:TVAESynthesizer | |
| SDV    | Copula GAN | sdv:CopulaGANSynthesizer | |
| synthcity | Bayesian Network (pgmpy) | synthcity:bayesian_network | |
| synthcity | PrivBayes | synthcity:privbayes | epsilon (model_params) |
| synthcity | ADS-GAN | synthcity:adsgan | |
| synthcity | PATE-GAN | synthcity:pategan | |
| synthcity | DP-GAN | synthcity:dpgan | |
| synthcity | CTGAN | synthcity:ctgan | |
| synthcity | TVAE | synthcity:tvae | |
| synthcity | RTVAE | synthcity:rtvae | |
| synthcity | GOGGLE | synthcity:goggle | |
| synthcity | TabDDPM | synthcity:ddpm | |
| synthcity | Adversarial Random Forests  | synthcity:arfpy | |
| Private PGM | AIM | ppgm:aim | epsilon, delta (model_params) |
| Private PGM | MST | ppgm:mst | epsilon, delta (model_params) |
| dpart | privbayes | dpart:privbayes | epsilon (model_params) |
| dpart | synthpop | dpart:synthpop | epsilon (model_params) |
| dpart | independent | dpart:independent | |
| CTAB-GAN | CTAB-GAN+ DP | ctabgan:ctabganplusdp | clip_coeff, sigma (model_params) |


This section defines the evaluation parameters and methods.

### Modules

```yaml
modules:
  evaluation:
    reps: 1  # number of repetitions
    symlink_orig: false  # symlink the original sample dataset in each synthetic folder (false to copy)
    orig_count: 1000  # number of samples to use from the original dataset (null to use all)
    synth_count: 1000  # number of samples to generate (null to use the same as the original dataset)
    output_path: ${workdir:}/evaluation/
```

This section configures the evaluation module settings.

## Troubleshooting

- **Supported OS and libraries:** privacypark has been tested on macOS and GNU/Linux, and currently supports GNU/Linux with CUDA. You may have to modify the dependencies in pyproject.toml in order to make it run in your system. 
- **Adding new environments:** privacypark uses ray for multiprocessing, which requires each Python/conda/pixi environment to have the same Python version and ray version as the main environment. At the moment, each environment should therefore run Python 3.10 and ray 2.40.0.

## Contributing

We welcome contributions to privacypark! Please follow these steps to contribute:

1. Fork the repository
2. Create a new branch for your feature or bug fix
3. Make your changes and commit them with a clear commit message
4. Push your changes to your fork
5. Create a pull request to the main repository

For more detailed guidelines, please see our CONTRIBUTING.md file.

## License

privacypark is released under the Apache License 2.0. See LICENSES/Apache-2.0.txt for the full text. Additional support and details are available for commercial uses.

## Support

If you encounter any issues or have questions about privacypark, please:

- Check the [GitHub Issues](https://github.com/synthetic-society/privacypark/issues) for existing problems or to report a new one.
- Contact the maintainers at x@y where x=luc.rocher and y=oii.ox.ac.uk for further assistance.