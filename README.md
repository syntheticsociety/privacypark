# PrivacyPark

**PrivacyPark** is a Python framework for evaluating and comparing privacy-preserving synthetic data generators in isolated environments. It provides a flexible environment for running experiments with synthetic data generators and privacy evaluation metrics.


## Features

- **Workflow-Based Generation**: YAML workflows configure datasets, domains, repetitions, and generators
- **Multiple Generators**: Support for several synthetic data generator families in isolated environments
- **Subprocess Isolation**: Generator workers run through pixi-backed subprocesses, each with their own dependencies
- **Resource Scheduling**: Async CPU/GPU resource scheduling with fractional GPU assignment


## Getting started

Follow [Generate your first synthetic dataset](docs/tutorial_synthetic-data-generation.md) to get started with PrivacyPark.
For a list of available providers and generators, see the [Catalogue of providers and generators](docs/reference_provider_catalogue.md).


## Architecture

PrivacyPark follows a subprocess-based architecture:

- **Core**: Central framework for registry, workflow execution, and configuration
- **Generators**: Provider registry, preprocessing, worker command construction, and actor adapters
- **Modules**: First-party workflow modules; currently `modules.generation`
- **Datatypes**: Configuration and domain specifications
- **Utils**: Checkpointing, seeding, pixi command helpers, stream parsing, and resource scheduling
- **UI**: Textual progress and runtime monitor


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
