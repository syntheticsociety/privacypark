# PrivacyPark

> **PrivacyPark** is a Python framework for evaluating and comparing privacy-preserving synthetic data generators in isolated environments. It provides a flexible environment for running experiments with synthetic data generators and privacy evaluation metrics.

## Getting started

- [Installation](guide_installation.md)
- [Generate your first synthetic dataset](tutorial_synthetic-data-generation.md)
- [Catalogue of providers and generators](reference_provider_catalogue.md)
- [Python API reference](api/index.md)

## Features

- **Workflow-Based Generation**: YAML workflows configure datasets, domains, repetitions, and generators
- **Multiple Generators**: Support for several synthetic data generator families in isolated environments
- **Subprocess Isolation**: Generator workers run through pixi-backed subprocesses, each with their own dependencies
- **Resource Scheduling**: Async CPU/GPU resource scheduling with fractional GPU assignment
