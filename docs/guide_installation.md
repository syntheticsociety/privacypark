# Installation

This guide shows you how to install privacypark.


## Prerequisites
Before installing PrivacyPark, ensure you have:

- [pixi](https://pixi.prefix.dev/latest/) package manager
- Git
- For GPU support: a CUDA driver (13+) on Linux x86-64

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
