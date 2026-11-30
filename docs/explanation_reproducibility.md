# Reproducibility in PrivacyPark

PrivacyPark makes a best-effort attempt at ensuring reproducibility, but this is difficult.
Setting `settings.seed` derives each run's seed from the workflow seed, repetition, generator name, and sample file so that two runs of the same workflow output the same synthetic files while repetitions stay independent.

Some providers need more:

- `numpy.random.seed` does not seed generators created by `numpy.random.default_rng()` without an explicit seed.
  PrivacyPark makes these calls use the run seed during seeded fitting and generation.
- SynthCity receives our seed as `random_state`, but some PyTorch plugins reset the seed to zero.
- diffprivlib, used by dpart's `dpsynthpop`, draws DP noise from `secrets`, which uses operating-system randomness and
  cannot be seeded.
- SDV uses a fixed sampling seed (`FIXED_RNG_SEED`) by default. Our adapter replaces it with the run seed.

The host machine is another source of nondeterminism, so a seeded run pins the worker's
environment: `PYTHONHASHSEED` is set from the run seed (overriding CI runners that export
`PYTHONHASHSEED=random`), and `OMP_NUM_THREADS` and the MKL, OpenBLAS and NumExpr equivalents
are set to the CPUs reserved for the worker, because BLAS and torch results depend on the
thread count.

GPU execution is an additional source: parallel floating-point operations can accumulate in a
different order on every run. `settings.deterministic: true` selects deterministic torch/cuDNN
kernels and, for private-PGM, excludes nondeterministic XLA ops and disables XLA autotuning. This
is slower, but two runs of the same workflow then produce the same synthetic files.

`dpmm` draws DP noise through [OpenDP](https://github.com/opendp/opendp), which uses operating-system randomness.
The model pipeline accepts `random_state`, but its DP noise cannot be seeded. Setting the same seed does not guarantee
identical outputs.
