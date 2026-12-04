# Changelog

All notable changes to gsbench are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: a minor bump may change
behaviour).

## [0.2.0] - 2026-12-04

### Changed (behaviour)

- **Python 3.9 is no longer supported**; gsbench now requires Python >= 3.10. (#23)
- **`BL` model is now labelled "Bayesian ARD (sparse)"** instead of "Bayesian
  LASSO", because it wraps `sklearn.linear_model.ARDRegression`. The `BL`
  abbreviation and the `BayesLasso` class name are unchanged. (#10)
- **Numeric-matrix genotype files are aligned to the phenotype file by row
  order.** Such files have no sample IDs, so they previously never matched any
  phenotype and `gsbench run` always failed. A different number of samples in
  the two files is now an error. (#11)
- **GBLUP and RKHS predictions are on the phenotype's scale.** Both models now
  center the target before fitting and add the mean back, so traits with a
  non-zero mean no longer get predictions clustered near 0 (RMSE and bias were
  badly wrong; correlation was unaffected). RKHS now searches a data-adaptive
  bandwidth grid around the median-heuristic gamma instead of a fixed grid that
  collapsed the kernel on high-dimensional marker data. (20da213)
- With `--repeats` > 1, each sample's out-of-fold prediction is now the
  **mean across repeats**; previously only the last repeat was kept, which
  affected the predicted-vs-observed plot. (#18)
- **Duplicate sample IDs** in the genotype or phenotype data now raise an
  error when aligning by ID. Previously a repeated phenotype ID silently kept
  only the last value. (#23)
- If marker filtering removes every marker, gsbench now stops with a clear
  error. Previously it crashed inside scikit-learn. `gsbench run` reports
  alignment and preprocessing errors and exits with status 1 instead of
  printing a traceback. (#23)
- `--impute`, `--scale` and `--format` only accept their listed values; an
  invalid value is a usage error instead of a traceback. (#17)
- Explicitly requesting a model whose optional dependency is missing (for
  example `--models XGB` without `[full]`) now prints a warning instead of
  silently dropping it. `--models all` still skips such models quietly. (#12)

### Fixed

- An installed but broken xgboost or lightgbm (for example a missing `libomp`)
  no longer makes every model fail to import; the affected model is reported
  as not installed. (#8)

### Packaging

- Depend on `typer` instead of the removed `typer[all]` extra. (#13)
- Removed the unused `seaborn` dependency. (#14)
- Require `matplotlib>=3.9`. (#15)
- Pinned `ruff` in the `dev` extra. (#5)

### Documentation

- README image links are absolute URLs, so they render on PyPI. (#23)
- README now says preprocessing runs on the full dataset before
  cross-validation. (#19)
- Corrected the `BL` model description in the README. (#10)
- Removed the "Companion Tools" section (#4) and the leftover
  "Pipeline: retrieve → …" line. (#16)

### CI and release

- Releases are built, smoke-tested from the built wheel, and published to PyPI
  with Trusted Publishing when a `v*` tag is pushed (`release.yml`). This
  replaces the GitHub-Release-triggered `publish.yaml`.
- Tests run on Ubuntu with Python 3.10–3.13 and on macOS and Windows with
  Python 3.12, with the `[full]` extra so XGBoost and LightGBM are tested.
  (#6, #7, #23)
- Ruff lint rules are pinned, so new ruff releases can't break CI. (#5)

### Internal

- Many new tests: CV fold structure and seed reproducibility, GBLUP accuracy on
  the example data, phenotype alignment edge cases (shuffled order, missing
  samples, duplicate IDs, NaN traits), optional-dependency failures, CLI
  option validation, and `--repeats`. (#21, #23)
- Minor cleanup. (#20)

## [0.1.0] - 2026-07-02

- Initial release.

[0.2.0]: https://github.com/josh45-source/gsbench/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/josh45-source/gsbench/releases/tag/v0.1.0
