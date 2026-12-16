# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2025-11-08
### Fixed
- Addressed sklearn deprecation warnings by updating `force_all_finite` parameter to `ensure_all_finite` with backward compatibility
- Improved documentation with comprehensive tutorial, API reference, and usage examples
- Updated license from MIT to Apache 2.0
- Fixed GitHub Pages workflow to properly deploy documentation to docs folder on main branch

## [Unreleased]

### Changed

- Raise the supported Python minimum to 3.11 for the next release. Package metadata,
  CI interpreter selection, contributor documentation, and packaging recipes now
  agree on this floor. This permits the maintained Pillow and Tornado security
  releases; Python 3.10 is no longer in the supported test matrix.

### Security

- Require patched Pillow 13, Tornado 6.6.2, filelock 4.3.0, and virtualenv 21.18.1
  in the development dependency graph. Regenerate the lock with uv and retain
  the existing dependency audit, native runtime, and scientific conformance gates.

## [1.0.0-beta.1] - 2025-02-02
### Added
- Initial release of pure Python MARS implementation
- Full scikit-learn compatibility with EarthRegressor and EarthClassifier
- Generalized Linear Models support with GLMEarth
- Cross-validation helper with EarthCV
- Feature importance calculations (nb_subsets, gcv, rss)
- Missing value and categorical feature support
- Plotting utilities for diagnostics
- Comprehensive test suite with >90% coverage
- State-of-the-art CI/CD pipeline with automated testing, linting, type checking, and security scanning
- Property-based testing with Hypothesis
- Performance benchmarking with pytest-benchmark
- Advanced interpretability tools (partial dependence, ICE plots, model explanations)
- Enhanced command-line interface for model fitting, prediction, and scoring
- Comprehensive documentation and development guidelines
- Automated release workflow to PyPI
- Code coverage integration with Codecov

[Unreleased]: https://github.com/pymars/pymars/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/pymars/pymars/releases/tag/v1.0.0
