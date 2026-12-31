# pymars Development Session Logs

This file records significant decisions, tool outputs, and progress during development sessions for the `pymars` library.

## 2026-12-30 Bounded Raw-Fit Contract (Receiving Pending)

The received native CLI produced invalid feature schemas for constant fits and
unused trailing input columns, and accepted negative sample weights. The narrow
repair retains the complete input width, validates the exported ModelSpec, and
enforces the existing finite, nonnegative weight contract. It changes no fitting
algorithm or compiled `Earth.fit` support flag.

The frozen pre-fix suite recorded four failures across 15 native fit calls. The
corrected local suite records 16 native fit calls (11 successful and five
refused), 11 validations and 829 predictions, including 434 held-out predictions.
Independent analytic/rational controls have maximum absolute error
`1.7763568394002505e-15`. All 34 Rust tests, format and locked Clippy pass. Initial
Python link and loader failures remain in the evidence. These are local Rust
1.101.0 results with Python3.14.10 selected for PyO3; hosted qualification and
independent protected receiving remain open.

Separate declared controls preserve substantial differences from Digital
Equity's quantile hinge-pair ridge fitter. Neither method is a general replacement
for the other. No empirical, publication, broad training-parity or downstream
retirement claim follows. See the [versioned receipt](conductor/tracks/rust_training_core_migration_after_bindings_20260428/native-fit-contract-20261230.json).

## 2026-12-18 Source-bound Codecov Publication (In Progress)

Current main `0e9aeb45` already has genuine native coverage and a processed
provider report, but its actual uploader log shows OIDC disabled. The bounded
repair preserves that historical evidence and replaces the upload boundary.
It retains the exact three-OS Python 3.14 native test command, line-only `pymars`
scope, 90% requirement, locks, model fixtures, binding/security checks and
application source.

Only the successful Ubuntu producer creates a publication artifact. The helper
checks fresh native coverage JSON against the actual coverage database, the
complete tracked source inventory and native Git blob bytes, then reconstructs
a minimal report with full paths and numeric line states. The separate publisher
waits for the entire matrix and verifies the exact artifact ID, report/receipt
digests, tested commit and workflow run/attempt. It performs no checkout,
dependency installation or consumer execution. A pinned Codecov action and CLI
use OIDC, one explicit report path and a distinct empty enumeration directory;
automatic search, file fixes and plugins are disabled. Fork pull requests retain
native testing without this publisher's identity permission.

The initial 25 tests failed before implementation. A further Windows-form path
regression failed against the earlier reader; strict canonicalization now passes
that case while rejecting ambiguous aliases and unsafe paths. All 51 final
boundary tests pass on native CPython 3.14.11/coverage 7.13.5, including the actual
artifact-only verifier. These synthetic helper tests measure 189 of 206
statements and 75 of 92 branch edges (88.59% combined); they do not establish
application or Windows-hosted coverage. Independent source review found no
issues in the exact tested workflow, helper and test bytes.

The unchanged locked installation and native package build passed. Release
alignment, all eight declared Code Quality pre-commit hooks, Ruff checks and
formatting, strict ty checks, strict MkDocs, the existing Bandit command and
pip-audit passed. The Python dependency audit checked 154 records with zero
vulnerabilities and no skipped dependencies. Existing low-severity Bandit
metrics remain visible under the unchanged command's reporting threshold.

The full native application command failed after 72 passed and seven existing
xfails, at `test_cpu_cluster_backend_reuses_partitioned_replay`: the Python 3.14
forkserver could not create its AF_UNIX socket (`PermissionError: [Errno 1]`).
The existing `-x` option stopped the run, and no application coverage database or
XML report was produced. This is a failed/incomplete native gate, with no full
coverage percentage or operating-system qualification claimed. No runtime mode,
test, floor, hook, lock or admission rule was weakened.

The task and broader assurance track remain in progress. Draft publication is
for supported hosted qualification; all applicable hosted checks, actual OIDC
upload/provider processing, final source review and receiving-main verification
remain required before acceptance. The absent broader assurance launcher is
not implemented by this change. No scientific, clinical, release or deployment
claim follows from this publication work.

## 2026-12-17 Hosted Coverage and Remaining Gates (PR #256, In Progress)

The complete native Python 3.14.11 jobs for `9fbf39af` passed on the GitHub
pull-request merge checkout `d814bb36`. Windows and Ubuntu each reported 394
passed, three skipped, seven xfailed, and 90.58% coverage. macOS reported 393
passed, four skipped, seven xfailed, and 90.30% coverage. The existing 90%
requirement, coverage scope, fixtures, and production Python code were retained.
These results qualify the worker/replay test repair on that published source.

The same head exposed two separate remaining failures. Dependency review,
Bandit, and pip-audit passed, while Cargo audit found three advisories in the
locked `serde_json` 1.0.149. A native precise Cargo update advances only that
package's version and checksum to 1.0.157. Locked Cargo metadata passes, and
Cargo audit 0.23.0 reports zero vulnerabilities across all 77 locked
dependencies against RustSec database `34c4348e`, with no ignored advisories.
The existing allowed yanked-version warning for `pin-project-lite` 0.2.17 is
retained. No new native Rust compilation or runtime-suite result is claimed
for this lock update.

The documentation build installed its frozen pnpm graph and generated pages,
then the unchanged link validator rejected 175 destinations in 39 checked-in
MDX files. The follow-up normalizes those destinations to existing site routes
or verified repository files while preserving labels, prose, frontmatter,
code blocks, the dependency graph, and validator settings. All 26 unique repository-file targets already exist on main. With exact CI
Node 22.23.4 and pnpm 10.32.1, a frozen install and the normal documentation
build passed: 78 pages, all internal links valid, and output/sitemap checks
successful. The same source also passed on supported Node 24.24.0.

Fresh complete hosted checks on the combined security/documentation follow-up
remain required before integration. The track remains in progress.

## 2026-12-17 Windows Coverage Follow-up (PR #256, In Progress)

Hosted Windows job `153948269568` exercised commit `2da816f5` with CPython
3.14.11. Native locked installation succeeded and all 347 application tests
passed, with three existing skips and seven existing xfails. Coverage was
88.16% (2,555/2,898 lines), below the required 90%; this failure is independent
of the local executor's AF_UNIX restriction.

The follow-up adds worker input/CLI contracts and public serial, empty-batch,
unordered and optional-backend replay contracts. Numerical assertions use the
existing checked-in portability references. Existing subprocess integration
tests remain. Production code, golden fixtures, coverage scope and thresholds
are unchanged. All 47 new contract cases passed on native CPython 3.14.11 with
22 core/test dependencies constrained to the existing lock; Ruff checks and
formatting passed. This small environment uses the source-only fallback, so no
compiled-extension rebuild or new full-suite pass is claimed. Instrumentation
shows 75 source lines missing in the Windows report were exercised by these new
tests; this is not a combined full-suite coverage percentage. Fresh complete
hosted results, including the unchanged 90% requirement, remain required before
merge. The task and track remain in progress.

## 2026-12-17 Python 3.14 Support Migration (PR #256, In Progress)

The owner selected Python 3.14 as the supported qualification runtime. Package
metadata now requires Python >=3.14, and classifiers, tool targets, CI, tox,
tracked `.python-version`, documentation and packaging sketches agree. The
existing open-ended version policy remains; future Python releases need their
own qualification. The consolidated dependency-repair history is preserved,
including the concurrent native documentation security lock and retirement of
its temporary generator in commit `5abb5000`.

Native qualification used CPython 3.14.11. Native uv lock generation and a locked
offline synchronization passed; the Rust-backed Python extension was compiled
and loaded. Ruff checks and formatting, strict ty checks, the two runtime/coverage
contract tests, and the strict MkDocs build passed. An audit of all 158 exported
locked dependencies across the available extras found no known vulnerabilities
and skipped no dependencies. This is not a container, HPC, Astro, release, or
three-operating-system qualification.

The complete local diagnostic test run retained all tests and the 90% coverage
requirement: 343 passed, four failed, three existing tests skipped, and seven
existing harness contracts xfailed. All four failures occur when the Python
3.14 forkserver tries to create an AF_UNIX socket, which this executor denies
with `PermissionError: [Errno 1] Operation not permitted`. A separate socket
creation probe confirmed that local capability restriction. No multiprocessing
mode or required test was changed to work around it. Coverage was 87.72%
(2,542 of 2,898 lines), below the required 90%; the coverage deficit has not been
attributed entirely to the environment failures.

The run also showed that `pytest.ini` shadows the coverage options declared in
`pyproject.toml`. Both existing full-test CI commands now explicitly collect
`pymars` coverage and emit terminal/XML reports, preserving fail-fast, the 90%
threshold and the three-OS matrix. Python 3.14 lint/format changes preserve the
runtime AST except for the intended private Generator return annotation.
Independent source review cleared the support migration and that follow-up.

The task and track remain in progress. Hosted checks must establish the full
scientific/native test, coverage, documentation and security results on the
published candidate before merge. No phase completion or release is claimed.

## Session 1: Initial Project Setup & Planning

**Date:** 2023-10-27 (Placeholder Date)

**Developer/Agent:** Jules (AI Agent)

**Goal:** Set up the basic project structure and create initial planning/documentation files.

**Actions Taken:**

1.  **Plan Creation:**
    *   A detailed multi-step plan was formulated to address the user's request for creating a pure Python adaptation of `py-earth` with scikit-learn compatibility.
    *   The plan emphasizes phased development: core model, scikit-learn layer, advanced features, testing, and documentation.
    *   Tool used: `set_plan`

2.  **Directory Structure:**
    *   Created `pymars/` directory for the main library code.
    *   Created `pymars/__init__.py`.
    *   Created `tests/` directory for test code.
    *   Created `tests/__init__.py`.
    *   Tool used: `create_file_with_block` for each file.

3.  **Documentation & Planning Files Created:**
    *   `ROADMAP.md`: Outlined the multi-phase development plan, including key objectives and tasks for each phase.
        *   Tool used: `create_file_with_block`
    *   `AGENTS.md`: Provided guidelines for AI agents working on the project, focusing on scikit-learn compatibility, `py-earth` structure, pure Python implementation, coding standards, and testing.
        *   Tool used: `create_file_with_block`
    *   `GEMINI.md`: Added specific notes for Gemini models, covering code generation strategies, tool usage, and testing considerations.
        *   Tool used: `create_file_with_block`
    *   `TODO.md`: Created a detailed checklist of tasks, broken down by phase and module, to track progress.
        *   Tool used: `create_file_with_block`
    *   `SESSION_LOGS.md`: This file was created to log these initial actions.
        *   Tool used: `create_file_with_block`

**Key Decisions:**

*   The project will be named `pymars`.
*   The import convention `import pymars as earth` will be a target, similar to `py-earth`.
*   Emphasis on scikit-learn compatibility from the outset.
*   Phased approach to manage complexity.

**Next Steps (as per plan):**

*   Populate `AGENTS.md` (already done by creating it with content).
*   Populate `ROADMAP.md` (already done).
*   Populate `TODO.md` (already done).
*   Begin core `Earth` model implementation.

**Tool Outputs (Summary):**
*   All `create_file_with_block` calls were successful.
*   `set_plan` call was successful.

---
*(This marks the end of the initial setup phase as per step 1 of the plan)*

---

## 2026-04-18 00:55:04 AEST

**Summary:**

Recovered previously uncommitted local work, reconciled it onto current `origin/main`,
validated the result, published `mars-earth` `1.0.4` to PyPI, and advanced the conda
release work. PyPI is now live at `1.0.4`. The conda-forge automation token in GitHub
Actions is still invalid for push operations, but the staged-recipes PR was created
manually. The Anaconda workflow is still blocked because no Anaconda token is exposed
to the workflow.

**Key Actions:**

1. Recovered local work that had not all previously been committed/pushed.
   * Captured the local working tree and reconciled it cleanly onto latest `main`.
2. Bumped the package version from `1.0.3` to `1.0.4`.
   * Avoided colliding with the already-published PyPI release.
3. Validated the reconciled branch before publishing.
   * `ruff check .` passed.
   * `ty check pymars/` passed.
   * `pytest` passed with `175 passed, 3 skipped`.
4. Published release `v1.0.4`.
   * Pushed `main` and tag `v1.0.4`.
   * Confirmed PyPI artifacts for `mars-earth==1.0.4` are live.
5. Diagnosed the two conda publishing tracks.
   * `anaconda-publish.yml`: workflow receives no `ANACONDA_TOKEN` or `ANACONDA_API_TOKEN`.
   * `conda-publish.yml`: `CONDA_FORGE_PAT` is present, but fails on `git push` to `edithatogo/staged-recipes`.
6. Improved CI diagnostics for conda publishing.
   * Added explicit credential-resolution and early validation steps to both workflows.
7. Completed the conda-forge submission manually.
   * Pushed branch `mars-earth-1.0.4` to `edithatogo/staged-recipes`.
   * Opened conda-forge staged-recipes PR: `https://github.com/conda-forge/staged-recipes/pull/33010`.

**Current State:**

* `main` is clean and at commit `f5ea47f`.
* Release tag `v1.0.4` points at commit `37d2699`.
* PyPI release is complete.
* conda-forge submission is open and awaiting review.
* Anaconda.org publication is still blocked on missing workflow secret exposure.

**Remaining Blockers / Follow-up:**

1. Add or expose an Anaconda token to the workflow under `ANACONDA_TOKEN` or `ANACONDA_API_TOKEN`.
2. Replace or fix `CONDA_FORGE_PAT` if workflow-based conda-forge automation is still desired.
3. Monitor conda-forge staged-recipes PR `#33010` until merged.

---

## 2026-04-18 Packaging Follow-up

**Summary:**

Packaging and release automation were driven to a stable end state.

**Resolved:**

1. `ANACONDA_API_TOKEN` is now exposed to the GitHub Actions workflow.
2. `Publish to Anaconda.org` was fixed and now succeeds.
   * Root cause 1: the token was missing from the repo's Actions secret scope during earlier runs.
   * Root cause 2: the workflow incorrectly defaulted the upload user to the GitHub repository owner (`edithatogo`), which is not the Anaconda.org account for the token.
   * Fix: the workflow now uploads as the explicit `ANACONDA_USER` only when that variable is set; otherwise it lets the token owner account be inferred by the Anaconda CLI.
3. `Publish to conda-forge` was hardened.
   * The workflow now checks for an already-open staged-recipes PR before attempting push/PR creation.
   * The workflow now performs a real push-capability validation instead of relying on a public `git ls-remote` access check.

**External State:**

* PyPI: `mars-earth==1.0.4` is live.
* Anaconda.org: publish workflow completed successfully (`24596198520`).
* conda-forge: staged-recipes PR is open and healthy: `conda-forge/staged-recipes#33010`.

**Current Limitation:**

* `CONDA_FORGE_PAT` still does not appear to be a valid GitHub HTTPS push token for first-time automated staged-recipes submissions.
* This does not block the current release because the staged-recipes PR already exists and passes checks.
* Future brand-new versions will still require either:
  * a corrected `CONDA_FORGE_PAT`, or
  * a repeat of the manual staged-recipes PR process.

---

## 2026-04-18 Profiling Follow-up

**Summary:**

Validated the repository again after the release work and completed the last open
performance-profiling follow-up item without merging any risky optimisation.

**Validation:**

* `uv run ruff check pymars tests` passed.
* `uv run ty check pymars/` passed.
* `uv run pytest -q` passed with `175 passed, 3 skipped`.

**Profiling Findings:**

* `scripts/profile_pymars.py` still shows the forward pass as the dominant cost centre.
* The main remaining hotspot is candidate evaluation in `pymars._forward.ForwardPasser`:
  * repeated `_build_basis_matrix(...)` calls during candidate scoring
  * repeated `_calculate_rss_and_coeffs(...)` least-squares solves via `numpy.linalg.lstsq`
* Prediction and pruning remain comparatively cheap.

**Decision:**

* A memoization-based optimisation for basis evaluation was explored and validated,
  but not kept.
* It changed the internal call profile without delivering a clear end-to-end runtime
  improvement, so it was reverted to avoid unnecessary complexity and regression risk.

---

## 2026-04-18 Release Verification Follow-up

**Summary:**

Verified the post-release state end-to-end against the current `main` checkout and
recorded the exact package publication status across PyPI, Anaconda.org, and
conda-forge.

**Repository State:**

* Current local `main` is clean and synced with `origin/main`.
* Current HEAD: `19f4b92` (`19f4b92be81869eae0b96fadb6031b72e120030e`).
* Repository validation on the current checkout passed again:
  * `uv run ruff check pymars tests`
  * `uv run ty check pymars/`
  * `uv run pytest -q`
  * Result: `175 passed, 3 skipped`

**Packaging State:**

* PyPI:
  * Confirmed `mars-earth==1.0.4` is live.
  * Published artifacts present:
    * `mars_earth-1.0.4-py3-none-any.whl`
    * `mars_earth-1.0.4.tar.gz`
* Anaconda.org:
  * Confirmed successful workflow run `24596198520`.
  * Verified the workflow built `mars-earth-1.0.4-py_0.conda` and uploaded it successfully.
  * Verified upload destination:
    * `https://anaconda.org/doughnut/mars-earth`
  * Important clarification:
    * earlier checks against the `edithatogo` namespace were misleading
      because the token resolves to the `doughnut` Anaconda account
* conda-forge:
  * Staged-recipes PR remains open:
    * `https://github.com/conda-forge/staged-recipes/pull/33010`
  * The PR is healthy and passing checks.
  * It is still waiting on conda-forge maintainer review/merge.

**Additional Release Automation Fixes Verified:**

* GitHub Actions workflows on the current branch are green after correcting the
  Codecov action input in `.github/workflows/ci.yml` from `file:` to `files:`.
* The repository-side release automation is no longer the active blocker for the
  current release line.

**Current Remaining External Blocker:**

* The only remaining incomplete distribution path is final conda-forge publication,
  which depends on maintainers merging staged-recipes PR `#33010`.

---

## 2026-04-19 Runtime and Roadmap Hardening

**Summary:**

Introduced a slightly more explicit portable runtime surface and aligned the repo's
planning documents with the actual state of the codebase and the broader
multi-language direction.

**Changes:**

1. Added runtime file helpers:
   * `pymars.save_model(...)`
   * `pymars.load_model(...)`
2. Added `ModelSpec` validation:
   * validates supported schema version
   * validates presence of required top-level fields
3. Added tests for:
   * runtime save/load round-trip
   * invalid model-spec version rejection
4. Updated roadmap and TODO:
   * corrected the prior overstatement that `sample_weight` was already implemented
   * added explicit phases for runtime portability, maturity hardening, and broader language bindings
5. Updated docs:
   * expanded design guidance around training vs portable-model vs runtime layers
   * documented the new runtime API surface
   * aligned MkDocs metadata more closely with the current project naming and package URLs

---

## 2026-04-19 Weighted Fitting Support

**Summary:**

Implemented end-to-end `sample_weight` support in the core `Earth` fit path and
the sklearn-compatible wrappers, then updated tests and planning docs to reflect
the new state precisely.

**Changes:**

1. Added weighted least-squares support in:
   * `ForwardPasser._calculate_rss_and_coeffs(...)`
   * `PruningPasser._calculate_rss_and_coeffs(...)`
2. Threaded `sample_weight` through:
   * `Earth.fit(...)`
   * `ForwardPasser.run(...)`
   * `PruningPasser.run(...)`
   * `EarthRegressor.fit(...)`
   * `EarthClassifier.fit(...)`
3. Updated intercept-only and fallback model handling so weighted means, RSS,
   and MSE are computed correctly.
4. Added tests covering:
   * weighted least-squares coefficient equivalence
   * `EarthRegressor.fit(..., sample_weight=...)`
   * weighted-fit behavior changing the learned regressor
   * `EarthClassifier.fit(..., sample_weight=...)`
5. Updated roadmap/TODO/docs:
   * marked baseline `sample_weight` support as implemented
   * explicitly called out the remaining duplication-equivalence gap in
     estimator-check semantics

**Validation:**

* `uv run ruff check pymars tests`
* `uv run pytest -q tests/test_forward.py tests/test_sklearn_compat.py`
* `uv run pytest -q`

---

## 2026-04-19 Weighted Model-Selection Equivalence

**Summary:**

Completed the remaining `sample_weight` hardening work so weighted fitting now
behaves duplication-equivalently under sklearn's estimator checks, including the
`weight == 0` case behaving like row removal.

**Changes:**

1. Updated forward-pass heuristics to use effective weighted sample counts for:
   * GCV complexity calculations
   * default `max_terms` limits
   * parent-activity counts used by `minspan` logic
2. Filtered zero-weight rows out of knot and categorical candidate generation so
   candidate search matches repeated/removed-row semantics.
3. Updated pruning-pass GCV bookkeeping to use weighted valid-row counts
   consistently.
4. Removed the temporary sklearn expected-failure exemptions for
   `check_sample_weight_equivalence_on_dense_data`.
5. Refreshed tests and roadmap/docs to reflect that the duplication-equivalence
   gap is now closed.

**Validation:**

* `uv run ruff check pymars tests`
* `uv run pytest -q tests/test_sklearn_compat.py -k 'check_estimator or sample_weight'`
* `uv run pytest -q`

---

## 2026-04-19 Portable Model Contract Fixtures

**Summary:**

Added a checked-in `ModelSpec` fixture, tightened loader validation, and
documented the schema contract so persistence compatibility is now enforced by
artifact-backed tests instead of only round-tripping live models.

**Changes:**

1. Added structural validation for portable model specs:
   * top-level type checks
   * required container-type checks
   * coefficient/basis-term cardinality checks
   * basis-term `kind` validation
2. Added checked-in fixture:
   * `tests/fixtures/model_spec_v1.json`
3. Added compatibility tests covering:
   * loading a historical checked-in `1.0` fixture
   * stable probe predictions from that fixture
   * loading specs from both path and raw JSON text
   * explicit rejection of malformed contract violations
4. Added dedicated documentation:
   * `docs/model_spec.md`
   * navigation links from the docs home and usage pages
5. Updated roadmap/TODO to mark schema-contract documentation and persistence
   fixture coverage complete.

**Validation:**

* `uv run ruff check pymars tests`
* `uv run pytest -q tests/test_model_spec.py`
* `uv run pytest -q`

---

## 2026-04-20 Deterministic Numerical Regression Fixtures

**Summary:**

Added checked-in regression fixtures for representative `Earth` fits so the
current implementation has stable numerical lockfiles for forward and prediction
behavior without depending on external MARS packages as validation oracles.

**Changes:**

1. Added fixture-backed coverage for two representative models:
   * a simple 1D piecewise-linear regression case
   * a mixed 3D interaction case
2. Locked down the following outputs in tests:
   * basis-function strings
   * fitted coefficients
   * probe predictions
   * `gcv_`, `rss_`, and `mse_`
3. Added checked-in fixture data:
   * `tests/fixtures/reference_regression_cases.json`
4. Added the corresponding regression test:
   * `tests/test_reference_regression.py`
5. Validated the repo after the addition:
   * `uv run ruff check pymars tests`
   * `uv run pytest -q tests/test_reference_regression.py`
   * `uv run pytest -q`

**Validation Direction:**

* `py-earth` and R `earth` remain historical/API references, not required
  implementation or validation dependencies.
* The reference path is the pure Python trainer plus checked-in estimator
  fixtures and portable `ModelSpec` fixtures.
* Cross-runtime confidence comes from replaying those portable fixtures in
  non-Python runtimes, currently the Rust reference runtime.

---

## 2026-04-27 Reference Validation Track Realignment

**Summary:**

Realigned the reference regression validation track with the project goal:
`mars` is a pure Python training implementation moving toward a portable
runtime contract, not a wrapper around or test harness for `py-earth` or R
`earth`.

**Changes:**

1. Marked the reference validation track complete because the required
   validation surface now exists:
   * frozen Python fitted-model regression cases
   * portable `ModelSpec` fixtures
   * Rust runtime parity tests for `validate`, `design_matrix`, and `predict`
2. Replaced the stale external-package blocker with the current validation
   authority:
   * Python remains the compatibility baseline while Rust becomes the core
   * `ModelSpec` is the cross-runtime contract
   * Rust is the current foreign-language reference consumer
3. Updated user-facing design/model-spec docs to state that `py-earth` and R
   `earth` are historical/API references, not required validation gates.

---

## 2026-04-27 Rust Core Direction

**Summary:**

Updated the product and planning documents to make the intended architecture
explicit: `mars` should move toward a shared Rust computational core surfaced
through Python, R, Julia, Rust, C#, Go, and TypeScript APIs.

**Changes:**

1. Updated the product definition and user-facing docs:
   * current Python implementation remains the compatibility baseline
   * Rust replay prototype is the seed of the shared core
   * language bindings are target products, not incidental future consumers
2. Added a new Conductor track:
   * `Rust core and multi-language bindings`
3. Defined planned phases for:
   * Rust core ownership and crate boundaries
   * runtime consolidation
   * Python binding strategy
   * R, Julia, Rust, C#, Go, and TypeScript package surfaces
   * shared conformance testing across bindings

---

## 2026-05-10 Retire External Planning Docs

**Summary:**

Retired the standalone roadmap/plan pages that were still living outside the
Conductor track system and aligned the docs landing page with Conductor as the
source of truth for active planning.

**Changes:**

1. Retired these external planning docs:
   * `docs/scientific_stewardship_and_hpc_roadmap.md`
   * `docs/sota_dependency_parallelization_plan.md`
   * `docs/hpc_sota_roadmap.md`
   * `docs/performance_optimization_plan.md`
   * `docs/robustness_improvement_plan.md`
   * `docs/remaining_roadmap.md`
2. Updated `docs/index.md` to state that active planning now lives in
   `conductor/tracks.md`.
3. Preserved the historical notes as retired reference pages instead of active
   planning sources.

---

## 2026-05-10 R CRAN Submission Preparation

**Summary:**

Prepared the R `marsruntime` package for CRAN upload after checking CRAN policy
requirements and the current package-check artifacts.

**Changes:**

1. Corrected the R DESCRIPTION maintainer email to the maintainer's VUW
   address.
2. Added `bindings/r/cran-comments.md` and excluded it from source builds with
   `bindings/r/.Rbuildignore`.
3. Packaged the JSON conformance fixtures under `bindings/r/inst/extdata` and
   updated `bindings/r/tests/conformance.R` so package checks exercise replay
   fixtures from the built tarball.
4. Rebuilt `marsruntime_0.0.0.tar.gz` and reran
   `R CMD check --no-manual --as-cran`; result was 0 errors, 0 warnings, and
   1 expected new-submission NOTE.
5. Submitted the package through the CRAN web form; CRAN is awaiting the
   maintainer email confirmation before review begins.
6. Updated release inventory, release checklist, package release paths,
   publication handoff, release metadata, and the R publication submission
   Conductor track with the prepared CRAN state and follow-up review flow.

**Follow-up:**

The `marsruntime` CRAN upload was later superseded by the intended R package
name `mars.earth`, because `mars-earth` is not valid as an R package name and
`mars.earth` preserves the brand more closely than `marsruntime`. The renamed
`mars.earth_0.0.0.tar.gz` artifact was rebuilt and checked with
`R CMD check --no-manual --as-cran`; it passed with 0 errors, 0 warnings, and
the expected new-submission NOTE.

The package names were subsequently aligned again to `marsearth` for R and
`MarsEarth` for Julia. This supersedes both earlier R upload names and requires
a new Julia General registration because `MarsRuntime` was already published as
a separate package identity.

Validation after this rename:

1. `R CMD check --no-manual --as-cran marsearth_0.0.0.tar.gz` passed with
   0 errors, 0 warnings, and the expected new-submission NOTE.
2. `julia --project=bindings/julia -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); Pkg.test()'`
   passed for `MarsEarth`.

The `marsearth_0.0.0.tar.gz` artifact was submitted through the CRAN web
submission flow on 2026-05-11. CRAN accepted the upload handoff and sent the
maintainer confirmation email; at that point, review was blocked on confirming
that email link.

The `marsearth` maintainer confirmation link was opened in the browser on
2026-05-11. CRAN reported that the submission had already been confirmed. The
package is visible in `https://cran.r-project.org/incoming/newbies/` as
`marsearth_0.0.0.tar.gz`, timestamped `2026-05-10 16:16` on the CRAN listing.
`https://cran.r-project.org/incoming/pretest/` was empty at the time of review,
and `https://CRAN.R-project.org/web/checks/check_results_marsearth.html`
returned 404 because CRAN has not created the public check-results page yet.
The remaining R release blocker is CRAN screening/check-result feedback.

---

## 2026-05-11 HPC Contract and Track Setup

**Summary:**

Converted the earlier HPC roadmap and packaging-feasibility state into explicit
contract levels and active Conductor tracks.

**Changes:**

1. Added `docs/hpc_contracts.md` with H0-H4 contract levels:
   * H0 HPC-packaging ready
   * H1 CPU throughput runtime
   * H2 stable runtime boundary
   * H3 accelerator-ready runtime
   * H4 distributed execution
2. Added active tracks for HPC contract governance, H1 CPU parallel runtime,
   H2 ABI/Arrow boundary, H3 accelerator portability, H4 distributed execution,
   Spack upstream submission, EasyBuild upstream submission, conda-forge
   feedstock submission, and HPSF/E4S readiness submission.
3. Updated release/community docs and the Conductor track registry so future
   implementation and external submissions are gated against the contract
   level they actually satisfy.

**Follow-up hardening:**

Added dependency ordering, parallel subagent write ownership, H1 benchmark
thresholds, H0 package-identity cleanup gates, and a claim-check requirement.
Added `docs/hpc_parallel_execution_guide.md` so parallel workers can take
disjoint slices without re-deriving dependencies.
