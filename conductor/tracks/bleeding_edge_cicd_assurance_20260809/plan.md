# Implementation Plan

## Weekly privacy checks, 26 December 2026

- [~] Replace the former shared action and check the full history locally.
  Keep the repository profile, read-only permissions, merge queue and schedule.
  Compare the existing CI policy report before and after the change.
- [ ] Verify both the receiving push and a full run on the same commit.

## Source-bound Codecov publication — 2026-12-18

- [~] Replace the observed non-OIDC upload with one isolated OIDC publisher,
  preserving the native three-OS Python 3.14 matrix, locked dependencies,
  application source scope, line-only measurement and 90% test gate.
- [~] Establish failing synthetic regressions, then validate fresh native
  coverage JSON against its database, complete tracked `pymars` source and exact
  Git blob bytes before creating a data-only report artifact.
- [~] Verify the exact artifact, report digests and tested workflow identity in
  the publisher without checking out or executing consumer code.
- [~] Record feasible local gates, independent source review, hosted matrix and
  provider processing, and receiving-main evidence before closing this task.

This bounded publication work does not implement the absent `tools/assurance.py`
harness or complete the broader assurance track. The existing source, native
model, binding, security and Code Quality gates remain in force. Existing main
`0e9aeb45` has real native coverage and a processed provider report, but its
uploader logs explicitly show OIDC disabled; that historical receipt is retained
as a qualification hold rather than proof of this new boundary.

Local qualification used the unchanged locked graph on native CPython 3.14.11
with coverage 7.13.5. The initial 25 regressions failed before implementation;
the Windows-path representation regression then failed on the earlier helper.
All 51 final boundary cases pass, including actual artifact verification and
the native database/source binding. Helper-only measurement covers 189 of 206
statements and 75 of 92 branch edges (88.59% combined). This separate synthetic
measurement does not replace or lower the application's 90% requirement.

The exact full application command stopped at its existing fail-fast boundary:
72 passed, one failed and seven existing harness contracts xfailed. The failure
is `test_cpu_cluster_backend_reuses_partitioned_replay`, where the native
forkserver's AF_UNIX socket is denied with `PermissionError: [Errno 1]`.
No application coverage database or XML report was produced by that failed run.
No multiprocessing mode, required test, source scope or threshold was changed.

Locked installation and native package build, release alignment, all eight
declared Code Quality pre-commit hooks, Ruff checks/formatting, strict ty checks,
strict MkDocs, the existing Bandit command and pip-audit passed. The dependency
audit reports 154 records with no vulnerabilities or skipped dependencies.
Independent review of the frozen workflow, helper and tests found no source
issues. Final candidate review and actual supported hosted matrix, remaining
security/binding checks, OIDC/provider processing and receiving-main evidence
remain pending. This is an in-progress candidate for draft hosted qualification;
no task, phase, track, scientific/native-model or estate acceptance is claimed.

## PR #256 runtime support maintenance — 2026-12-17

- [~] Apply the owner's Python 3.14 support decision to the current consolidated
  dependency-repair branch, preserving its existing source commits and gates.
- [~] Align package metadata, classifiers, tool targets, CI, tox, development
  environment, documentation, and packaging sketches with Python 3.14.
- [~] Regenerate the native uv lock and execute real Python 3.14 installation,
  test, coverage, type, lint, and affected packaging checks.
- [ ] Obtain fresh hosted checks on the final head before integration.
- [~] Close the confirmed Windows coverage gap with worker protocol and public
  replay edge-case tests, preserving production behavior and the 90% threshold.
  - The 47 new contract cases passed locally. Complete native hosted jobs on
    `9fbf39af` passed: Windows/Ubuntu 394 tests and 90.58% coverage;
    macOS 393 tests and 90.30% coverage, retaining existing skips/xfails.
- [~] Resolve the independently reported Cargo audit and documentation link
  failures while preserving every validation gate. The precise `serde_json`
  lock update passes a fresh 77-dependency audit with no ignored advisories;
  the MDX link repair preserves the validator and existing content.
  - Fresh complete hosted qualification of the combined follow-up remains open.

The earlier proposed Python 3.11 floor is superseded by the owner's explicit
Python 3.14 direction. Existing coverage and security requirements remain in
force. Local runtime qualification does not certify the HPC packaging sketches,
other operating systems, publication, or future Python releases.

Qualification recorded in `SESSION_LOGS.md`: native CPython 3.14.11 build and
locked synchronization, Ruff, strict ty, two support/coverage contract tests,
MkDocs and the complete 158-dependency audit passed. The full diagnostic suite
reported 343 passed, four AF_UNIX/forkserver failures, three existing skips,
seven existing xfails and 87.72% coverage against the unchanged 90% requirement.
Full qualification remains blocked; fresh hosted results are still required.
The concurrent documentation security lock from `5abb5000` is preserved.

## Phase 0: Baseline, Isolation, and Control Architecture [checkpoint: 6df4033]

- [x] Task: Establish the implementation baseline (36d0063)
  - [x] Preserve and inventory existing staged and unstaged changes.
  - [x] Create a dedicated feature branch without losing prior scoped changes.
  - [x] Record the base commit, workflows, hosted settings, dependency PRs, required checks, durations, failures, coverage, security, and release evidence.
- [x] Task: Define the assurance control model (19e677f)
  - [x] Classify controls as required PR gates, scheduled checks, release gates, or preview canaries.
  - [x] Map each control to its command, workflow, trigger, evidence, failure policy, and remediation.
  - [x] Define solo-maintainer rules with automated checks and zero required reviewers.
  - [x] Define configured, enabled, executed, passing, deferred, and blocked states.
- [x] Task: Write failing policy tests for the baseline gaps (8776f6b)
  - [x] Test action pinning, permissions, timeouts, concurrency, retention, merge-group coverage, and control declarations.
- [x] Task: Apply Phase 0 automated review fixes (948b9c5)
  - [x] Raise policy-validator coverage above the repository's 90% gate.
  - [x] Scope concurrency and artifact-retention checks to their YAML blocks.
- [x] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 0: Baseline, Isolation, and Control Architecture' (6df4033)

## Phase 1: Canonical Local Harness and Context

- [x] Task: Specify the one-command assurance harness (4ed3b05)
  - [x] Define fast, full, security, release-rehearsal, and preview profiles.
  - [x] Define deterministic environments, seeds, budgets, outputs, and platform behavior.
- [x] Task: Write failing harness contract tests (1bb298c)
  - [x] Test discovery, non-interactive execution, exit codes, receipts, partial failures, hosted parity, suite classification, deterministic seeds, and replay metadata.
- [ ] Task: Implement the canonical harness
  - [ ] Extend existing Make, tox, and uv orchestration instead of creating competing entry points.
  - [ ] Add locked quality, test, security, build, docs, and evidence commands.
  - [ ] Produce JUnit, coverage, SARIF, benchmark, and machine-readable receipts.
  - [ ] Add usage and troubleshooting documentation.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 1: Canonical Local Harness and Context' (Protocol in workflow.md)

## Phase 2: Workflow Supply-Chain Hardening

- [ ] Task: Move every governed dependency surface to the latest stable release
  - [ ] Inventory Python/uv, Rust/Cargo, Node/pnpm, Go, Julia, R, NuGet, devcontainer, Git submodule, and GitHub Actions dependencies against current registries.
  - [ ] Upgrade direct requirements, runtime and toolchain floors, build backends, lockfiles, and action majors without retaining obsolete compatibility pins.
  - [ ] Resolve breaking API, packaging, compiler, and workflow changes introduced by the upgrades rather than suppressing the updates.
  - [ ] Validate every ecosystem independently, then run cross-language conformance, packaging, documentation, security, and release-rehearsal checks.
  - [ ] Reconcile the Renovate Dependency Dashboard, monorepo managers, config migration, digest pinning, and remaining update feedback until no actionable update is outstanding.
- [ ] Task: Write failing workflow-security tests
  - [ ] Validate YAML, mutable references, interpolation, permissions, events, timeouts, concurrency, and retention.
- [ ] Task: Pin and govern workflow dependencies
  - [ ] Pin every action to a full commit SHA with version comments.
  - [ ] Configure Renovate to maintain SHA pins, workflow dependencies, and strict config validation.
- [ ] Task: Apply workflow runtime controls
  - [ ] Set least privilege, timeouts, concurrency cancellation, bounded retention, and trusted cache boundaries.
  - [ ] Add runner egress monitoring in audit mode.
- [ ] Task: Add workflow policy gates
  - [ ] Run `zizmor`, `actionlint`, YAML validation, custom policy tests, dependency inventory, EOL checks, and SARIF upload.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 2: Workflow Supply-Chain Hardening' (Protocol in workflow.md)

## Phase 3: Fast Required Pull-Request Assurance

- [ ] Task: Write failing tests for the required-check contract
  - [ ] Verify check names, triggers, pull requests, merge groups, path behavior, and matrix failure propagation.
- [ ] Task: Modernize Python assurance
  - [ ] Use locked uv and pinned toolchains.
  - [ ] Run Ruff, `ty`, metadata, lock, unit, integration, property-based, metamorphic, estimator, CLI, and >=90% coverage checks.
  - [ ] Build and install wheels and sdists in clean environments.
- [ ] Task: Modernize Rust assurance
  - [ ] Run formatting, Clippy, nextest, docs, features, MSRV, stable, cargo-deny, RustSec, licences, and source checks.
  - [ ] Build release artifacts and exercise public interfaces.
- [ ] Task: Modernize binding and documentation assurance
  - [ ] Run targeted TypeScript, Go, C#, R, Julia, fixture, schema, generated-code, API-doc, Starlight, link, and package smoke checks.
  - [ ] Add consumer-driven contracts covering ModelSpec schema versions, Rust capabilities, errors, serialization, and representative binding consumers.
- [ ] Task: Add required smoke and end-to-end assurance
  - [ ] Add a fast smoke matrix for imports, CLI commands, native extension loading, packaged artifacts, and each maintained binding.
  - [ ] Build clean artifacts and run bounded end-to-end fit, serialization, replay, prediction, and cross-runtime equivalence journeys.
- [ ] Task: Add cross-cutting security gates
  - [ ] Enable dependency review, ecosystem audits, CodeQL or SARIF analysis, and secret checks.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 3: Fast Required Pull-Request Assurance' (Protocol in workflow.md)

## Phase 4: Scheduled Deep Assurance

- [ ] Task: Write failing tests for deep-check schedules and evidence
  - [ ] Verify nightly, weekly, release, and dispatch triggers, non-required status, and durable failures.
- [ ] Task: Add exhaustive compatibility matrices
  - [ ] Cover supported runtimes, operating systems, stable ARM64, clean installs, and all maintained bindings.
- [ ] Task: Add adversarial and semantic testing
  - [ ] Schedule mutation, fuzzing, Miri, sanitizers, nightly, SemVer, flaky-test, property-based, and metamorphic checks.
  - [ ] Establish mutation-score baselines by maintained source surface and ratchet thresholds without excluding surviving mutants silently.
- [ ] Task: Add Deterministic Simulation Testing
  - [ ] Define versioned model, data, concurrency, failure, retry, serialization, and cross-binding scenarios with fixed seeds, clocks, and fault schedules.
  - [ ] Record replay inputs and state digests, prove repeatability, and compare equivalent Python, Rust, R, Julia, Go, TypeScript, and C# outcomes where supported.
- [ ] Task: Add performance and reproducibility assurance
  - [ ] Enforce runtime and memory budgets, comparable benchmarks, repeated-build digests, and deterministic outputs.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 4: Scheduled Deep Assurance' (Protocol in workflow.md)

## Phase 5: Release and Supply-Chain Integrity

- [ ] Task: Write failing release-policy tests
  - [ ] Detect persistent credentials, unattested artifacts, rebuild divergence, and missing source, digest, SBOM, or receipt evidence.
- [ ] Task: Harden build and publication identity
  - [ ] Use OIDC and trusted publishing, isolate release authority, protect pull-request boundaries, tags, and releases.
- [ ] Task: Produce and verify release evidence
  - [ ] Generate per-artifact SBOMs, provenance and SBOM attestations, verification, checksums, source and workflow identities.
- [ ] Task: Add release rehearsals and post-release tests
  - [ ] Build once, rehearse without registry mutation, install published packages, verify digests, and document rollback.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 5: Release and Supply-Chain Integrity' (Protocol in workflow.md)

## Phase 6: Hosted GitHub Security and Merge Controls

- [ ] Task: Capture hosted settings before mutation
  - [ ] Record repository, Actions, security, ruleset, environment, permission, dependency-bot, and rollback state.
- [ ] Task: Apply solo-maintainer-compatible rules
  - [ ] Require stable automated checks and linear history; prevent force pushes and deletion; require zero reviews.
- [ ] Task: Configure Actions and merge policy
  - [ ] Enforce SHA pins and safe events where available; configure merge queue or safe automerge; verify merge-group checks.
- [ ] Task: Enable hosted security controls
  - [ ] Enable and verify CodeQL, secret scanning, push protection, dependency features, private reporting, SARIF, and dashboards.
- [ ] Task: Complete the Renovate migration
  - [ ] Activate Renovate, verify validation and a real run, then retire Dependabot and reconcile its PRs.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 6: Hosted GitHub Security and Merge Controls' (Protocol in workflow.md)

## Phase 7: Preview Canaries and Emerging Capabilities

- [ ] Task: Define canary promotion and retirement policy
  - [ ] Set success runs, failure rates, maintenance budgets, promotion criteria, and expiry dates.
- [ ] Task: Add platform and toolchain canaries
  - [ ] Add Ubuntu 26.04, ARM64, free-threaded or pre-release Python, Rust nightly, and uv malware-check experiments where feasible.
- [ ] Task: Add guarded agentic experiments
  - [ ] Add Autonomous Agentic Testing for adversarial case generation, state-space exploration, failure triage, and test proposals in disposable sandboxes.
  - [ ] Grant agents no secrets, write authority to protected refs, merge authority, or required-check ownership; require minimized deterministic reproducers before promotion.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 7: Preview Canaries and Emerging Capabilities' (Protocol in workflow.md)

## Phase 8: Evidence, Documentation, and Observability

- [ ] Task: Implement the assurance manifest
  - [ ] Map controls to implementation, triggers, evidence, ownership, status, schema validation, and drift rejection.
- [ ] Task: Implement CI receipts and observability
  - [ ] Record workflow identity, commit, environment, command, duration, outcome, reliability, flakiness, cost, and truth boundary.
- [ ] Task: Update operator and contributor documentation
  - [ ] Document topology, trust boundaries, parity commands, remediation, release verification, rollback, and self-review.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 8: Evidence, Documentation, and Observability' (Protocol in workflow.md)

## Phase 9: End-to-End Delivery and Closure

- [ ] Task: Run the complete local acceptance harness
  - [ ] Run quality, unit, integration, end-to-end, smoke, mutation, property-based, DST, metamorphic, consumer-contract, security, packaging, docs, policy, representative agentic-canary, and release-rehearsal checks.
  - [ ] Record deviations, external gates, and preview limitations.
- [ ] Task: Perform solo-maintainer formal self-review
  - [ ] Review the specification, diff, permissions, trust boundaries, rollback, evidence, and absence of second-human gates.
- [ ] Task: Deliver through a pull request
  - [ ] Commit scoped changes with notes and track references, push, open a PR, and monitor all required checks.
  - [ ] Diagnose and fix failures until every required check passes.
- [ ] Task: Merge and reconcile
  - [ ] Merge only when green, verify post-merge workflows, synchronize main, remove the merged branch, and confirm a clean checkout and synchronized submodules.
- [ ] Task: Synchronize Conductor and project documentation
  - [ ] Record final repository and hosted evidence, task and checkpoint commits, registry status, and explicit deferred or blocked items.
- [ ] Task: Archive the completed track
  - [ ] Archive only after the final automated review, all green local and hosted gates, merge reconciliation, and post-merge verification.
  - [ ] Move the track to `conductor/archive/`, update the registry link, and preserve its complete evidence history.
- [ ] Task: Conductor - Automated Review, Remediation, and Checkpoint 'Phase 9: End-to-End Delivery and Closure' (Protocol in workflow.md)
