# Model Spec

Portable `ModelSpec` artifacts are the shared runtime contract between
language bindings.

The current implementation supports:

- validation
- `design_matrix`
- `predict`
- export and import of portable specs

Explicit `null` values for a basis term's `gcv_score` or `rss_score` mean
that the score is unavailable. Import and re-export preserve that missingness,
including nested interaction parents. A measured `0.0` remains zero. These
scores do not participate in prediction. Internally, imported unavailable
scores use a non-finite sentinel; the portable JSON exporter writes `null`,
never `NaN`. Omitted scores retain the version 1.0 default of `0.0` for
compatibility with older minimal specifications.

Preserving a missing fit score supplies no new training, uncertainty or
scientific validation evidence.

See [Rust Core](rust_core.md) and [Binding ABI and API Contract](binding_abi_contract.md)
for the runtime boundary.
