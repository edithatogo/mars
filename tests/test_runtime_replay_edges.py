"""Public replay contracts for serial, empty and optional-backend cases."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pymars import runtime

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def replay_case() -> tuple[dict, dict]:
    """Return the existing independent model and numerical reference pair."""
    spec = json.loads((FIXTURES / "model_spec_v1.json").read_text())
    reference = json.loads(
        (FIXTURES / "runtime_portability_fixture_v1.json").read_text()
    )
    return spec, reference


@pytest.fixture
def forbid_process_pool(monkeypatch):
    """Serial and empty requests must not initialize a process executor."""

    def unexpected_executor(*args, **kwargs):
        pytest.fail("A serial or empty replay initialized a process executor")

    monkeypatch.setattr(runtime, "ProcessPoolExecutor", unexpected_executor)


@pytest.mark.parametrize("operation", ["predict", "design_matrix"])
@pytest.mark.parametrize(("workers", "chunk_size"), [(None, 1), (1, 3), (4, 100)])
def test_cpu_cluster_serial_paths_match_reference(
    replay_case, forbid_process_pool, operation, workers, chunk_size
):
    """Default/single-worker and single-chunk requests preserve rows and values."""
    spec, reference = replay_case
    evaluate = getattr(runtime, f"{operation}_cpu_cluster")

    actual = evaluate(spec, reference["probe"], workers=workers, chunk_size=chunk_size)

    np.testing.assert_allclose(actual, reference[operation], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("operation", ["predict", "design_matrix"])
@pytest.mark.parametrize("mode", ["cpu_cluster", "distributed"])
def test_empty_replay_returns_no_results(
    replay_case, forbid_process_pool, operation, mode
):
    """An empty two-dimensional batch needs no workers or invented rows."""
    spec, _ = replay_case
    empty = np.empty((0, spec["feature_schema"]["n_features"]))
    evaluate = getattr(runtime, f"{operation}_{mode}")

    actual = evaluate(spec, empty, workers=3, chunk_size=1)

    assert isinstance(actual, np.ndarray)
    assert actual.size == 0
    assert actual.dtype == np.dtype(float)


@pytest.mark.parametrize("operation", ["predict", "design_matrix"])
def test_unordered_distributed_replay_preserves_result_membership(
    replay_case, operation
):
    """Opting out of order guarantees must still retain every numerical result."""
    spec, reference = replay_case
    evaluate = getattr(runtime, f"{operation}_distributed")

    actual = evaluate(
        spec, reference["probe"], workers=3, chunk_size=1, preserve_order=False
    )

    assert len(actual) == len(reference["probe"])
    np.testing.assert_allclose(
        sorted(actual.tolist()), sorted(reference[operation]), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    "backend",
    [None, SimpleNamespace(_IS_COMPILED=True)],
    ids=["absent", "missing-optional-methods"],
)
def test_public_replay_without_optional_native_capabilities(
    replay_case, monkeypatch, backend
):
    """Source-only and capability-limited installs retain portable replay APIs."""
    spec, reference = replay_case
    monkeypatch.setattr(runtime, "_rust_backend", backend)

    loaded = runtime.load_model_spec(json.dumps(spec))
    assert runtime.validate(loaded) == spec
    assert json.loads(runtime.export_model_json(loaded)) == spec
    assert runtime.inspect(loaded) == {
        "spec_version": spec["spec_version"],
        "model_type": spec["model_type"],
        "n_features": spec["feature_schema"]["n_features"],
        "n_basis_terms": len(spec["basis_terms"]),
        "metrics": spec["metrics"],
    }
    np.testing.assert_allclose(
        runtime.predict(loaded, reference["probe"]),
        reference["predict"],
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        runtime.design_matrix(loaded, reference["probe"]),
        reference["design_matrix"],
        rtol=1e-10,
        atol=1e-10,
    )
