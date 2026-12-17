"""Portable worker protocol contracts independent of subprocess aggregation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pymars import cluster_worker

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def worker_payload() -> dict:
    """Use the checked-in reference model without fitting another estimator."""
    reference = json.loads(
        (FIXTURES / "runtime_portability_fixture_v1.json").read_text()
    )
    return {
        "operation": "predict",
        "spec_json": (FIXTURES / "model_spec_v1.json").read_text(),
        "rows": reference["probe"],
    }


@pytest.mark.parametrize(
    "case", ["v1", "categorical", "interaction", "missingness", "combined"]
)
@pytest.mark.parametrize("operation", ["predict", "design_matrix"])
def test_worker_results_match_portability_references(case: str, operation: str) -> None:
    """Worker outputs must match independent persisted numerical references."""
    reference = json.loads(
        (FIXTURES / f"runtime_portability_fixture_{case}.json").read_text()
    )
    payload = {
        "operation": operation,
        "spec_json": (FIXTURES / f"model_spec_{case}.json").read_text(),
        "rows": reference["probe"],
    }

    response = cluster_worker.run_payload(payload)

    assert set(response) == {"result"}
    assert isinstance(response["result"], list)
    actual = np.asarray(response["result"], dtype=float)
    expected = np.asarray(reference[operation], dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True)
    decoded = json.loads(json.dumps(response))
    np.testing.assert_allclose(
        decoded["result"], expected, rtol=1e-10, atol=1e-10, equal_nan=True
    )


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("spec_json", None, TypeError, "spec_json"),
        ("spec_json", {}, TypeError, "spec_json"),
        ("rows", None, TypeError, "row data"),
        ("rows", {}, TypeError, "row data"),
        ("operation", None, ValueError, "Unsupported cluster worker operation"),
        ("operation", "fit", ValueError, "Unsupported cluster worker operation"),
    ],
)
def test_worker_rejects_invalid_envelopes(worker_payload, field, value, error, message):
    """Bad protocol fields must fail explicitly, rather than returning results."""
    worker_payload[field] = value

    with pytest.raises(error, match=message):
        cluster_worker.run_payload(worker_payload)


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("spec_version", None, TypeError, "spec_version"),
        ("spec_version", "preview", ValueError, "spec_version"),
        ("params", [], TypeError, "params"),
        ("feature_schema", [], TypeError, "feature_schema"),
        ("basis_terms", {}, TypeError, "basis_terms"),
        ("coefficients", {}, TypeError, "coefficients"),
    ],
)
def test_worker_validates_embedded_model_schema(
    worker_payload, field, value, error, message
):
    """An envelope with valid JSON still has to carry a valid model schema."""
    spec = json.loads(worker_payload["spec_json"])
    spec[field] = value
    worker_payload["spec_json"] = json.dumps(spec)

    with pytest.raises(error, match=message):
        cluster_worker.run_payload(worker_payload)


def test_worker_rejects_non_object_model(worker_payload):
    """A JSON array cannot stand in for a model object."""
    worker_payload["spec_json"] = "[]"

    with pytest.raises(TypeError, match="JSON object"):
        cluster_worker.run_payload(worker_payload)


@pytest.mark.parametrize("invalid_part", ["feature_count", "basis_term"])
def test_worker_rejects_invalid_model_structure(worker_payload, invalid_part):
    """Feature dimensions and basis entries must remain usable model data."""
    spec = json.loads(worker_payload["spec_json"])
    if invalid_part == "feature_count":
        spec["feature_schema"]["n_features"] = -1
        error, message = ValueError, "n_features"
    else:
        spec["basis_terms"][0] = None
        error, message = TypeError, "Basis term"
    worker_payload["spec_json"] = json.dumps(spec)

    with pytest.raises(error, match=message):
        cluster_worker.run_payload(worker_payload)


@pytest.mark.parametrize("use_process_argv", [False, True])
def test_worker_main_emits_one_json_response(
    worker_payload, tmp_path, monkeypatch, capsys, use_process_argv
):
    """The command entrypoint accepts a payload file and emits a clean JSON line."""
    payload_path = tmp_path / "worker request.json"
    payload_path.write_text(json.dumps(worker_payload))
    monkeypatch.setattr(sys, "argv", ["pymars.cluster_worker", str(payload_path)])

    result = cluster_worker.main(None if use_process_argv else [str(payload_path)])

    output = capsys.readouterr()
    reference = json.loads(
        (FIXTURES / "runtime_portability_fixture_v1.json").read_text()
    )
    assert result == 0
    assert output.out.endswith("\n")
    assert len(output.out.splitlines()) == 1
    np.testing.assert_allclose(json.loads(output.out)["result"], reference["predict"])


@pytest.mark.parametrize("argv", [[], ["one.json", "two.json"]])
def test_worker_main_rejects_incorrect_argument_count(argv, capsys):
    """Usage errors must not emit a response that a parent could accept."""
    with pytest.raises(SystemExit, match="Usage:"):
        cluster_worker.main(argv)
    assert capsys.readouterr().out == ""


def test_worker_main_rejects_invalid_json_before_output(tmp_path, capsys):
    """Malformed request files must not produce partial successful output."""
    payload_path = tmp_path / "broken.json"
    payload_path.write_text("{")

    with pytest.raises(json.JSONDecodeError):
        cluster_worker.main([str(payload_path)])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("field", ["spec_json", "rows"])
def test_worker_rejects_missing_required_fields(worker_payload, field):
    """A missing envelope field is a protocol error, not an empty request."""
    worker_payload.pop(field)
    with pytest.raises(TypeError):
        cluster_worker.run_payload(worker_payload)


def test_worker_main_missing_payload_emits_no_results(tmp_path, capsys):
    """An absent request file cannot produce a successful response."""
    with pytest.raises(FileNotFoundError):
        cluster_worker.main([str(tmp_path / "missing.json")])
    assert capsys.readouterr().out == ""
