"""Bounded raw CLI fits checked against analytic and rational oracles.

These tests exercise the public native CLI directly. They neither replace the
Python estimator's fitter nor enable its unsupported compiled training route.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "training_native_contract_v1.json"
CONTROLS = json.loads(FIXTURE.read_text())


def _value(case: dict, row: list[Fraction]) -> Fraction:
    """Evaluate a declared analytic function with exact rational arithmetic."""
    value = Fraction(case["intercept"])
    kind = case["kind"]
    if kind == "constant":
        return value
    if kind == "hinge":
        distance = row[0] - Fraction(case["knot"])
        if not case["right"]:
            distance = -distance
        return value + Fraction(case["slope"]) * max(Fraction(0), distance)
    value += Fraction(case["slope"]) * row[0]
    if kind in {"additive", "interaction"}:
        value += Fraction(case["slope_z"]) * row[1]
    if kind == "interaction":
        value += Fraction(case["interaction"]) * row[0] * row[1]
    return value


def _weighted_affine_oracle(
    rows: list[list[Fraction]], y: list[Fraction], weights: list[int]
) -> tuple[Fraction, Fraction]:
    """Solve weighted affine regression by exact two-variable Cramer's rule."""
    total = sum(weights)
    sum_x = sum(w * row[0] for w, row in zip(weights, rows, strict=True))
    sum_xx = sum(w * row[0] ** 2 for w, row in zip(weights, rows, strict=True))
    sum_y = sum(w * value for w, value in zip(weights, y, strict=True))
    sum_xy = sum(
        w * row[0] * value for w, row, value in zip(weights, rows, y, strict=True)
    )
    determinant = total * sum_xx - sum_x**2
    assert determinant > 0
    return (
        (sum_xx * sum_y - sum_x * sum_xy) / determinant,
        (total * sum_xy - sum_x * sum_y) / determinant,
    )


def _case_data(case: dict) -> tuple[dict, list[list[float]], list[Fraction]]:
    """Build predetermined training and disjoint holdout grids."""
    train = [[Fraction(i, 4)] for i in range(-16, 17)]
    holdout = [[Fraction(i, 8)] for i in range(-33, 34, 2)]
    feature_names = ["x"]
    if case["kind"] in {"additive", "interaction"}:
        train = [
            [Fraction(i, 2), Fraction(j, 2)] for i in range(-3, 4) for j in range(-3, 4)
        ]
        holdout = [
            [Fraction(i, 4), Fraction(j, 4)]
            for i in range(-7, 8, 2)
            for j in range(-7, 8, 2)
        ]
        feature_names.append("z")
    elif case["kind"] == "unused_trailing":
        train = [[row[0], Fraction(i % 5)] for i, row in enumerate(train)]
        holdout = [[row[0], Fraction(i % 7, 2)] for i, row in enumerate(holdout)]
        feature_names.append("unused")
    y = [_value(case, row) for row in train]
    weights = None
    if case.get("weights") == "zero_every_fifth":
        weights = [0 if i % 5 == 0 else 1 + i % 4 for i in range(len(train))]
    elif case.get("weights") == "one_to_four":
        weights = [1 + i % 4 for i in range(len(train))]
    rows = train + holdout
    expected = [_value(case, row) for row in rows]
    if case["kind"] == "weighted_noisy_affine":
        y = [value + Fraction(i % 3 - 1, 8) for i, value in enumerate(y)]
        assert weights is not None
        intercept, slope = _weighted_affine_oracle(train, y, weights)
        expected = [intercept + slope * row[0] for row in rows]
    params = (
        CONTROLS["default_params"] | case["params"] | {"feature_names": feature_names}
    )
    request = {
        "x": [[float(value) for value in row] for row in train],
        "y": [float(value) for value in y],
        "sample_weight": weights,
        "params": params,
    }
    return request, [[float(value) for value in row] for row in rows], expected


def _call(
    cli: str, arguments: list[str], audit_path: Path
) -> subprocess.CompletedProcess[str]:
    """Run an explicitly supplied native artifact without a shell."""
    environment = os.environ.copy()
    environment.pop("RUST_LOG", None)
    environment.pop("MARS_RUNTIME_TRACE", None)
    result = subprocess.run(  # noqa: S603
        [cli, *arguments], capture_output=True, text=True, timeout=30, env=environment
    )
    with audit_path.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "operation": arguments[0],
                    "arguments": arguments,
                    "returncode": result.returncode,
                    "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
                    "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
                }
            )
            + "\n"
        )
    return result


def _evaluate_case(case: dict, cli: str, tmp_path: Path) -> dict:
    """Fit, validate and predict, preserving all native output before assertions."""
    request, rows, expected = _case_data(case)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request, allow_nan=False) + "\n")
    audit_path = tmp_path / "native-calls.jsonl"
    result = _call(cli, ["fit", "--request-file", str(request_path)], audit_path)
    (tmp_path / "fit.stdout").write_text(result.stdout)
    (tmp_path / "fit.stderr").write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    spec = json.loads(result.stdout)
    spec_path = tmp_path / "model.json"
    spec_path.write_text(result.stdout)
    validation = _call(cli, ["validate", "--spec-file", str(spec_path)], audit_path)
    (tmp_path / "validate.stderr").write_text(validation.stderr)
    assert validation.returncode == 0, validation.stderr
    assert spec["feature_schema"]["n_features"] == len(request["x"][0])
    assert spec["feature_schema"]["feature_names"] == request["params"]["feature_names"]
    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps(rows, allow_nan=False) + "\n")
    replay = _call(
        cli,
        ["predict", "--spec-file", str(spec_path), "--rows-file", str(rows_path)],
        audit_path,
    )
    (tmp_path / "predict.stdout").write_text(replay.stdout)
    (tmp_path / "predict.stderr").write_text(replay.stderr)
    assert replay.returncode == 0, replay.stderr
    actual = json.loads(replay.stdout)
    assert len(actual) == len(expected)
    errors = []
    for value, rational in zip(actual, expected, strict=True):
        assert isinstance(value, (int, float)) and math.isfinite(value)
        assert math.isclose(
            value,
            float(rational),
            rel_tol=CONTROLS["relative_tolerance"],
            abs_tol=CONTROLS["absolute_tolerance"],
        ), (value, str(rational))
        errors.append(abs(value - float(rational)))
    operations = [
        json.loads(line)["operation"] for line in audit_path.read_text().splitlines()
    ]
    assert operations == ["fit", "validate", "predict"]
    report = {
        "case": case["id"],
        "fit_calls": operations.count("fit"),
        "validate_calls": operations.count("validate"),
        "predict_calls": operations.count("predict"),
        "predictions": len(actual),
        "held_out_predictions": len(rows) - len(request["x"]),
        "max_absolute_error": max(errors),
        "oracle": "exact rational analytic function or weighted two-variable Cramer solve",
        "basis_count": len(spec["basis_terms"]),
        "feature_schema": spec["feature_schema"],
    }
    (tmp_path / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


@pytest.mark.parametrize("case", CONTROLS["cases"], ids=lambda case: case["id"])
def test_native_training_analytic_contract(case: dict, tmp_path: Path) -> None:
    """Require replayable native fits and independent bounded numerical parity."""
    cli = os.environ.get("MARS_RUNTIME_BIN")
    if cli is None:
        pytest.skip("Set MARS_RUNTIME_BIN to an independently built native CLI")
    assert Path(cli).is_file(), "MARS_RUNTIME_BIN must name an existing CLI"
    _evaluate_case(case, cli, tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("sample_weight", [-1.0] + [1.0] * 32, "non-negative"),
        ("sample_weight", [0.0] * 33, "no valid rows"),
        ("sample_weight", [1.0], "length must match"),
        ("feature_names", ["x", "extra"], "feature_names length"),
        ("x", [[None]] * 33, "invalid type: null"),
    ],
    ids=["negative_weight", "zero_weights", "weight_shape", "name_shape", "missing_x"],
)
def test_native_training_refuses_invalid_request(
    field: str, value: list, error: str, tmp_path: Path
) -> None:
    """Count a real native fit refusal instead of substituting a Python guard."""
    cli = os.environ.get("MARS_RUNTIME_BIN")
    if cli is None:
        pytest.skip("Set MARS_RUNTIME_BIN to an independently built native CLI")
    request, _, _ = _case_data(CONTROLS["cases"][0])
    if field == "feature_names":
        request["params"][field] = value
    else:
        request[field] = value
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request, allow_nan=False) + "\n")
    audit_path = tmp_path / "native-calls.jsonl"
    result = _call(cli, ["fit", "--request-file", str(request_path)], audit_path)
    (tmp_path / "fit.stdout").write_text(result.stdout)
    (tmp_path / "fit.stderr").write_text(result.stderr)
    assert result.returncode != 0
    assert not result.stdout.strip(), "A refused fit must not emit a model"
    assert error in result.stderr
    calls = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert len(calls) == 1 and calls[0]["operation"] == "fit"
