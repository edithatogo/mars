"""Unavailable fit scores survive portable model import and re-export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pymars import Earth
from pymars._model_spec import BasisTermSpec, model_to_spec, spec_to_model


@pytest.mark.parametrize("score", [None, 0.0, 1.25])
def test_basis_score_roundtrip_preserves_missingness(score: float | None) -> None:
    """Null is unavailable; numeric zero and finite scores remain observed."""
    payload = {"kind": "constant", "gcv_score": score, "rss_score": score}
    restored = BasisTermSpec.from_dict(payload).to_dict()
    assert restored["gcv_score"] == score
    assert restored["rss_score"] == score


def test_omitted_basis_scores_keep_version_one_defaults() -> None:
    """Older minimal specifications retain their numeric zero defaults."""
    restored = BasisTermSpec.from_dict({"kind": "constant"}).to_dict()
    assert restored["gcv_score"] == 0.0
    assert restored["rss_score"] == 0.0


def test_missing_scores_survive_nested_model_prediction_and_reexport() -> None:
    """Preserve unknown interaction scores across repeated imports."""
    source = Path(__file__).parent / "fixtures" / "model_spec_interaction.json"
    spec = json.loads(source.read_text())
    spec["metrics"] = {"rss": None, "mse": None, "gcv": None}
    for term in spec["basis_terms"]:
        term["gcv_score"] = None
        term["rss_score"] = 0.0
    interaction = spec["basis_terms"][-1]
    interaction["parent1"].update(gcv_score=None, rss_score=1.25)
    interaction["parent2"].update(gcv_score=0.0, rss_score=None)
    model = spec_to_model(spec, Earth)
    probes = np.array([[0.0, 0.0], [1.0, 2.0], [-2.0, 0.5]])
    expected = 0.5 + probes[:, 0] - 0.5 * probes[:, 1] + 2 * probes.prod(axis=1)
    np.testing.assert_array_equal(model.predict(probes), expected)
    for _ in range(2):
        exported = json.loads(model.export_model(format="json"))
        assert exported == model_to_spec(model)
        assert exported["metrics"] == spec["metrics"]
        for term in exported["basis_terms"]:
            assert term["gcv_score"] is None
            assert term["rss_score"] == 0.0
        parents = exported["basis_terms"][-1]
        assert parents["parent1"]["gcv_score"] is None
        assert parents["parent1"]["rss_score"] == 1.25
        assert parents["parent2"]["gcv_score"] == 0.0
        assert parents["parent2"]["rss_score"] is None
        model = spec_to_model(json.loads(json.dumps(exported, allow_nan=False)), Earth)
        np.testing.assert_array_equal(model.predict(probes), expected)
