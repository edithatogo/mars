"""Contract checks for the supported Python interpreter floor."""

from __future__ import annotations

import configparser
import json
import tomllib
from pathlib import Path

import yaml
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]


def test_python_metadata_rejects_unsupported_interpreters() -> None:
    """Modern and legacy package metadata enforce the same interpreter floor."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    supported = SpecifierSet(project["project"]["requires-python"])
    assert "3.10.99" not in supported
    assert "3.11.0" in supported
    assert "3.12.0" in supported

    legacy = configparser.ConfigParser()
    legacy.read(ROOT / "setup.cfg", encoding="utf-8")
    assert SpecifierSet(legacy["options"]["python_requires"]) == supported
    classifiers = project["project"]["classifiers"]
    assert "Programming Language :: Python :: 3.10" not in classifiers

    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    assert "Python >=3.11" in codemeta["softwareRequirements"]


def test_ci_installs_the_declared_interpreter_from_the_committed_lock() -> None:
    """The matrix exercises the minimum version instead of uv's default Python."""
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["test"]
    versions = job["strategy"]["matrix"]["python-version"]
    assert "3.11" in versions
    assert all(tuple(map(int, version.split("."))) >= (3, 11) for version in versions)
    install = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Install dependencies"
    )
    assert "--locked" in install
    assert "--python ${{ matrix.python-version }}" in install
