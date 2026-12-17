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
    assert "3.13.99" not in supported
    assert "3.14.0" in supported

    legacy = configparser.ConfigParser()
    legacy.read(ROOT / "setup.cfg", encoding="utf-8")
    assert SpecifierSet(legacy["options"]["python_requires"]) == supported
    classifiers = project["project"]["classifiers"]
    assert "Programming Language :: Python :: 3.14" in classifiers
    assert not any(
        f"Programming Language :: Python :: 3.{minor}" in classifiers
        for minor in range(14)
    )

    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    assert "Python >=3.14" in codemeta["softwareRequirements"]
    assert project["tool"]["ruff"]["target-version"] == "py314"
    assert project["tool"]["ty"]["environment"]["python-version"] == "3.14"


def test_ci_installs_the_declared_interpreter_from_the_committed_lock() -> None:
    """The matrix exercises the minimum version instead of uv's default Python."""
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["test"]
    versions = job["strategy"]["matrix"]["python-version"]
    assert versions == ["3.14"]
    install = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Install dependencies"
    )
    assert "--locked" in install
    assert "--python ${{ matrix.python-version }}" in install

    test_command = next(
        step["run"] for step in job["steps"] if step.get("name") == "Run tests"
    )
    assert "--cov=pymars" in test_command
    assert "--cov-report=xml" in test_command
    assert "--cov-fail-under=90" in test_command

    tox = configparser.ConfigParser()
    tox.read(ROOT / "tox.ini", encoding="utf-8")
    assert tox["tox"]["envlist"] == "py314"
