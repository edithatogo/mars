"""Synthetic contracts for source-bound, isolated MARS coverage publication."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import coverage
import pytest
import yaml
from defusedxml.ElementTree import fromstring

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
GIT = shutil.which("git")
SOURCE = """\"\"\"Synthetic source only.\"\"\"
def choose(value):
    if value:
        return 1
    return 0

def excluded():  # pragma: no cover
    return -1
"""


def _git(repository: Path, *arguments: str) -> str:
    """Run local Git fixture operations without a shell or remote access."""
    assert GIT is not None
    result = subprocess.run(  # noqa: S603 - fixed local Git executable and synthetic fixture argv.
        [GIT, "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def _capture(repository: Path, *, branch: bool = False) -> dict:
    """Produce genuine coverage in a child without disturbing pytest's collector."""
    script = "\n".join(
        [
            "import runpy",
            "from coverage import Coverage",
            f"measurement = Coverage(config_file='pyproject.toml', branch={branch!r})",
            "measurement.start()",
            "runpy.run_path('pymars/example.py')['choose'](True)",
            "measurement.stop()",
            "measurement.save()",
            "measurement.json_report(outfile='raw.json')",
            "measurement.xml_report(outfile='coverage.xml')",
        ]
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COVERAGE_", "COV_CORE_"))
    }
    subprocess.run(  # noqa: S603 - fixed interpreter and literal synthetic coverage program.
        [sys.executable, "-c", script],
        cwd=repository,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return importlib.import_module("tools.prepare_codecov_report").read_report(
        repository / "raw.json"
    )


@pytest.fixture
def measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, str, dict]]:
    """Create an exact committed fixture and its real line-only native database."""
    repository = tmp_path / "repository"
    (repository / "pymars").mkdir(parents=True)
    (repository / "pymars/__init__.py").write_text("")
    (repository / "pymars/example.py").write_text(SOURCE)
    (repository / "pymars/unexecuted.py").write_text("VALUE = 2\n")
    (repository / "pyproject.toml").write_text(
        '[tool.coverage.run]\nsource = ["pymars"]\n'
        '[tool.coverage.report]\nexclude_lines = ["pragma: no cover"]\n'
    )
    (repository / "uv.lock").write_text(
        'version = 1\n[[package]]\nname = "coverage"\n'
        f'version = "{coverage.__version__}"\n'
    )
    _git(repository, "init", "--quiet")
    _git(repository, "config", "core.autocrlf", "false")
    _git(repository, "add", "pymars", "pyproject.toml", "uv.lock")
    _git(
        repository,
        "-c",
        "user.name=Synthetic Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "test: synthetic coverage fixture",
    )
    commit = _git(repository, "rev-parse", "HEAD")
    document = _capture(repository)
    previous_directory = Path.cwd()
    monkeypatch.chdir(repository)
    try:
        yield repository, commit, document
    finally:
        monkeypatch.chdir(previous_directory)
        coverage.files.set_relative_directory()


def _normalise(measured: tuple[Path, str, dict]) -> tuple[bytes, dict]:
    module = importlib.import_module("tools.prepare_codecov_report")
    repository, commit, document = measured
    active = coverage.Coverage.current()
    try:
        return module.normalise(document, repository=repository, commit=commit)
    finally:
        assert coverage.Coverage.current() is active


def test_real_line_measurement_keeps_complete_paths_and_unexecuted_files(measured):
    """The actual native database, rather than invented counters, defines coverage."""
    report, receipt = _normalise(measured)
    root = fromstring(report)
    paths = {
        item.get("filename")
        for item in root.findall("./packages/package/classes/class")
    }
    assert paths == {"pymars/__init__.py", "pymars/example.py", "pymars/unexecuted.py"}
    assert (
        receipt["totals"]["num_statements"] == measured[2]["totals"]["num_statements"]
    )
    assert receipt["totals"]["covered_lines"] == measured[2]["totals"]["covered_lines"]
    assert receipt["totals"]["num_branches"] == 0
    assert receipt["measurement"] == "native_pymars_line_coverage"
    assert receipt["source_sha"] == measured[1]
    assert receipt["report"]["sha256"] == hashlib.sha256(report).hexdigest()
    assert receipt["workflow_run_id"] is None
    assert receipt["workflow_run_attempt"] is None
    assert not root.findall(".//line[@branch]")
    assert all(
        item.get("hits") == "0"
        for item in root.findall(
            "./packages/package/classes/class[@filename='pymars/unexecuted.py']/lines/line"
        )
    )


@pytest.mark.parametrize(
    "change", ["source", "config", "lock", "untracked", "missing", "symlink", "eol"]
)
def test_changed_source_or_configuration_is_rejected(measured, change):
    """The measurement binds raw tracked bytes, including checkout EOL changes."""
    repository, _, document = measured
    path = repository / "pymars/example.py"
    if change == "source":
        path.write_text(SOURCE.replace("return 1", "return 9"))
    elif change == "config":
        with (repository / "pyproject.toml").open("a") as stream:
            stream.write("precision = 1\n")
    elif change == "lock":
        with (repository / "uv.lock").open("a") as stream:
            stream.write("# changed\n")
    elif change == "untracked":
        (repository / "pymars/extra.py").write_text("VALUE = 3\n")
        document["files"]["pymars/extra.py"] = copy.deepcopy(
            document["files"]["pymars/unexecuted.py"]
        )
    elif change == "missing":
        del document["files"]["pymars/unexecuted.py"]
    elif change == "symlink":
        target = repository.parent / "external.py"
        target.write_text(SOURCE)
        path.unlink()
        path.symlink_to(target)
    else:
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        _git(repository, "config", "core.autocrlf", "true")
    with pytest.raises(ValueError):
        _normalise(measured)


@pytest.mark.parametrize(
    "change",
    [
        "covered",
        "missing",
        "summary",
        "total",
        "duplicate",
        "outside",
        "excluded",
        "version",
        "branches",
        "boolean",
        "path",
    ],
)
def test_forged_measurements_are_rejected(measured, change):
    """Fresh source analysis and the native database reject contradictory input."""
    document = measured[2]
    entry = document["files"]["pymars/example.py"]
    if change == "covered":
        number = entry["missing_lines"].pop()
        entry["executed_lines"].append(number)
    elif change == "missing":
        number = entry["executed_lines"].pop()
        entry["missing_lines"].append(number)
    elif change == "summary":
        entry["summary"]["num_statements"] += 1
    elif change == "total":
        document["totals"]["covered_lines"] += 1
    elif change == "duplicate":
        entry["executed_lines"].append(entry["executed_lines"][0])
    elif change == "outside":
        entry["executed_lines"].append(len(SOURCE.splitlines()) + 1)
    elif change == "excluded":
        entry["excluded_lines"].append(1)
    elif change == "version":
        document["meta"]["version"] = "0.0.0"
    elif change == "branches":
        entry["executed_branches"] = [[3, 4]]
    elif change == "boolean":
        entry["summary"]["covered_lines"] = True
    else:
        document["files"]["../example.py"] = document["files"].pop("pymars/example.py")
    with pytest.raises(ValueError):
        _normalise(measured)


def test_branch_profile_is_not_silently_converted_to_line_only(measured):
    """A changed measurement profile requires an explicit compatible publisher."""
    repository, commit, _ = measured
    with pytest.raises(ValueError):
        _normalise((repository, commit, _capture(repository, branch=True)))


def test_wrong_commit_is_rejected(measured):
    """A valid report cannot be attributed to another revision."""
    repository, _, document = measured
    with pytest.raises(ValueError):
        _normalise((repository, "0" * 40, document))


def test_missing_database_is_rejected(measured):
    """The report alone cannot establish native execution."""
    (measured[0] / ".coverage").unlink()
    with pytest.raises(ValueError):
        _normalise(measured)


def test_unknown_report_attributes_are_not_published(measured):
    """The output is reconstructed from validated paths and numeric states only."""
    measured[2]["source_text"] = "synthetic-not-for-publication"
    measured[2]["files"]["pymars/example.py"]["payload"] = (
        "synthetic-not-for-publication"
    )
    report, receipt = _normalise(measured)
    assert b"synthetic-not-for-publication" not in report
    assert "synthetic-not-for-publication" not in json.dumps(receipt)


def test_report_reader_rejects_duplicate_keys_and_nonfinite(tmp_path):
    """Ambiguous JSON and non-finite counters fail before normalization."""
    module = importlib.import_module("tools.prepare_codecov_report")
    path = tmp_path / "report.json"
    for raw in ('{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}'):
        path.write_text(raw)
        with pytest.raises(ValueError):
            module.read_report(path)


def test_workflow_preserves_native_matrix_and_moves_oidc_to_data_only_job():
    """Every native lane remains required before a bounded artifact publisher."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    producer = jobs["test"]
    assert producer["strategy"]["matrix"] == {
        "os": ["ubuntu-latest", "macos-latest", "windows-latest"],
        "python-version": ["3.14"],
    }
    commands = [step.get("run", "") for step in producer["steps"]]
    assert (
        "uv sync --locked --extra dev --python ${{ matrix.python-version }}" in commands
    )
    assert any(
        command.strip()
        == "uv run pytest tests/ -q --tb=short -x --cov=pymars --cov-report=term-missing --cov-report=xml --cov-fail-under=90"
        for command in commands
    )
    assert all(
        "codecov/codecov-action" not in step.get("uses", "")
        for step in producer["steps"]
    )
    publisher = jobs["publish-coverage"]
    assert publisher["needs"] == ["test"]
    assert publisher["permissions"] == {"contents": "read", "id-token": "write"}
    assert "head.repo.full_name == github.repository" in publisher["if"]
    assert "head.repo.fork == false" in publisher["if"]
    assert not any("checkout" in step.get("uses", "") for step in publisher["steps"])
    upload = next(
        step
        for step in publisher["steps"]
        if "codecov/codecov-action" in step.get("uses", "")
    )
    settings = upload["with"]
    assert settings["use_oidc"] is True
    assert settings["fail_ci_if_error"] is True
    assert all(
        settings[name] is True
        for name in (
            "disable_search",
            "disable_file_fixes",
            "disable_safe_directory",
            "disable_telem",
            "cleanup",
        )
    )
    assert settings["plugins"] == "noop"
    assert settings["version"] == "v11.3.2"
    assert "token" not in settings
    assert settings["files"].startswith("${{ runner.temp }}/mars-received-coverage/")
    assert (
        settings["working-directory"]
        == settings["root_dir"]
        == "${{ runner.temp }}/mars-empty-publisher"
    )
    download = next(
        step
        for step in publisher["steps"]
        if "download-artifact" in step.get("uses", "")
    )
    assert download["with"]["artifact-ids"] == "${{ needs.test.outputs.artifact-id }}"
    assert download["with"]["digest-mismatch"] == "error"
    assert "github-token" not in download["with"]
    assert "runner." not in json.dumps(publisher.get("env", {}))


def _artifact(measured: tuple[Path, str, dict]) -> tuple[Path, dict]:
    """Exercise the public CLI API with explicitly synthetic workflow identities."""
    repository, commit, document = measured
    module = importlib.import_module("tools.prepare_codecov_report")
    raw = repository / "raw.json"
    raw.write_text(json.dumps(document))
    output = repository.parent / "publication"
    assert (
        module.main(
            [
                "--input",
                str(raw),
                "--source-sha",
                commit,
                "--run-id",
                "111",
                "--run-attempt",
                "2",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    return output, json.loads((output / "receipt.json").read_text())


def _verifier() -> str:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["publish-coverage"]["steps"]
    command = next(step["run"] for step in steps if step.get("id") == "verified")
    return command.split("python3 - <<'PYCODE'\n", 1)[1].rsplit("\nPYCODE", 1)[0]


def _verify(
    directory: Path,
    commit: str,
    *,
    empty: Path | None = None,
    expected: dict | None = None,
) -> subprocess.CompletedProcess:
    environment = os.environ.copy()
    environment.update(
        ARTIFACT_DIRECTORY=str(directory),
        EMPTY_WORKING_DIRECTORY=str(empty or directory.parent / "empty"),
        EXPECTED_SOURCE_SHA=commit,
        EXPECTED_REPORT_SHA256=hashlib.sha256(
            (directory / "coverage.xml").read_bytes()
        ).hexdigest(),
        EXPECTED_RECEIPT_SHA256=hashlib.sha256(
            (directory / "receipt.json").read_bytes()
        ).hexdigest(),
        GITHUB_SHA=commit,
        GITHUB_RUN_ID="111",
        GITHUB_RUN_ATTEMPT="2",
    )
    if expected:
        environment.update(expected)
    return subprocess.run(  # noqa: S603 - fixed interpreter, reviewed literal workflow verifier, synthetic data.
        [sys.executable, "-c", _verifier()],
        cwd=directory.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_public_api_writes_only_bound_artifact_and_literal_verifier_accepts(measured):
    """Actual producer postimages pass the exact no-checkout verifier code."""
    directory, receipt = _artifact(measured)
    assert {item.name for item in directory.iterdir()} == {
        "coverage.xml",
        "receipt.json",
    }
    assert (
        receipt["native_json_sha256"]
        == hashlib.sha256((measured[0] / "raw.json").read_bytes()).hexdigest()
    )
    assert (
        receipt["database_sha256"]
        == hashlib.sha256((measured[0] / ".coverage").read_bytes()).hexdigest()
    )
    result = _verify(directory, measured[1])
    assert result.returncode == 0, result.stderr
    assert (
        json.loads(result.stdout)["num_statements"]
        == receipt["totals"]["num_statements"]
    )
    assert list((directory.parent / "empty").iterdir()) == []


@pytest.mark.parametrize(
    "change",
    [
        "report_digest",
        "receipt_digest",
        "source",
        "run",
        "attempt",
        "extra",
        "symlink",
        "path",
        "branch",
        "counter",
        "wrapper",
        "nested",
        "inventory",
        "empty_root",
        "local_identity",
    ],
)
def test_literal_publisher_rejects_wrong_identity_or_changed_artifact(measured, change):
    """Run the real inline verifier against bounded synthetic failure cases."""
    directory, receipt = _artifact(measured)
    report_path = directory / "coverage.xml"
    receipt_path = directory / "receipt.json"
    expected = {}
    empty = None
    if change == "report_digest":
        expected["EXPECTED_REPORT_SHA256"] = "0" * 64
    elif change == "receipt_digest":
        expected["EXPECTED_RECEIPT_SHA256"] = "0" * 64
    elif change == "source":
        receipt["source_sha"] = "0" * 40
    elif change == "run":
        receipt["workflow_run_id"] = "112"
    elif change == "attempt":
        receipt["workflow_run_attempt"] = "1"
    elif change == "extra":
        (directory / "unexpected.txt").write_text("synthetic")
    elif change == "symlink":
        saved = directory.parent / "saved.xml"
        report_path.rename(saved)
        report_path.symlink_to(saved)
    elif change == "path":
        receipt["source_files"][0]["path"] = "pymars/../example.py"
    elif change == "inventory":
        receipt["source_files"].pop()
    elif change == "empty_root":
        empty = directory
    elif change == "local_identity":
        receipt["workflow_run_id"] = None
        receipt["workflow_run_attempt"] = None
    else:
        root = fromstring(report_path.read_bytes())
        if change == "branch":
            root.find(".//line").set("branch", "true")
        elif change == "counter":
            root.set("lines-covered", "999")
        elif change == "wrapper":
            wrapper = ElementTree.Element("wrapper")
            wrapper.append(root)
            root = wrapper
        else:
            ElementTree.SubElement(root.find(".//line"), "unexpected")
        report_path.write_bytes(ElementTree.tostring(root))
        receipt["report"]["sha256"] = hashlib.sha256(
            report_path.read_bytes()
        ).hexdigest()
        receipt["report"]["bytes"] = report_path.stat().st_size
    receipt_path.write_text(json.dumps(receipt))
    result = _verify(directory, measured[1], empty=empty, expected=expected)
    assert result.returncode != 0
    assert not (directory.parent / "empty").exists()


def test_cli_refuses_output_in_checkout_and_invalid_run_identity(measured):
    """Local raw measurements cannot be mistaken for an allowed hosted artifact."""
    module = importlib.import_module("tools.prepare_codecov_report")
    repository, commit, document = measured
    with pytest.raises(ValueError, match="outside"):
        module.main(
            [
                "--input",
                str(repository / "raw.json"),
                "--source-sha",
                commit,
                "--output",
                str(repository / "published"),
            ]
        )
    with pytest.raises(ValueError, match="workflow identity"):
        module.normalise(
            document, repository=repository, commit=commit, workflow_run_id="0"
        )
    assert not (repository / "published").exists()


def test_reader_rejects_empty_and_symbolic_report(tmp_path):
    """The source-side reader does not follow report links or accept empty files."""
    module = importlib.import_module("tools.prepare_codecov_report")
    empty = tmp_path / "empty.json"
    empty.write_text("")
    with pytest.raises(ValueError):
        module.read_report(empty)
    target = tmp_path / "target.json"
    target.write_text("{}")
    alias = tmp_path / "alias.json"
    alias.symlink_to(target)
    with pytest.raises(ValueError):
        module.read_report(alias)


def test_windows_native_json_paths_preserve_the_same_source_identity(measured):
    """Native Windows separators normalize without changing measured source bytes."""
    repository, commit, document = measured
    expected_report, expected_receipt = _normalise(measured)
    windows = copy.deepcopy(document)
    windows["files"] = {
        name.replace("/", "\\"): value for name, value in document["files"].items()
    }
    actual_report, actual_receipt = _normalise((repository, commit, windows))
    assert actual_report == expected_report
    assert actual_receipt == expected_receipt


@pytest.mark.parametrize(
    "path",
    [
        "C:\\pymars\\example.py",
        "\\\\server\\pymars\\example.py",
        "pymars\\..\\example.py",
        "pymars\\folder/example.py",
        "pymars\\\\example.py",
        "pymars\\.\\example.py",
    ],
)
def test_noncanonical_windows_paths_are_rejected(measured, path):
    """Only one unambiguous relative source path representation is admitted."""
    document = measured[2]
    document["files"][path] = document["files"].pop("pymars/example.py")
    with pytest.raises(ValueError):
        _normalise(measured)


def test_native_path_aliases_are_rejected(measured):
    """A second spelling cannot create two records for the same Git source."""
    document = measured[2]
    document["files"]["pymars\\example.py"] = copy.deepcopy(
        document["files"]["pymars/example.py"]
    )
    with pytest.raises(ValueError):
        _normalise(measured)
