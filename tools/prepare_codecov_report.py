"""Publish only line coverage bound to the tested MARS source and native database."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tomllib
from collections import Counter
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import coverage

MAX_REPORT_BYTES = 32 * 1024 * 1024
MAX_DATABASE_BYTES = 64 * 1024 * 1024
GIT = shutil.which("git")


def _object(value: object) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("coverage value must be an object with string keys")
    return value


def _integer(value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ValueError("coverage counter must be a bounded integer")
    return value


def _pairs(items: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(_value: str) -> object:
    raise ValueError("non-finite JSON value is forbidden")


def _regular_bytes(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("measurement must be a bounded regular file")
    return path.read_bytes()


def _canonical_report(value: object) -> dict:
    document = dict(_object(value))
    files = {}
    for name, entry in _object(document.get("files")).items():
        # coverage.py retains native Windows separators in JSON file names.
        if ":" in name or ("/" in name and "\\" in name):
            raise ValueError("source path has a drive or mixed separators")
        canonical = name.replace("\\", "/")
        parts = canonical.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("source path must be canonical and relative")
        if canonical in files:
            raise ValueError("duplicate native source path alias")
        files[canonical] = entry
    document["files"] = files
    return document


def read_report(path: Path) -> object:
    """Read bounded native JSON without duplicate keys or non-finite values."""
    return _canonical_report(
        json.loads(
            _regular_bytes(path, MAX_REPORT_BYTES),
            object_pairs_hook=_pairs,
            parse_constant=_constant,
        )
    )


def _git(repository: Path, *arguments: str) -> bytes:
    if GIT is None:
        raise ValueError("Git is required for source identity validation")
    result = subprocess.run(  # noqa: S603 - native Git, validated revision/blob IDs, fixed subcommands, no shell.
        [GIT, "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return result.stdout


def _inventory(repository: Path, commit: str) -> dict[str, str]:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("source revision must be a full Git SHA")
    if _git(repository, "rev-parse", "HEAD").decode().strip() != commit:
        raise ValueError("source revision differs from tested checkout")
    inventory = {}
    for entry in _git(repository, "ls-tree", "-r", "-z", commit, "--", "pymars").split(
        b"\0"
    ):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        name = raw_name.decode("utf-8")
        if not name.endswith(".py"):
            continue
        mode, kind, blob = metadata.decode().split()
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError("measured source must be a regular tracked file")
        inventory[name] = blob
    if not inventory:
        raise ValueError("tracked source inventory is empty")
    return inventory


def _source(repository: Path, name: str, blob: str) -> bytes:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name or "\\" in name:
        raise ValueError("source path must be canonical and relative")
    local = repository / name
    if local.is_symlink() or not local.is_file() or local.resolve() != local:
        raise ValueError("source must be a contained regular file")
    raw = local.read_bytes()
    if len(raw) > MAX_REPORT_BYTES or raw != _git(repository, "cat-file", "blob", blob):
        raise ValueError("source bytes differ from the tested Git tree")
    return raw


def _configuration(repository: Path, commit: str, name: str) -> tuple[bytes, dict]:
    blob = _git(repository, "rev-parse", f"{commit}:{name}").decode().strip()
    raw = _source(repository, name, blob)
    return raw, {"git_blob_sha": blob, "sha256": hashlib.sha256(raw).hexdigest()}


def _lines(value: object, limit: int) -> set[int]:
    if not isinstance(value, list):
        raise TypeError("measured lines must be a list")
    result = set()
    for item in value:
        number = _integer(item, minimum=1)
        if number > limit or number in result:
            raise ValueError("measured line is duplicate or outside source")
        result.add(number)
    return result


def _summary(value: object, expected: dict[str, int]) -> None:
    summary = _object(value)
    for key, number in expected.items():
        if _integer(summary.get(key)) != number:
            raise ValueError("summary differs from validated measurements")
    for key in (
        "num_branches",
        "covered_branches",
        "missing_branches",
        "num_partial_branches",
    ):
        if key in summary and _integer(summary[key]) != 0:
            raise ValueError("line-only measurement must not contain branch counters")


def normalise(
    value: object,
    *,
    repository: Path,
    commit: str,
    workflow_run_id: str | None = None,
    workflow_run_attempt: str | None = None,
) -> tuple[bytes, dict]:
    """Reconstruct a minimal report from complete source and real line states."""
    repository = repository.resolve()
    if Path.cwd().resolve() != repository:
        raise ValueError("normalize from the tested repository root")
    for identity in (workflow_run_id, workflow_run_attempt):
        if identity is not None and not re.fullmatch(r"[1-9][0-9]*", identity):
            raise ValueError("workflow identity must be a positive decimal string")
    document = _canonical_report(value)
    meta = _object(document.get("meta"))
    if type(meta.get("format")) is not int or meta["format"] != 3:
        raise ValueError("coverage JSON format 3 is required")
    if meta.get("branch_coverage") is not False:
        raise ValueError("the existing native line-only profile is required")
    inventory = _inventory(repository, commit)
    files = _object(document.get("files"))
    if files.keys() != inventory.keys():
        raise ValueError("report differs from complete tracked source inventory")
    _, configuration = _configuration(repository, commit, "pyproject.toml")
    lock_bytes, lock_identity = _configuration(repository, commit, "uv.lock")
    versions = [
        entry["version"]
        for entry in tomllib.loads(lock_bytes.decode())["package"]
        if entry["name"] == "coverage"
    ]
    if (
        versions != [coverage.__version__]
        or meta.get("version") != coverage.__version__
    ):
        raise ValueError("report or runtime differs from locked coverage version")
    database = repository / ".coverage"
    database_hash = hashlib.sha256(
        _regular_bytes(database, MAX_DATABASE_BYTES)
    ).hexdigest()
    analyser = coverage.Coverage(
        data_file=str(database), config_file=str(repository / "pyproject.toml")
    )
    analyser.load()
    if analyser.get_data().has_arcs() or analyser.config.branch:
        raise ValueError("the native database must retain the line-only profile")
    measured = {Path(name).resolve() for name in analyser.get_data().measured_files()}
    if not measured or not measured <= {repository / name for name in inventory}:
        raise ValueError("database contains missing or out-of-scope measurements")
    native_xml_hash = hashlib.sha256(
        _regular_bytes(repository / "coverage.xml", MAX_REPORT_BYTES)
    ).hexdigest()
    root = ElementTree.Element("coverage", version=coverage.__version__, complexity="0")
    ElementTree.SubElement(ElementTree.SubElement(root, "sources"), "source").text = "."
    package = ElementTree.SubElement(
        ElementTree.SubElement(root, "packages"), "package", name="pymars"
    )
    classes = ElementTree.SubElement(package, "classes")
    totals = Counter()
    source_files = []
    for name in sorted(files):
        raw = _source(repository, name, inventory[name])
        length = len(raw.decode("utf-8").splitlines())
        entry = _object(files[name])
        executed = _lines(entry.get("executed_lines"), length)
        missing = _lines(entry.get("missing_lines"), length)
        # Native analysis may exclude a virtual EOF token; executable lines may not.
        excluded = _lines(entry.get("excluded_lines"), length + 1)
        statements = executed | missing
        if executed & missing or statements & excluded:
            raise ValueError("executed, missing and excluded lines overlap")
        _, actual_statements, actual_excluded, actual_missing, _ = analyser.analysis2(
            str(repository / name)
        )
        if statements != set(actual_statements) or excluded != set(actual_excluded):
            raise ValueError("report differs from executable source analysis")
        if missing != set(actual_missing) or executed != set(actual_statements) - set(
            actual_missing
        ):
            raise ValueError("report execution differs from native database")
        if (
            entry.get("executed_branches", []) != []
            or entry.get("missing_branches", []) != []
        ):
            raise ValueError("line-only measurement must not contain branch states")
        expected = {
            "num_statements": len(statements),
            "covered_lines": len(executed),
            "missing_lines": len(missing),
            "excluded_lines": len(excluded),
        }
        _summary(entry.get("summary"), expected)
        totals.update(expected)
        element = ElementTree.SubElement(
            classes, "class", name=name, filename=name, complexity="0"
        )
        output_lines = ElementTree.SubElement(element, "lines")
        for number in sorted(statements):
            ElementTree.SubElement(
                output_lines,
                "line",
                number=str(number),
                hits=str(int(number in executed)),
            )
        source_files.append(
            {
                "path": name,
                "git_blob_sha": inventory[name],
                "sha256": hashlib.sha256(raw).hexdigest(),
                "source_lines": length,
                "executable_lines": len(statements),
            }
        )
    _summary(document.get("totals"), dict(totals))
    if (
        hashlib.sha256(_regular_bytes(database, MAX_DATABASE_BYTES)).hexdigest()
        != database_hash
    ):
        raise ValueError("native database changed during validation")
    if not totals["num_statements"] or not totals["covered_lines"]:
        raise ValueError("report lacks nonempty executed application source")
    root.attrib.update(
        {
            "lines-valid": str(totals["num_statements"]),
            "lines-covered": str(totals["covered_lines"]),
            "branches-valid": "0",
            "branches-covered": "0",
            "line-rate": str(totals["covered_lines"] / totals["num_statements"]),
            "branch-rate": "0",
        }
    )
    ElementTree.indent(root)
    report = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"
    receipt = {
        "schema_version": 1,
        "measurement": "native_pymars_line_coverage",
        "source_sha": commit,
        "source_tree": _git(repository, "rev-parse", f"{commit}^{{tree}}")
        .decode()
        .strip(),
        "workflow_run_id": workflow_run_id,
        "workflow_run_attempt": workflow_run_attempt,
        "coverage_version": coverage.__version__,
        "database_sha256": database_hash,
        "native_xml_sha256": native_xml_hash,
        "configuration": configuration,
        "lock": lock_identity,
        "report": {
            "file": "coverage.xml",
            "sha256": hashlib.sha256(report).hexdigest(),
            "bytes": len(report),
        },
        "totals": {
            "files": len(source_files),
            **dict(totals),
            "num_branches": 0,
            "covered_branches": 0,
        },
        "source_files": source_files,
    }
    return report, receipt


def main(argv: list[str] | None = None) -> int:
    """Create a new two-file artifact after native-source validation succeeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--run-attempt")
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.repository.resolve()):
        raise ValueError("publication artifact must be outside the source checkout")
    raw = _regular_bytes(args.input, MAX_REPORT_BYTES)
    document = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    report, receipt = normalise(
        document,
        repository=args.repository,
        commit=args.source_sha,
        workflow_run_id=args.run_id,
        workflow_run_attempt=args.run_attempt,
    )
    receipt["native_json_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "coverage.xml").write_bytes(report)
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt["totals"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
