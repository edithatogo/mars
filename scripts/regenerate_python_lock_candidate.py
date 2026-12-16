"""Generate a public uv lock candidate with an exact-head integrity receipt.

This temporary review helper runs with read-only repository permissions. The
candidate must be independently verified and committed before merging the PR.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path


def digest(path: Path) -> str:
    """Hash the bytes used as an input or emitted as the candidate."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Resolve the security updates without modifying a remote branch."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != os.environ["EXPECTED_HEAD"]:
        raise RuntimeError("Checkout does not match the requested PR head")
    project = Path("pyproject.toml")
    lock = Path("uv.lock")
    inputs = {
        "pyproject_sha256": digest(project),
        "original_uv_lock_sha256": digest(lock),
    }
    command = ["uv", "lock"]
    for package in ("filelock", "pillow", "tornado", "virtualenv", "tox"):
        command.extend(["--upgrade-package", package])
    subprocess.run(command, check=True)
    subprocess.run(["uv", "lock", "--check"], check=True)
    if digest(project) != inputs["pyproject_sha256"]:
        raise RuntimeError("The generator changed the manifest")

    output = Path("lock-candidate")
    output.mkdir(exist_ok=True)
    shutil.copyfile(lock, output / "uv.lock")
    receipt = {
        "schema_version": 1,
        "repository": "edithatogo/mars",
        "pull_request": 256,
        "source_head": head,
        **inputs,
        "candidate_uv_lock_sha256": digest(lock),
        "candidate_bytes": lock.stat().st_size,
        "command": command,
        "uv_version": subprocess.check_output(["uv", "--version"], text=True).strip(),
        "python_version": sys.version,
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print("MARS_LOCK_RECEIPT_BEGIN", flush=True)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    print("MARS_LOCK_RECEIPT_END", flush=True)
    print("MARS_UV_LOCK_BASE64_BEGIN", flush=True)
    for line in textwrap.wrap(base64.b64encode(lock.read_bytes()).decode("ascii"), 120):
        print(line, flush=True)
    print("MARS_UV_LOCK_BASE64_END", flush=True)


if __name__ == "__main__":
    main()
