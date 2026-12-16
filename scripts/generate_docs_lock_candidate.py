"""Generate an uncommitted native pnpm lock candidate with verifiable receipts."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "astro-site"
MANIFEST = DOCS / "package.json"
LOCK = DOCS / "pnpm-lock.yaml"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    manifest = MANIFEST.read_bytes()
    before_lock = LOCK.read_bytes()
    pnpm_version = subprocess.check_output(
        ["corepack", "pnpm", "--version"], cwd=DOCS, text=True
    ).strip()
    if pnpm_version != "10.32.1":
        raise RuntimeError(f"Unexpected native pnpm version: {pnpm_version}")

    command = [
        "corepack", "pnpm", "install", "--lockfile-only",
        "--ignore-scripts", "--no-frozen-lockfile",
    ]
    subprocess.run(command, cwd=DOCS, check=True)
    if MANIFEST.read_bytes() != manifest:
        raise RuntimeError("The generator changed its manifest input")
    candidate = LOCK.read_bytes()
    receipt = {
        "schema": "mars-native-docs-lock-candidate/v1",
        "head": head,
        "generator": {"pnpm": pnpm_version, "command": command},
        "inputs": {
            "docs/astro-site/package.json": digest(manifest),
            "docs/astro-site/pnpm-lock.yaml": digest(before_lock),
        },
        "output": {
            "path": "docs/astro-site/pnpm-lock.yaml",
            "bytes": len(candidate),
            "sha256": digest(candidate),
            "git_blob": hashlib.sha1(
                b"blob " + str(len(candidate)).encode() + bytes([0]) + candidate
            ).hexdigest(),
        },
    }
    print("BEGIN_MARS_DOCS_LOCK_RECEIPT")
    print(json.dumps(receipt, sort_keys=True))
    print("END_MARS_DOCS_LOCK_RECEIPT")
    print("BEGIN_MARS_DOCS_LOCK_BASE64")
    encoded = base64.b64encode(candidate).decode("ascii")
    for offset in range(0, len(encoded), 4096):
        print(encoded[offset:offset + 4096])
    print("END_MARS_DOCS_LOCK_BASE64")


if __name__ == "__main__":
    main()
