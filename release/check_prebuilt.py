#!/usr/bin/env python3
"""Check that a prebuilt unsigned release belongs to this tag and commit."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from version import parse_version  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    parsed = parse_version(args.tag, require_v_prefix=True)
    d = args.directory
    for line in (d / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if hashlib.sha256((d / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name}: checksum mismatch")
    m = json.loads((d / "manifest.json").read_bytes())
    problems = []
    if m.get("engine_commit") != args.commit:
        problems.append(f"engine_commit {m.get('engine_commit')} != {args.commit}")
    if m.get("release") != parsed.release:
        problems.append(f"release {m.get('release')} != {parsed.release}")
    if parsed.is_semver and m.get("version") != parsed.version:
        problems.append(f"version {m.get('version')} != {parsed.version}")
    if m["engine"]["filename"] != parsed.engine_filename:
        problems.append(f"engine file {m['engine']['filename']} != {parsed.engine_filename}")
    if problems:
        raise SystemExit("prebuilt release does not match this tag: " + "; ".join(problems))
    print(f"prebuilt {parsed.tag} for {args.commit} verified")


if __name__ == "__main__":
    main()
