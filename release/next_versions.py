#!/usr/bin/env python3
"""Print, as a JSON list, the versions the next release tag is likely to use.

The official client has its version compiled in, so the release candidate builds the
official files ahead of time for these versions; a tag that matches one of them only
promotes that build. Any other tag still builds from scratch at tag time.
"""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from version import parse_version  # noqa: E402


def main():
    out = subprocess.check_output(["git", "ls-remote", "--tags", "--refs", "origin", "v*"], text=True)
    parsed = []
    for line in out.splitlines():
        try:
            parsed.append(parse_version(line.split("refs/tags/", 1)[1], require_v_prefix=True))
        except (IndexError, ValueError):
            continue
    semver = [p for p in parsed if p.is_semver]
    if semver:
        major, minor, patch = (int(x) for x in max(semver, key=lambda p: p.release).version.split("."))
        nxt = [f"{major}.{minor}.{patch + 1}", f"{major}.{minor + 1}.0", f"{major + 1}.0.0"]
    else:
        n = max((p.release for p in parsed), default=0)
        nxt = [str(n + 1), f"0.{n + 1}.0", f"0.{n + 2}.0", "1.0.0"]
    print(json.dumps(nxt))


if __name__ == "__main__":
    main()
