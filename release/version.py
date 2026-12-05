"""Shared release version parser for legacy integer tags and SemVer tags."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
import sys

SEMVER_RELEASE_BASE = 1_000_000_000
MAX_SEMVER_MAJOR = 999_999
MAX_SEMVER_PART = 999

_LEGACY_RE = re.compile(r"^[1-9][0-9]*$")
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class ReleaseVersion:
    version: str
    release: int
    is_semver: bool

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    @property
    def engine_filename(self) -> str:
        return f"engine-{self.version}.tar.zst"


def parse_version(raw: str, *, allow_v_prefix: bool = False, require_v_prefix: bool = False) -> ReleaseVersion:
    if require_v_prefix:
        if not raw.startswith("v"):
            raise ValueError(f"release tag must start with 'v': {raw!r}")
        canonical = raw[1:]
    elif allow_v_prefix and raw.startswith("v"):
        canonical = raw[1:]
    else:
        canonical = raw

    match = _SEMVER_RE.fullmatch(canonical)
    if match:
        major, minor, patch = (int(part) for part in match.groups())
        if (major, minor, patch) == (0, 0, 0):
            raise ValueError("SemVer 0.0.0 is not allowed")
        if major > MAX_SEMVER_MAJOR or minor > MAX_SEMVER_PART or patch > MAX_SEMVER_PART:
            raise ValueError(f"SemVer component out of supported range: {raw!r}")
        release = SEMVER_RELEASE_BASE + major * 1_000_000 + minor * 1_000 + patch
        return ReleaseVersion(version=canonical, release=release, is_semver=True)

    if _LEGACY_RE.fullmatch(canonical):
        release = int(canonical)
        if release >= SEMVER_RELEASE_BASE:
            raise ValueError(f"legacy numeric release must be < {SEMVER_RELEASE_BASE}: {raw!r}")
        return ReleaseVersion(version=canonical, release=release, is_semver=False)

    raise ValueError(f"unsupported release version: {raw!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tag", action="store_true", help="require leading 'v' prefix")
    group.add_argument("--allow-v", action="store_true", help="accept optional leading 'v' prefix")
    parser.add_argument("value")
    args = parser.parse_args(argv)
    try:
        parsed = parse_version(args.value, allow_v_prefix=args.allow_v, require_v_prefix=args.tag)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"{parsed.version} {parsed.release} {'1' if parsed.is_semver else '0'} {parsed.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
