"""Create the install script, unsigned manifest and checksums for a built release."""

import hashlib
import json
from pathlib import Path
import sys

try:
    from .version import parse_version
except ImportError:
    from version import parse_version


def asset(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": digest}


def assemble(directory, version, commit):
    parsed = parse_version(str(version))
    repo = Path(__file__).resolve().parent
    python = json.loads((repo / "locks/downloads.json").read_bytes())["cpython"]
    archive = asset(directory / python["filename"])
    if (archive["size_bytes"], archive["sha256"]) != (python["size"], python["sha256"]):
        raise ValueError("CPython archive differs from the pinned build")
    manifest = dict(
        schema=1,
        cpython=archive,
        release=parsed.release,
        client_version=int((repo.parent / "hub_client_version").read_text()),
        engine_commit=commit,
        target="x86_64-unknown-linux-gnu",
        client=asset(directory / "tengen-x86_64-unknown-linux-gnu"),
        engine=asset(directory / parsed.engine_filename),
    )
    if parsed.is_semver:
        manifest["version"] = parsed.version
    sources = json.loads((repo / "sources.json").read_bytes())["release"]
    repo_name = (repo / "repository").read_text().strip()
    script = (
        (repo / "install.sh.in")
        .read_text()
        .replace("@RELEASE_BASES@", "\n".join(s.format(repository=repo_name) for s in sources))
        .replace("@BYTES@", str(manifest["client"]["size_bytes"]))
    )
    (directory / "install.sh").write_text(
        script.replace("@VERSION@", parsed.version)
        .replace("@RELEASE@", str(parsed.release))
        .replace("@SHA256@", manifest["client"]["sha256"])
    )
    (directory / "install.sh").chmod(0o755)
    (directory / "manifest.json").write_bytes(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    paths = [
        directory / p
        for p in (
            "install.sh",
            archive["filename"],
            "manifest.json",
            manifest["client"]["filename"],
            manifest["engine"]["filename"],
        )
    ]
    (directory / "SHA256SUMS").write_text(
        "".join(f"{asset(p)['sha256']}  {p.name}\n" for p in paths)
    )


if __name__ == "__main__":
    assemble(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
