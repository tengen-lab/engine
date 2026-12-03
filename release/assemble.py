"""Create the install script, unsigned manifest and checksums for a built release."""

import hashlib
import json
from pathlib import Path
import sys


def asset(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": digest}


def assemble(directory, version, commit):
    repo = Path(__file__).resolve().parent
    manifest = dict(
        schema=1,
        release=version,
        client_version=int((repo.parent / "hub_client_version").read_text()),
        engine_commit=commit,
        target="x86_64-unknown-linux-musl",
        client=asset(directory / "tengen-x86_64-unknown-linux-musl"),
        engine=asset(directory / f"engine-{version}.tar.zst"),
    )
    script = (
        (repo / "install.sh.in")
        .read_text()
        .replace("@REPOSITORY@", (repo / "repository").read_text().strip())
    )
    (directory / "install.sh").write_text(
        script.replace("@RELEASE@", str(version)).replace(
            "@SHA256@", manifest["client"]["sha256"]
        )
    )
    (directory / "install.sh").chmod(0o755)
    (directory / "manifest.json").write_bytes(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    paths = [
        directory / p
        for p in (
            "install.sh",
            "manifest.json",
            manifest["client"]["filename"],
            manifest["engine"]["filename"],
        )
    ]
    (directory / "SHA256SUMS").write_text(
        "".join(f"{asset(p)['sha256']}  {p.name}\n" for p in paths)
    )


if __name__ == "__main__":
    assemble(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
