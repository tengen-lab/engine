#!/usr/bin/env python3
"""Verify a signed release directory against its tagged source tree.

Checks:
* latest.json carries a manifest signed by release/public-key (Ed25519);
* when release/mldsa65-public-key is non-empty, latest.json also carries a valid
  FIPS 204 ML-DSA-65 signature (`mldsa65_signature`) matching that key;
* the manifest names this tag's release number/version and the tagged commit;
* re-assembling the client, engine and CPython archive with the tagged
  release/assemble.py reproduces the signed manifest byte for byte and the
  install.sh script exactly (install.sh itself is not signed);
* SHA256SUMS lists exactly the published files with their digests.
Prints the file names to publish/upload, one per line.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_signature(manifest: bytes, signature: bytes, public_key_b64: str, work: Path) -> None:
    der = bytes.fromhex("302a300506032b6570032100") + base64.b64decode(
        public_key_b64.strip(), validate=True
    )
    pem = b"-----BEGIN PUBLIC KEY-----\n" + base64.encodebytes(der) + b"-----END PUBLIC KEY-----\n"
    (work / "pub.pem").write_bytes(pem)
    (work / "manifest").write_bytes(manifest)
    (work / "sig").write_bytes(signature)
    r = subprocess.run(
        [
            "openssl",
            "pkeyutl",
            "-verify",
            "-pubin",
            "-inkey",
            str(work / "pub.pem"),
            "-rawin",
            "-in",
            str(work / "manifest"),
            "-sigfile",
            str(work / "sig"),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0 or "Success" not in r.stdout:
        raise SystemExit(
            f"latest.json signature does not verify: {(r.stdout + r.stderr).strip()}"
        )


def verify_directory(
    directory: Path,
    *,
    tag: str,
    commit: str,
    source: Path,
    public_key: Path | None = None,
    mldsa65_public_key: Path | None = None,
) -> list[str]:
    d, root = directory.resolve(), source.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sign import clean_key_b64, verify_mldsa65
    from version import parse_version

    parsed = parse_version(tag, require_v_prefix=True)
    pub_path = (public_key or (root / "release" / "public-key")).resolve()
    mldsa_pub_path = (
        mldsa65_public_key or (root / "release" / "mldsa65-public-key")
    ).resolve()

    latest = json.loads((d / "latest.json").read_bytes())
    manifest_bytes = base64.b64decode(latest["manifest"], validate=True)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        verify_signature(
            manifest_bytes,
            base64.b64decode(latest["signature"], validate=True),
            clean_key_b64(pub_path.read_text()),
            work,
        )
        mldsa_pub_b64 = (
            clean_key_b64(mldsa_pub_path.read_text()) if mldsa_pub_path.is_file() else ""
        )
        if mldsa_pub_b64:
            if not latest.get("mldsa65_signature"):
                raise SystemExit("latest.json is missing required mldsa65_signature")
            try:
                verify_mldsa65(
                    manifest_bytes,
                    base64.b64decode(latest["mldsa65_signature"], validate=True),
                    mldsa_pub_b64,
                )
            except ValueError as exc:
                raise SystemExit(f"latest.json ML-DSA-65 signature failed: {exc}") from exc

        manifest = json.loads(manifest_bytes)
        problems = []
        if manifest.get("release") != parsed.release:
            problems.append(f"release {manifest.get('release')} != {parsed.release}")
        if manifest.get("engine_commit") != commit:
            problems.append(f"engine_commit {manifest.get('engine_commit')} != {commit}")
        if parsed.is_semver and manifest.get("version") != parsed.version:
            problems.append(f"version {manifest.get('version')} != {parsed.version}")
        if not parsed.is_semver and "version" in manifest:
            problems.append(f"unexpected version field on numeric release: {manifest['version']!r}")
        if problems:
            raise SystemExit("signed manifest does not match this tag: " + "; ".join(problems))

        payload = [manifest[k]["filename"] for k in ("client", "engine", "cpython")]
        rebuilt = work / "rebuilt"
        rebuilt.mkdir()
        for name in payload:
            shutil.copyfile(d / name, rebuilt / name)
        # Run the tagged assemble.py exactly as the tagged build.sh did.
        subprocess.run(
            [
                sys.executable,
                str(root / "release" / "assemble.py"),
                str(rebuilt),
                parsed.version,
                commit,
            ],
            check=True,
            cwd=root,
        )
        if (rebuilt / "manifest.json").read_bytes() != manifest_bytes:
            raise SystemExit("re-assembled manifest differs from the signed one")
        if (rebuilt / "install.sh").read_bytes() != (d / "install.sh").read_bytes():
            raise SystemExit(
                "published install.sh differs from the one the tagged source generates"
            )

    files = ["install.sh", *payload, "latest.json"]
    listed = {}
    for line in (d / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name.lstrip("*")] = digest
    actual = {name: sha256(d / name) for name in files}
    if listed != actual:
        raise SystemExit(
            "SHA256SUMS does not match the published files: "
            + str(sorted(set(listed) ^ set(actual)) or "digest mismatch")
        )
    extra = sorted({p.name for p in d.iterdir()} - set(files) - {"SHA256SUMS"})
    if extra:
        raise SystemExit(f"unexpected release assets: {extra}")
    return [*files, "SHA256SUMS"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="all assets of the signed release")
    p.add_argument("--tag", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="source tree at the tagged commit (default: this checkout)",
    )
    p.add_argument(
        "--public-key",
        type=Path,
        default=None,
        help="override public key path (default: <source>/release/public-key)",
    )
    p.add_argument(
        "--mldsa65-public-key",
        type=Path,
        default=None,
        help="override ML-DSA-65 public key path (default: <source>/release/mldsa65-public-key)",
    )
    args = p.parse_args(argv)
    files = verify_directory(
        args.directory,
        tag=args.tag,
        commit=args.commit,
        source=args.source,
        public_key=args.public_key,
        mldsa65_public_key=args.mldsa65_public_key,
    )
    print("\n".join(files))
    print(f"verified {args.tag} ({args.commit})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
