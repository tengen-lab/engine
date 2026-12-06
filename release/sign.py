"""Sign an exact manifest with a Base64-encoded Ed25519 PEM on standard input."""

import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys


def sign(path, secret, public):
    # OpenSSL reads the private key through a pipe; only public data is written.
    der = subprocess.check_output(
        ["openssl", "pkey", "-pubout", "-outform", "DER"], input=secret
    )
    expected = bytes.fromhex("302a300506032b6570032100") + base64.b64decode(
        public.strip(), validate=True
    )
    if der != expected:
        raise ValueError("signing key does not match the build public key")
    sig = subprocess.check_output(
        [
            "openssl",
            "pkeyutl",
            "-sign",
            "-rawin",
            "-inkey",
            "/dev/stdin",
            "-in",
            str(path),
        ],
        input=secret,
    )
    return dict(
        manifest=base64.b64encode(path.read_bytes()).decode(),
        signature=base64.b64encode(sig).decode(),
    )


def decode_secret_pem(raw: bytes) -> bytes:
    """Accept either a raw PEM private key or a Base64-encoded PEM."""
    stripped = raw.strip()
    if stripped.startswith(b"-----BEGIN "):
        return stripped + b"\n"
    return base64.b64decode(b"".join(raw.split()), validate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--public-key", type=Path, default=Path(__file__).with_name("public-key")
    )
    args = parser.parse_args()
    pem = decode_secret_pem(sys.stdin.buffer.read())
    print(
        json.dumps(
            sign(args.manifest, pem, args.public_key.read_bytes()),
            separators=(",", ":"),
        )
    )
