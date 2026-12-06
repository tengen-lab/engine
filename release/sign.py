"""Sign and verify release manifests with Ed25519 and optional FIPS 204 ML-DSA-65.

Ed25519 private keys are read from stdin (raw PEM or Base64-encoded PEM).
When a non-empty ML-DSA-65 public key is configured (release/mldsa65-public-key),
hybrid signing is enforced: both Ed25519 and ML-DSA-65 signatures are produced
and verified against their public keys.
"""

from __future__ import annotations

import argparse
import base64
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
MLDSA65_SPKI_PREFIX = bytes.fromhex("308207b2300b0609608648016503040312038207a100")
MLDSA65_OID_DER = bytes.fromhex("0609608648016503040312")
MLDSA65_PK_LEN = 1952
MLDSA65_SIG_LEN = 3309


def clean_key_b64(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    text = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
    return "".join(
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def decode_secret_pem(raw: bytes) -> bytes:
    """Accept either a raw PEM private key or a Base64-encoded PEM."""
    stripped = raw.strip()
    if stripped.startswith(b"-----BEGIN "):
        return stripped + b"\n"
    return base64.b64decode(b"".join(raw.split()), validate=True)


@lru_cache(maxsize=1)
def has_openssl_mldsa65() -> bool:
    r = subprocess.run(
        ["openssl", "genpkey", "-algorithm", "ML-DSA-65"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return r.returncode == 0


def _pem_to_der(pem: bytes) -> bytes:
    lines = [
        line.strip()
        for line in pem.splitlines()
        if line.strip() and not line.startswith(b"-----")
    ]
    return base64.b64decode(b"".join(lines), validate=True)


def _extract_mldsa65_seed_from_pkcs8(pem: bytes) -> bytes | None:
    """Extract the 32-byte FIPS 204 seed from OpenSSL's default seed+expanded PKCS#8 PEM."""
    der = _pem_to_der(pem)
    idx = der.find(MLDSA65_OID_DER)
    if idx < 0:
        return None
    # After the AlgorithmIdentifier SEQUENCE, PrivateKey is an OCTET STRING containing
    # either [0] 32-byte seed directly or a SEQUENCE starting with [0] 32-byte seed.
    marker = b"\x80\x20"
    pos = der.find(marker, idx + len(MLDSA65_OID_DER))
    if pos < 0 or pos + 2 + 32 > len(der):
        return None
    return der[pos + 2 : pos + 34]


def _load_crypto_mldsa65_private(secret_pem: bytes):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import mldsa

    try:
        key = serialization.load_pem_private_key(secret_pem, password=None)
        if not isinstance(key, mldsa.MLDSA65PrivateKey):
            raise ValueError(f"expected ML-DSA-65 private key, got {type(key).__name__}")
        return key
    except ValueError:
        seed = _extract_mldsa65_seed_from_pkcs8(secret_pem)
        if seed is None:
            raise
        return mldsa.MLDSA65PrivateKey.from_seed_bytes(seed)


def generate_mldsa65_keypair() -> tuple[bytes, str]:
    """Generate a throwaway ML-DSA-65 keypair as (seed-only PKCS#8 PEM, Base64 1952B raw pubkey)."""
    if has_openssl_mldsa65():
        secret = subprocess.check_output(
            [
                "openssl",
                "genpkey",
                "-algorithm",
                "ML-DSA-65",
                "-provparam",
                "ml-dsa.output_formats=seed-only",
            ]
        )
        der = subprocess.check_output(
            ["openssl", "pkey", "-pubout", "-outform", "DER"], input=secret
        )
        if not der.startswith(MLDSA65_SPKI_PREFIX) or len(der) != len(MLDSA65_SPKI_PREFIX) + MLDSA65_PK_LEN:
            raise ValueError("unexpected ML-DSA-65 SPKI DER from openssl")
        pub_raw = der[len(MLDSA65_SPKI_PREFIX) :]
        return secret, base64.b64encode(pub_raw).decode()

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import mldsa

    priv = mldsa.MLDSA65PrivateKey.generate()
    secret = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    pub_raw = priv.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return secret, base64.b64encode(pub_raw).decode()


def sign_mldsa65(message_path: Path, secret_pem: bytes, public_b64: str) -> bytes:
    want_pub = base64.b64decode(clean_key_b64(public_b64), validate=True)
    if len(want_pub) != MLDSA65_PK_LEN:
        raise ValueError(f"ML-DSA-65 public key must be {MLDSA65_PK_LEN} bytes")

    if has_openssl_mldsa65():
        der = subprocess.check_output(
            ["openssl", "pkey", "-pubout", "-outform", "DER"], input=secret_pem
        )
        if der != MLDSA65_SPKI_PREFIX + want_pub:
            raise ValueError("ML-DSA-65 signing key does not match the build public key")
        sig = subprocess.check_output(
            [
                "openssl",
                "pkeyutl",
                "-sign",
                "-rawin",
                "-inkey",
                "/dev/stdin",
                "-in",
                str(message_path),
            ],
            input=secret_pem,
        )
        if len(sig) != MLDSA65_SIG_LEN:
            raise ValueError(f"unexpected ML-DSA-65 signature length: {len(sig)}")
        return sig

    from cryptography.hazmat.primitives import serialization

    priv = _load_crypto_mldsa65_private(secret_pem)
    actual_pub = priv.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    if actual_pub != want_pub:
        raise ValueError("ML-DSA-65 signing key does not match the build public key")
    sig = priv.sign(message_path.read_bytes())
    if len(sig) != MLDSA65_SIG_LEN:
        raise ValueError(f"unexpected ML-DSA-65 signature length: {len(sig)}")
    return sig


def verify_mldsa65(message: bytes, signature: bytes, public_b64: str) -> None:
    pub_raw = base64.b64decode(clean_key_b64(public_b64), validate=True)
    if len(pub_raw) != MLDSA65_PK_LEN:
        raise ValueError(f"ML-DSA-65 public key must be {MLDSA65_PK_LEN} bytes")
    if len(signature) != MLDSA65_SIG_LEN:
        raise ValueError(f"ML-DSA-65 signature must be {MLDSA65_SIG_LEN} bytes")

    if has_openssl_mldsa65():
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "pub.der").write_bytes(MLDSA65_SPKI_PREFIX + pub_raw)
            (work / "msg").write_bytes(message)
            (work / "sig").write_bytes(signature)
            r = subprocess.run(
                [
                    "openssl",
                    "pkeyutl",
                    "-verify",
                    "-pubin",
                    "-keyform",
                    "DER",
                    "-inkey",
                    str(work / "pub.der"),
                    "-rawin",
                    "-in",
                    str(work / "msg"),
                    "-sigfile",
                    str(work / "sig"),
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0 or "Success" not in r.stdout:
                raise ValueError(
                    f"ML-DSA-65 signature does not verify: {(r.stdout + r.stderr).strip()}"
                )
        return

    from cryptography.hazmat.primitives.asymmetric import mldsa

    pub = mldsa.MLDSA65PublicKey.from_public_bytes(pub_raw)
    try:
        pub.verify(signature, message)
    except Exception as exc:
        raise ValueError(f"ML-DSA-65 signature does not verify: {exc}") from exc


def sign(
    path: Path,
    secret: bytes,
    public: bytes | str,
    *,
    mldsa65_secret: bytes | None = None,
    mldsa65_public: bytes | str | None = None,
) -> dict[str, str]:
    # OpenSSL reads the private key through a pipe; only public data is written.
    der = subprocess.check_output(
        ["openssl", "pkey", "-pubout", "-outform", "DER"], input=secret
    )
    expected = ED25519_SPKI_PREFIX + base64.b64decode(clean_key_b64(public), validate=True)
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
    envelope = dict(
        manifest=base64.b64encode(path.read_bytes()).decode(),
        signature=base64.b64encode(sig).decode(),
    )
    mldsa_pub_clean = clean_key_b64(mldsa65_public)
    if mldsa_pub_clean:
        if not mldsa65_secret:
            raise ValueError("ML-DSA-65 public key is configured, but no ML-DSA-65 signing key was provided")
        ml_sig = sign_mldsa65(path, mldsa65_secret, mldsa_pub_clean)
        envelope["mldsa65_signature"] = base64.b64encode(ml_sig).decode()
    return envelope


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--public-key", type=Path, default=Path(__file__).with_name("public-key")
    )
    parser.add_argument(
        "--mldsa65-public-key",
        type=Path,
        default=Path(__file__).with_name("mldsa65-public-key"),
    )
    parser.add_argument(
        "--mldsa65-key-env",
        default="RELEASE_MLDSA65_SIGNING_KEY",
        help="environment variable carrying raw PEM or Base64 PEM ML-DSA-65 private key",
    )
    args = parser.parse_args()
    pem = decode_secret_pem(sys.stdin.buffer.read())
    mldsa_pub = (
        args.mldsa65_public_key.read_bytes() if args.mldsa65_public_key.is_file() else b""
    )
    mldsa_raw_env = os.environ.get(args.mldsa65_key_env, "")
    mldsa_pem = decode_secret_pem(mldsa_raw_env.encode()) if mldsa_raw_env.strip() else None
    print(
        json.dumps(
            sign(
                args.manifest,
                pem,
                args.public_key.read_bytes(),
                mldsa65_secret=mldsa_pem,
                mldsa65_public=mldsa_pub,
            ),
            separators=(",", ":"),
        )
    )
