"""Unit tests for SemVer and legacy numeric release versioning and assembly."""

import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from release.assemble import assemble
from release.sign import decode_secret_pem, generate_mldsa65_keypair, sign
from release.sync_site import sync_release
from release.verify_published import verify_directory
from release.version import SEMVER_RELEASE_BASE, main as version_cli, parse_version


class ReleaseVersionTest(unittest.TestCase):
    def test_parses_legacy_and_semver_monotonically(self):
        v16 = parse_version("16")
        self.assertEqual((v16.version, v16.release, v16.is_semver, v16.tag), ("16", 16, False, "v16"))
        self.assertEqual(v16.engine_filename, "engine-16.tar.zst")

        v001 = parse_version("0.0.1")
        self.assertEqual(v001.release, SEMVER_RELEASE_BASE + 1)
        self.assertTrue(v001.is_semver)
        self.assertGreater(v001.release, v16.release)

        v017 = parse_version("v0.17.0", allow_v_prefix=True)
        self.assertEqual(
            (v017.version, v017.release, v017.is_semver, v017.tag),
            ("0.17.0", 1_000_017_000, True, "v0.17.0"),
        )
        self.assertEqual(v017.engine_filename, "engine-0.17.0.tar.zst")

        self.assertLess(v017.release, parse_version("0.17.1").release)
        self.assertLess(parse_version("0.17.1").release, parse_version("1.0.0").release)

    def test_rejects_invalid_versions_and_tags(self):
        for bad in (
            "",
            "0",
            "01",
            "v16",
            "v0.17.0",
            "0.0.0",
            "0.1",
            "0.01.0",
            "1.2.3.4",
            "1.2.3-rc1",
            "1.1000.0",
            "1.0.1000",
            "1000000.0.0",
            "1000000000",
        ):
            with self.assertRaises(ValueError, msg=bad):
                parse_version(bad)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(version_cli(["--tag", "v0.17.0"]), 0)
            self.assertEqual(version_cli(["--tag", "v16"]), 0)
            self.assertEqual(version_cli(["--tag", "0.17.0"]), 1)
            self.assertEqual(version_cli(["--tag", "v0.0.0"]), 1)

    def test_assemble_emits_compat_numeric_and_semver_manifests(self):
        repo_release = Path(__file__).resolve().parent
        cpython = json.loads((repo_release / "locks/downloads.json").read_bytes())["cpython"]
        commit = "a" * 40

        for raw_ver, expected_release, expect_semver in (
            ("16", 16, False),
            ("0.17.0", 1_000_017_000, True),
        ):
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                (out / "tengen-x86_64-unknown-linux-gnu").write_bytes(b"client-bin")
                (out / f"engine-{raw_ver}.tar.zst").write_bytes(b"engine-tar")
                py_path = out / cpython["filename"]
                real_bytes = b"cpython-stub"
                py_path.write_bytes(real_bytes)
                stub_sha = hashlib.sha256(real_bytes).hexdigest()

                orig_read_bytes = Path.read_bytes

                def patched_read_bytes(p: Path) -> bytes:
                    if p.name == "downloads.json" and p.parent.name == "locks":
                        return json.dumps(
                            {
                                "cpython": {
                                    "filename": cpython["filename"],
                                    "size": len(real_bytes),
                                    "sha256": stub_sha,
                                }
                            }
                        ).encode()
                    return orig_read_bytes(p)

                with mock.patch.object(Path, "read_bytes", patched_read_bytes):
                    assemble(out, raw_ver, commit)

                manifest = json.loads((out / "manifest.json").read_bytes())
                self.assertEqual(manifest["release"], expected_release)
                self.assertEqual(manifest["engine"]["filename"], f"engine-{raw_ver}.tar.zst")
                if expect_semver:
                    self.assertEqual(manifest.get("version"), raw_ver)
                else:
                    self.assertNotIn("version", manifest)
                install_sh = (out / "install.sh").read_text()
                self.assertIn(f"version={raw_ver}\n", install_sh)
                self.assertIn(f"release={expected_release}\n", install_sh)
                self.assertNotIn("@VERSION@", install_sh)
                self.assertNotIn("@RELEASE@", install_sh)

    def test_sign_and_verify_published_roundtrip(self):
        repo_root = Path(__file__).resolve().parent.parent
        repo_release = repo_root / "release"
        cpython = json.loads((repo_release / "locks/downloads.json").read_bytes())["cpython"]
        commit = "b" * 40
        raw_ver = "0.21.0"

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            priv_pem = subprocess.check_output(["openssl", "genpkey", "-algorithm", "ED25519"])
            pub_der = subprocess.check_output(
                ["openssl", "pkey", "-pubout", "-outform", "DER"], input=priv_pem
            )
            pub_raw = pub_der[-32:]
            pub_b64 = base64.b64encode(pub_raw).decode()

            self.assertEqual(decode_secret_pem(priv_pem), priv_pem.strip() + b"\n")
            self.assertEqual(
                decode_secret_pem(base64.b64encode(priv_pem)), priv_pem
            )

            # Prepare an isolated legacy Ed25519-only source copy whose downloads.json pins our stub cpython archive.
            src = work / "src"
            shutil.copytree(repo_release, src / "release")
            (src / "hub_client_version").write_text((repo_root / "hub_client_version").read_text())
            (src / "release" / "public-key").write_text(pub_b64 + "\n")
            (src / "release" / "mldsa65-public-key").unlink(missing_ok=True)

            real_bytes = b"cpython-stub-archive"
            stub_sha = hashlib.sha256(real_bytes).hexdigest()
            (src / "release" / "locks" / "downloads.json").write_text(
                json.dumps(
                    {
                        "cpython": {
                            "filename": cpython["filename"],
                            "size": len(real_bytes),
                            "sha256": stub_sha,
                        }
                    }
                )
            )

            dist = work / "dist"
            dist.mkdir()
            (dist / "tengen-x86_64-unknown-linux-gnu").write_bytes(b"client-bin")
            (dist / f"engine-{raw_ver}.tar.zst").write_bytes(b"engine-tar")
            (dist / cpython["filename"]).write_bytes(real_bytes)

            subprocess.run(
                ["python3", str(src / "release" / "assemble.py"), str(dist), raw_ver, commit],
                check=True,
                cwd=src,
            )

            # Sign via sign.py using raw PEM and Base64 PEM; both must produce identical latest.json.
            signed_raw = sign(dist / "manifest.json", decode_secret_pem(priv_pem), pub_b64.encode())
            signed_b64 = sign(
                dist / "manifest.json",
                decode_secret_pem(base64.b64encode(priv_pem)),
                pub_b64.encode(),
            )
            self.assertEqual(signed_raw, signed_b64)

            (dist / "latest.json").write_text(json.dumps(signed_raw, separators=(",", ":")))
            (dist / "manifest.json").unlink()
            pub_files = [
                "install.sh",
                "tengen-x86_64-unknown-linux-gnu",
                f"engine-{raw_ver}.tar.zst",
                cpython["filename"],
                "latest.json",
            ]
            (dist / "SHA256SUMS").write_text(
                "".join(
                    f"{hashlib.sha256((dist / name).read_bytes()).hexdigest()}  {name}\n"
                    for name in pub_files
                )
            )

            verified = verify_directory(dist, tag=f"v{raw_ver}", commit=commit, source=src)
            self.assertEqual(verified, [*pub_files, "SHA256SUMS"])

            # Tampering with install.sh must fail verification.
            (dist / "install.sh").write_text((dist / "install.sh").read_text() + "# tampered\n")
            with self.assertRaises(SystemExit):
                verify_directory(dist, tag=f"v{raw_ver}", commit=commit, source=src)

    def test_hybrid_ed25519_and_mldsa65_sign_and_verify(self):
        repo_root = Path(__file__).resolve().parent.parent
        repo_release = repo_root / "release"
        cpython = json.loads((repo_release / "locks/downloads.json").read_bytes())["cpython"]
        commit = "c" * 40
        raw_ver = "0.22.0"

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            ed_priv = subprocess.check_output(["openssl", "genpkey", "-algorithm", "ED25519"])
            ed_pub_der = subprocess.check_output(
                ["openssl", "pkey", "-pubout", "-outform", "DER"], input=ed_priv
            )
            ed_pub_b64 = base64.b64encode(ed_pub_der[-32:]).decode()
            ml_priv, ml_pub_b64 = generate_mldsa65_keypair()

            src = work / "src"
            shutil.copytree(repo_release, src / "release")
            (src / "hub_client_version").write_text((repo_root / "hub_client_version").read_text())
            (src / "release" / "public-key").write_text(ed_pub_b64 + "\n")
            (src / "release" / "mldsa65-public-key").write_text(
                f"# test hybrid key\n{ml_pub_b64}\n"
            )

            real_bytes = b"cpython-stub-hybrid"
            stub_sha = hashlib.sha256(real_bytes).hexdigest()
            (src / "release" / "locks" / "downloads.json").write_text(
                json.dumps(
                    {
                        "cpython": {
                            "filename": cpython["filename"],
                            "size": len(real_bytes),
                            "sha256": stub_sha,
                        }
                    }
                )
            )

            dist = work / "dist"
            dist.mkdir()
            (dist / "tengen-x86_64-unknown-linux-gnu").write_bytes(b"client-bin")
            (dist / f"engine-{raw_ver}.tar.zst").write_bytes(b"engine-tar")
            (dist / cpython["filename"]).write_bytes(real_bytes)

            subprocess.run(
                ["python3", str(src / "release" / "assemble.py"), str(dist), raw_ver, commit],
                check=True,
                cwd=src,
            )

            # Missing ML-DSA-65 private key must fail when public key is configured.
            with self.assertRaises(ValueError):
                sign(dist / "manifest.json", ed_priv, ed_pub_b64, mldsa65_public=ml_pub_b64)

            signed = sign(
                dist / "manifest.json",
                ed_priv,
                ed_pub_b64,
                mldsa65_secret=ml_priv,
                mldsa65_public=ml_pub_b64,
            )
            self.assertIn("mldsa65_signature", signed)
            self.assertEqual(len(base64.b64decode(signed["mldsa65_signature"])), 3309)

            (dist / "latest.json").write_text(json.dumps(signed, separators=(",", ":")))
            (dist / "manifest.json").unlink()
            pub_files = [
                "install.sh",
                "tengen-x86_64-unknown-linux-gnu",
                f"engine-{raw_ver}.tar.zst",
                cpython["filename"],
                "latest.json",
            ]
            (dist / "SHA256SUMS").write_text(
                "".join(
                    f"{hashlib.sha256((dist / name).read_bytes()).hexdigest()}  {name}\n"
                    for name in pub_files
                )
            )

            verified = verify_directory(dist, tag=f"v{raw_ver}", commit=commit, source=src)
            self.assertEqual(verified, [*pub_files, "SHA256SUMS"])

            # Corrupting ML-DSA-65 signature must fail verification.
            bad = dict(signed)
            raw_sig = bytearray(base64.b64decode(bad["mldsa65_signature"]))
            raw_sig[0] ^= 0xFF
            bad["mldsa65_signature"] = base64.b64encode(bytes(raw_sig)).decode()
            (dist / "latest.json").write_text(json.dumps(bad, separators=(",", ":")))
            with self.assertRaises(SystemExit):
                verify_directory(dist, tag=f"v{raw_ver}", commit=commit, source=src)

            # Dropping mldsa65_signature must fail verification when key is configured.
            ed_only = {k: v for k, v in signed.items() if k != "mldsa65_signature"}
            (dist / "latest.json").write_text(json.dumps(ed_only, separators=(",", ":")))
            with self.assertRaises(SystemExit):
                verify_directory(dist, tag=f"v{raw_ver}", commit=commit, source=src)

    def test_sync_site_uploads_verifies_and_protects_immutability(self):
        with tempfile.TemporaryDirectory() as td:
            dist = Path(td)
            (dist / "install.sh").write_bytes(b"#!/bin/sh\necho ok\n")
            (dist / "latest.json").write_bytes(b'{"manifest":"a","signature":"b"}')
            (dist / "SHA256SUMS").write_bytes(b"sums\n")

            bucket_objects: dict[str, bytes] = {
                "v0.21.0/install.sh": (dist / "install.sh").read_bytes(),
            }
            uploaded_keys: list[str] = []

            def fake_head(url: str, *, timeout: float = 30.0) -> int:
                key = url.split("/releases/download/", 1)[1]
                return 200 if key in bucket_objects else 404

            def fake_sha(url: str, *, retries: int = 3, timeout: float = 120.0) -> str:
                if "/releases/latest/download/" in url:
                    ver = bucket_objects["latest"].decode().strip()
                    name = url.split("/releases/latest/download/", 1)[1]
                    key = f"v{ver}/{name}"
                else:
                    key = url.split("/releases/download/", 1)[1]
                return hashlib.sha256(bucket_objects[key]).hexdigest()

            def fake_run(cmd, *, input=None, check=True, env=None):
                dst = cmd[4]
                key = dst.split("s3://tengen-releases/", 1)[1]
                if cmd[3] == "-":
                    bucket_objects[key] = input
                else:
                    bucket_objects[key] = Path(cmd[3]).read_bytes()
                uploaded_keys.append(key)
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch("release.sync_site.http_head_status", side_effect=fake_head),
                mock.patch("release.sync_site.http_sha256", side_effect=fake_sha),
                mock.patch("release.sync_site.subprocess.run", side_effect=fake_run),
            ):
                sync_release(
                    directory=dist,
                    files=["install.sh", "latest.json", "SHA256SUMS"],
                    version="0.21.0",
                    site="https://tengen.atoma.one",
                    bucket="tengen-releases",
                    endpoint="https://example.r2.cloudflarestorage.com",
                    promote=True,
                    env={},
                    poll_interval=0.01,
                    max_wait=1.0,
                )

            # install.sh was already present with identical bytes -> must not be re-uploaded.
            self.assertNotIn("v0.21.0/install.sh", uploaded_keys)
            self.assertIn("v0.21.0/latest.json", uploaded_keys)
            self.assertIn("v0.21.0/SHA256SUMS", uploaded_keys)
            self.assertIn("latest", uploaded_keys)
            self.assertEqual(bucket_objects["latest"], b"0.21.0\n")

            # Existing file with mismatched content must raise instead of overwriting.
            bucket_objects["v0.21.0/install.sh"] = b"tampered"
            with (
                mock.patch("release.sync_site.http_head_status", side_effect=fake_head),
                mock.patch("release.sync_site.http_sha256", side_effect=fake_sha),
                mock.patch("release.sync_site.subprocess.run", side_effect=fake_run),
                self.assertRaises(RuntimeError),
            ):
                sync_release(
                    directory=dist,
                    files=["install.sh"],
                    version="0.21.0",
                    site="https://tengen.atoma.one",
                    bucket="tengen-releases",
                    endpoint="https://example.r2.cloudflarestorage.com",
                    promote=False,
                    env={},
                )


            # HTTP helpers must send a custom User-Agent (Cloudflare blocks default Python-urllib).
            from release.sync_site import USER_AGENT, http_head_status, http_sha256

            seen_uas: list[str | None] = []

            class _FakeResp:
                status = 200
                def __init__(self):
                    self._done = False
                def read(self, _n=-1):
                    if self._done:
                        return b""
                    self._done = True
                    return b"ok"
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False

            def fake_urlopen(req, timeout=30.0):
                seen_uas.append(req.get_header("User-agent"))
                return _FakeResp()

            with mock.patch("release.sync_site.urllib.request.urlopen", side_effect=fake_urlopen):
                self.assertEqual(http_head_status("https://tengen.atoma.one/x"), 200)
                self.assertEqual(
                    http_sha256("https://tengen.atoma.one/x", retries=1),
                    hashlib.sha256(b"ok").hexdigest(),
                )
            self.assertEqual(seen_uas, [USER_AGENT, USER_AGENT])


if __name__ == "__main__":
    unittest.main()
