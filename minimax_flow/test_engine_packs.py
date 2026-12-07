"""Unit tests for third-party engine pack building, verification, caching, and safe extraction."""
from __future__ import annotations

import functools
import gzip
import hashlib
import http.server
import io
import json
import os
import stat
import tarfile
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from minimax_flow.engine_packs import (
    EnginePackArtifact,
    _safe_extract_targz,
    ensure_engine_pack,
    load_pack_manifest,
    resolve_engine_homes,
    select_pack_artifact,
)
from scripts.build_xiangqi_engine_packs import write_deterministic_targz


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return


def _start_static_server(directory: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


class EnginePacksTests(unittest.TestCase):
    def test_deterministic_targz_identical_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = {
                "bin": (b"#!/bin/sh\necho ok\n", 0o755),
                "LICENSE.txt": (b"MIT\n", 0o644),
            }
            a, b = root / "a.tar.gz", root / "b.tar.gz"
            sha_a, sz_a = write_deterministic_targz(a, payload)
            sha_b, sz_b = write_deterministic_targz(b, payload)
            self.assertEqual(sha_a, sha_b)
            self.assertEqual(sz_a, sz_b)
            self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_download_verify_cache_hit_and_mirror_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_dir, good_dir, cache_dir = root / "bad", root / "good", root / "cache"
            bad_dir.mkdir()
            good_dir.mkdir()

            archive = good_dir / "demo-linux-x86_64.tar.gz"
            sha, size = write_deterministic_targz(
                archive,
                {"demo": (b"#!/bin/sh\necho hi\n", 0o755), "LICENSE.txt": (b"GPL\n", 0o644)},
            )
            # Corrupt copy on mirror 1 must be rejected and seamlessly fall back to mirror 2.
            (bad_dir / archive.name).write_bytes(b"corrupted" * 20)

            s_bad, url_bad = _start_static_server(bad_dir)
            s_good, url_good = _start_static_server(good_dir)
            try:
                artifact = EnginePackArtifact(
                    engine_id="demo",
                    platform="linux-x86_64",
                    filename=archive.name,
                    sha256=sha,
                    size_bytes=size,
                    required_files=("demo", "LICENSE.txt"),
                    executables=("demo",),
                )
                installed = ensure_engine_pack(artifact, mirrors=[url_bad, url_good], cache_dir=cache_dir)
                self.assertTrue((installed / "demo").is_file())
                self.assertTrue(os.access(installed / "demo", os.X_OK))
                self.assertEqual((installed / ".verified").read_text().strip(), sha)

                # Second call must hit cache without touching mirrors (even with empty mirrors list).
                cached = ensure_engine_pack(artifact, mirrors=[], cache_dir=cache_dir, allow_download=False)
                self.assertEqual(cached, installed)
            finally:
                s_bad.shutdown()
                s_good.shutdown()
                s_bad.server_close()
                s_good.server_close()

    def test_concurrent_downloads_are_serialized_by_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srv_dir, cache_dir = root / "srv", root / "cache"
            srv_dir.mkdir()
            archive = srv_dir / "eng-any.tar.gz"
            sha, size = write_deterministic_targz(archive, {"run.py": (b"print(1)\n", 0o644)})
            server, base_url = _start_static_server(srv_dir)
            try:
                artifact = EnginePackArtifact(
                    engine_id="eng",
                    platform="any",
                    filename=archive.name,
                    sha256=sha,
                    size_bytes=size,
                    required_files=("run.py",),
                )
                with ThreadPoolExecutor(max_workers=6) as pool:
                    results = list(pool.map(lambda _: ensure_engine_pack(artifact, mirrors=[base_url], cache_dir=cache_dir), range(6)))
                self.assertEqual(len(set(results)), 1)
                self.assertTrue((results[0] / "run.py").is_file())
            finally:
                server.shutdown()
                server.server_close()

    def test_safe_extract_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for bad_name, kind in [("../evil.txt", "file"), ("/abs/evil.txt", "file"), ("link", "symlink")]:
                tar_path = root / f"bad_{kind}_{abs(hash(bad_name))}.tar.gz"
                with tarfile.open(tar_path, "w:gz") as tar:
                    info = tarfile.TarInfo(name=bad_name)
                    if kind == "symlink":
                        info.type = tarfile.SYMTYPE
                        info.linkname = "/etc/passwd"
                        tar.addfile(info)
                    else:
                        data = b"pwn"
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
                out = root / f"out_{kind}_{abs(hash(bad_name))}"
                out.mkdir()
                with self.assertRaises(ValueError):
                    _safe_extract_targz(tar_path, out)

    def test_select_pack_respects_requires_system_node(self):
        manifest = {
            "packs": [
                {
                    "engine_id": "wukong-1.0",
                    "platform": "any",
                    "filename": "wukong-1.0-any-aaaaaaaaaaaa.tar.gz",
                    "sha256": "a" * 64,
                    "size_bytes": 100,
                    "required_files": ["wukong.js", "uci.js"],
                    "requires_system_node": True,
                },
                {
                    "engine_id": "wukong-1.0",
                    "platform": "linux-x86_64",
                    "filename": "wukong-1.0-linux-x86_64-bbbbbbbbbbbb.tar.gz",
                    "sha256": "b" * 64,
                    "size_bytes": 200,
                    "required_files": ["node", "wukong.js", "uci.js"],
                    "executables": ["node"],
                },
            ]
        }
        with_sys = select_pack_artifact(manifest, "wukong-1.0", target_platform="linux-x86_64", has_system_node=True)
        without_sys = select_pack_artifact(manifest, "wukong-1.0", target_platform="linux-x86_64", has_system_node=False)
        arm_no_node = select_pack_artifact(manifest, "wukong-1.0", target_platform="linux-arm64", has_system_node=False)
        arm_with_node = select_pack_artifact(manifest, "wukong-1.0", target_platform="linux-arm64", has_system_node=True)
        assert with_sys and without_sys and arm_with_node
        self.assertEqual(with_sys.platform, "any")
        self.assertEqual(without_sys.platform, "linux-x86_64")
        self.assertIsNone(arm_no_node)
        self.assertEqual(arm_with_node.platform, "any")

    def test_explicit_root_never_downloads_and_no_download_skips_uncached(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            catalog_path = root / "catalog.json"
            catalog_path.write_text(json.dumps({
                "game": "xiangqi",
                "engines": [{
                    "id": "demo", "name": "Demo", "version": "1", "author": "A",
                    "source": "https://example.com", "license": "MIT", "dir": "demo",
                    "command": ["{dir}/demo"], "limits": ["nodes 10"], "method": "HCE",
                }],
            }))
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({
                "schema_version": 1, "game": "xiangqi", "pack_set": "xiangqi-v1",
                "mirrors": ["http://127.0.0.1:1"],
                "packs": [{
                    "engine_id": "demo", "version": "1", "platform": "any",
                    "filename": "demo-any-111111111111.tar.gz", "sha256": "1" * 64,
                    "size_bytes": 100, "required_files": ["demo"], "executables": ["demo"],
                }],
            }))
            # Explicit --root returns local CPU path directly even if incomplete, never touching network.
            homes, skipped = resolve_engine_homes(catalog_path, root=root / "local_engines", manifest_path=manifest_path)
            self.assertEqual(skipped, [])
            self.assertEqual(homes["demo"], (root / "local_engines" / "demo").resolve())

            # allow_download=False skips uncached packs cleanly instead of raising.
            homes2, skipped2 = resolve_engine_homes(
                catalog_path, manifest_path=manifest_path, cache_dir=root / "empty_cache", allow_download=False
            )
            self.assertEqual(homes2, {})
            self.assertEqual(skipped2, ["demo"])

    def test_resolve_engine_homes_skips_optional_and_gpu_engines_when_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            catalog_path = root / "catalog.json"
            catalog_path.write_text(json.dumps({
                "game": "xiangqi",
                "engines": [
                    {
                        "id": "cpu-demo", "name": "CPU", "version": "1", "author": "A",
                        "source": "https://example.com", "license": "MIT", "dir": "cpu-demo",
                        "command": ["{dir}/cpu"], "limits": ["nodes 10"], "method": "HCE",
                    },
                    {
                        "id": "px0-295", "name": "Px0", "version": "net-295", "author": "P",
                        "source": "https://example.com", "license": "GPL-3.0", "dir": "px0-295",
                        "device": "gpu", "optional": True,
                        "command": ["{dir}/lc0", "--weights={dir}/w.pb.gz"],
                        "limits": ["nodes 1"], "method": "MCTS",
                    },
                ],
            }))

            local_root = root / "engines"
            (local_root / "cpu-demo").mkdir(parents=True)
            (local_root / "px0-295").mkdir(parents=True)

            # Optional GPU engine missing binary/weights is skipped cleanly even when has_cuda=True.
            homes_missing, skipped_missing = resolve_engine_homes(catalog_path, root=local_root, has_cuda=True)
            self.assertEqual(sorted(homes_missing.keys()), ["cpu-demo"])
            self.assertEqual(skipped_missing, ["px0-295"])

            # Zero-byte executable / weights must be rejected as incomplete (P2 #7).
            exe = local_root / "px0-295" / "lc0"
            exe.write_bytes(b"")
            exe.chmod(0o755)
            (local_root / "px0-295" / "w.pb.gz").write_bytes(b"")
            homes_empty, skipped_empty = resolve_engine_homes(catalog_path, root=local_root, has_cuda=True)
            self.assertEqual(sorted(homes_empty.keys()), ["cpu-demo"])
            self.assertEqual(skipped_empty, ["px0-295"])

            # Populated optional GPU engine is included when has_cuda=True and skipped when has_cuda=False.
            exe.write_bytes(b"#!/bin/sh\n")
            exe.chmod(0o755)
            (local_root / "px0-295" / "w.pb.gz").write_bytes(b"weights")
            homes_cuda, skipped_cuda = resolve_engine_homes(catalog_path, root=local_root, has_cuda=True)
            self.assertEqual(sorted(homes_cuda.keys()), ["cpu-demo", "px0-295"])
            self.assertEqual(skipped_cuda, [])

            homes_no_cuda, skipped_no_cuda = resolve_engine_homes(catalog_path, root=local_root, has_cuda=False)
            self.assertEqual(sorted(homes_no_cuda.keys()), ["cpu-demo"])
            self.assertEqual(skipped_no_cuda, ["px0-295"])

            # Cache mode without manifest entry also picks up locally installed optional GPU engine.
            cache_dir = root / "cache"
            (cache_dir / "px0-295").mkdir(parents=True)
            cache_exe = cache_dir / "px0-295" / "lc0"
            cache_exe.write_bytes(b"#!/bin/sh\n")
            cache_exe.chmod(0o755)
            (cache_dir / "px0-295" / "w.pb.gz").write_bytes(b"weights")
            homes_cache, skipped_cache = resolve_engine_homes(catalog_path, cache_dir=cache_dir, has_cuda=True)
            self.assertEqual(homes_cache, {"px0-295": (cache_dir / "px0-295").resolve()})
            self.assertEqual(skipped_cache, ["cpu-demo"])

    def test_resolve_engine_homes_and_load_engines_with_node_placeholder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srv_dir, cache_dir = root / "srv", root / "cache"
            srv_dir.mkdir()
            archive = srv_dir / "wukong-1.0-any.tar.gz"
            sha, size = write_deterministic_targz(
                archive,
                {"wukong.js": (b"// wk\n", 0o644), "uci.js": (b"// uci\n", 0o644), "LICENSE": (b"MIT\n", 0o644)},
            )
            catalog_path = root / "catalog.json"
            catalog_path.write_text(json.dumps({
                "game": "xiangqi",
                "engines": [{
                    "id": "wukong-1.0", "name": "悟空", "version": "2021-03-27", "author": "MK",
                    "source": "https://example.com", "license": "MIT", "dir": "wukong-1.0",
                    "command": ["{node}", "{dir}/uci.js"], "limits": ["depth 2"], "method": "HCE",
                }],
            }))
            manifest_path = root / "manifest.json"
            server, base_url = _start_static_server(srv_dir)
            try:
                manifest_path.write_text(json.dumps({
                    "schema_version": 1, "game": "xiangqi", "pack_set": "xiangqi-v1",
                    "mirrors": [base_url],
                    "packs": [{
                        "engine_id": "wukong-1.0", "version": "2021-03-27", "platform": "any",
                        "filename": archive.name, "sha256": sha, "size_bytes": size,
                        "required_files": ["wukong.js", "uci.js", "LICENSE"], "executables": [],
                    }],
                }))
                homes, skipped = resolve_engine_homes(
                    catalog_path,
                    manifest_path=manifest_path,
                    cache_dir=cache_dir,
                    target_platform="darwin-arm64",
                )
                self.assertEqual(skipped, [])
                self.assertIn("wukong-1.0", homes)
                self.assertTrue((homes["wukong-1.0"] / "uci.js").is_file())
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
