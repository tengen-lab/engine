#!/usr/bin/env python3
"""Atomic bridge syncing latest actor models and `.npz` self-play shards across local/Colab spools."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

CHUNK_THRESHOLD_BYTES = 32 * 1024 * 1024
PART_BYTES = 30 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ColabSpec:
    config: Path
    session: str
    remote_spool: str

    @classmethod
    def parse(cls, spec: str) -> ColabSpec:
        parts = spec.split(":", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"Expected config:session:remote_spool, got {spec!r}")
        return cls(config=Path(parts[0]), session=parts[1], remote_spool=parts[2].rstrip("/"))


class ColabClient:
    """Thin wrapper over `colab` CLI with pure Python `exec` and >32MB gzip chunked transfer."""

    def __init__(self, spec: ColabSpec, *, colab_bin: str = "/path/to/engine") -> None:
        self.spec = spec
        self.colab_bin = str(colab_bin)

    def py_exec(self, py_code: str, *, timeout: int = 180, retries: int = 2) -> str:
        last_err = ""
        for attempt in range(1, retries + 1):
            try:
                proc = subprocess.run(
                    [self.colab_bin, "--config", str(self.spec.config), "exec", "-s", self.spec.session],
                    input=py_code,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode == 0:
                    return proc.stdout
                last_err = f"rc={proc.returncode} stderr={proc.stderr.strip()[-200:]}"
            except subprocess.TimeoutExpired:
                last_err = f"TimeoutExpired({timeout}s)"
            if attempt < retries:
                time.sleep(3.0)
        raise RuntimeError(f"colab exec failed on {self.spec.session}: {last_err}")

    def upload_small(self, local_path: Path, remote_path: str, *, timeout: int = 300) -> None:
        proc = subprocess.run(
            [self.colab_bin, "--config", str(self.spec.config), "upload", "-s", self.spec.session, str(local_path), remote_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"colab upload {local_path.name} failed rc={proc.returncode}: {(proc.stdout + proc.stderr)[-300:]}")

    def download_small(self, remote_path: str, local_path: Path, *, timeout: int = 300) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [self.colab_bin, "--config", str(self.spec.config), "download", "-s", self.spec.session, remote_path, str(local_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"colab download {remote_path} failed rc={proc.returncode}: {(proc.stdout + proc.stderr)[-300:]}")

    def upload_atomic(self, local_path: Path, remote_path: str, *, expected_sha: str | None = None) -> None:
        parent_dir = str(Path(remote_path).parent)
        self.py_exec(f"from pathlib import Path\nPath({parent_dir!r}).mkdir(parents=True, exist_ok=True)\n", timeout=60)
        size = local_path.stat().st_size
        if size <= CHUNK_THRESHOLD_BYTES:
            tmp_remote = f"{remote_path}.tmp.{os.getpid()}"
            self.upload_small(local_path, tmp_remote)
            check_sha = expected_sha or _sha256_file(local_path)
            self.py_exec(
                "import hashlib, os\n"
                f"tmp_p, dst_p, exp = {tmp_remote!r}, {remote_path!r}, {check_sha!r}\n"
                "h = hashlib.sha256()\n"
                "with open(tmp_p, 'rb') as fh:\n"
                "    for c in iter(lambda: fh.read(1024 * 1024), b''):\n"
                "        h.update(c)\n"
                "assert h.hexdigest() == exp, 'sha mismatch after upload'\n"
                "os.replace(tmp_p, dst_p)\n",
                timeout=90,
            )
            return

        check_sha = expected_sha or _sha256_file(local_path)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".bridge_up_"))
        try:
            gz_fp = tmp_dir / f"{local_path.name}.gz"
            with local_path.open("rb") as src, gzip.open(gz_fp, "wb", compresslevel=1) as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            parts: list[str] = []
            with gz_fp.open("rb") as gf:
                idx = 0
                while True:
                    chunk = gf.read(PART_BYTES)
                    if not chunk:
                        break
                    p_fp = tmp_dir / f"part_{idx:03d}.bin"
                    p_fp.write_bytes(chunk)
                    rp = f"{remote_path}.gz.part_{idx:03d}"
                    self.upload_small(p_fp, rp)
                    parts.append(rp)
                    idx += 1
            self.py_exec(
                "import gzip, hashlib, os\n"
                f"parts, dst_p, exp = {parts!r}, {remote_path!r}, {check_sha!r}\n"
                "gz_tmp, out_tmp = dst_p + '.gz.tmp', dst_p + '.tmp'\n"
                "with open(gz_tmp, 'wb') as gf:\n"
                "    for p in parts:\n"
                "        with open(p, 'rb') as pf:\n"
                "            for c in iter(lambda: pf.read(8 * 1024 * 1024), b''):\n"
                "                gf.write(c)\n"
                "h = hashlib.sha256()\n"
                "with gzip.GzipFile(gz_tmp, 'rb') as gz, open(out_tmp, 'wb') as out_f:\n"
                "    for c in iter(lambda: gz.read(8 * 1024 * 1024), b''):\n"
                "        h.update(c)\n"
                "        out_f.write(c)\n"
                "assert h.hexdigest() == exp, 'chunk gunzip sha mismatch'\n"
                "os.replace(out_tmp, dst_p)\n"
                "os.unlink(gz_tmp)\n"
                "for p in parts:\n"
                "    if os.path.exists(p): os.unlink(p)\n",
                timeout=300,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def download_atomic(self, remote_path: str, local_path: Path, *, expected_sha: str | None = None) -> None:
        info = json.loads(
            self.py_exec(
                "import hashlib, json, os\n"
                f"rp = {remote_path!r}\n"
                "sz = os.path.getsize(rp)\n"
                "h = hashlib.sha256()\n"
                "with open(rp, 'rb') as fh:\n"
                "    for c in iter(lambda: fh.read(1024 * 1024), b''):\n"
                "        h.update(c)\n"
                "print(json.dumps({'size': sz, 'sha256': h.hexdigest()}))\n",
                timeout=90,
            ).strip().splitlines()[-1]
        )
        remote_sha = expected_sha or str(info["sha256"])
        size = int(info["size"])
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_local = local_path.parent / f".{local_path.name}.tmp.{os.getpid()}"
        try:
            if size <= CHUNK_THRESHOLD_BYTES:
                self.download_small(remote_path, tmp_local)
                if _sha256_file(tmp_local) != remote_sha:
                    raise RuntimeError(f"SHA mismatch after downloading {remote_path}")
                os.replace(tmp_local, local_path)
                return

            prep = json.loads(
                self.py_exec(
                    "import gzip, json, shutil, tempfile\n"
                    "from pathlib import Path\n"
                    f"rp, part_bytes = {remote_path!r}, {PART_BYTES}\n"
                    "td = Path(tempfile.mkdtemp(prefix='.bridge_dn_'))\n"
                    "gz = td / 'payload.gz'\n"
                    "with open(rp, 'rb') as src, gzip.open(gz, 'wb', compresslevel=1) as dst:\n"
                    "    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)\n"
                    "parts = []\n"
                    "with gz.open('rb') as gf:\n"
                    "    idx = 0\n"
                    "    while True:\n"
                    "        buf = gf.read(part_bytes)\n"
                    "        if not buf: break\n"
                    "        pf = td / f'part_{idx:03d}.bin'\n"
                    "        pf.write_bytes(buf)\n"
                    "        parts.append(str(pf))\n"
                    "        idx += 1\n"
                    "gz.unlink(missing_ok=True)\n"
                    "print(json.dumps({'tmp_dir': str(td), 'parts': parts}))\n",
                    timeout=300,
                ).strip().splitlines()[-1]
            )
            dn_dir = Path(tempfile.mkdtemp(prefix=".bridge_dn_local_"))
            try:
                gz_local = dn_dir / "payload.gz"
                with gz_local.open("wb") as gfh:
                    for idx, rpart in enumerate(prep["parts"]):
                        lpart = dn_dir / f"part_{idx:03d}.bin"
                        self.download_small(rpart, lpart)
                        gfh.write(lpart.read_bytes())
                h = hashlib.sha256()
                with gzip.GzipFile(gz_local, "rb") as gz, tmp_local.open("wb") as out_f:
                    for c in iter(lambda: gz.read(8 * 1024 * 1024), b""):
                        h.update(c)
                        out_f.write(c)
                if h.hexdigest() != remote_sha:
                    raise RuntimeError(f"Chunked download SHA mismatch on {remote_path}")
                os.replace(tmp_local, local_path)
            finally:
                shutil.rmtree(dn_dir, ignore_errors=True)
                self.py_exec(f"import shutil\nshutil.rmtree({prep['tmp_dir']!r}, ignore_errors=True)\n", timeout=60)
        except BaseException:
            tmp_local.unlink(missing_ok=True)
            raise


class SpoolEndpoint:
    """Uniform read/write interface over either a local filesystem spool or a remote Colab spool."""

    def read_model_meta(self) -> dict[str, Any] | None:
        raise NotImplementedError

    def pull_model_to_local(self, dst_pt: Path, dst_json: Path) -> dict[str, Any] | None:
        raise NotImplementedError

    def push_model_from_local(self, src_pt: Path, src_json: Path, meta: dict[str, Any]) -> None:
        raise NotImplementedError

    def list_incoming_shards(self) -> list[str]:
        raise NotImplementedError

    def pull_shard_to_local(self, shard_name: str, local_dst: Path) -> None:
        raise NotImplementedError

    def push_shard_from_local(self, shard_name: str, local_src: Path) -> None:
        raise NotImplementedError

    def remove_incoming_shard(self, shard_name: str) -> None:
        raise NotImplementedError


class LocalEndpoint(SpoolEndpoint):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        (self.root / "models").mkdir(parents=True, exist_ok=True)
        (self.root / "incoming").mkdir(parents=True, exist_ok=True)

    @property
    def model_pt(self) -> Path:
        return self.root / "models" / "latest_actor_model.pt"

    @property
    def model_json(self) -> Path:
        return self.root / "models" / "latest_actor_model.json"

    def read_model_meta(self) -> dict[str, Any] | None:
        if not self.model_json.is_file() or not self.model_pt.is_file():
            return None
        try:
            return json.loads(self.model_json.read_text(encoding="utf-8"))
        except Exception:
            return None

    def pull_model_to_local(self, dst_pt: Path, dst_json: Path) -> dict[str, Any] | None:
        meta = self.read_model_meta()
        if meta is None:
            return None
        tmp_pt = dst_pt.parent / f".{dst_pt.name}.tmp.{os.getpid()}"
        tmp_js = dst_json.parent / f".{dst_json.name}.tmp.{os.getpid()}"
        shutil.copy2(self.model_pt, tmp_pt)
        shutil.copy2(self.model_json, tmp_js)
        os.replace(tmp_pt, dst_pt)
        os.replace(tmp_js, dst_json)
        return meta

    def push_model_from_local(self, src_pt: Path, src_json: Path, meta: dict[str, Any]) -> None:
        tmp_pt = self.model_pt.parent / f".{self.model_pt.name}.tmp.{os.getpid()}"
        tmp_js = self.model_json.parent / f".{self.model_json.name}.tmp.{os.getpid()}"
        shutil.copy2(src_pt, tmp_pt)
        os.replace(tmp_pt, self.model_pt)
        shutil.copy2(src_json, tmp_js)
        os.replace(tmp_js, self.model_json)

    def list_incoming_shards(self) -> list[str]:
        return sorted(p.name for p in (self.root / "incoming").glob("*.npz") if not p.name.startswith("."))

    def pull_shard_to_local(self, shard_name: str, local_dst: Path) -> None:
        tmp = local_dst.parent / f".{local_dst.name}.tmp.{os.getpid()}"
        shutil.copy2(self.root / "incoming" / shard_name, tmp)
        with np.load(tmp, allow_pickle=False) as z:
            _ = z["tokens"].shape
        os.replace(tmp, local_dst)

    def push_shard_from_local(self, shard_name: str, local_src: Path) -> None:
        dst = self.root / "incoming" / shard_name
        tmp = dst.parent / f".tmp_{shard_name}.{os.getpid()}"
        shutil.copy2(local_src, tmp)
        os.replace(tmp, dst)

    def remove_incoming_shard(self, shard_name: str) -> None:
        (self.root / "incoming" / shard_name).unlink(missing_ok=True)


class ColabEndpoint(SpoolEndpoint):
    def __init__(self, spec: ColabSpec, *, colab_bin: str) -> None:
        self.spec = spec
        self.client = ColabClient(spec, colab_bin=colab_bin)
        self.root = spec.remote_spool

    def read_model_meta(self) -> dict[str, Any] | None:
        out = self.client.py_exec(
            "import json\n"
            "from pathlib import Path\n"
            f"root = Path({self.root!r})\n"
            "jp, pp = root / 'models/latest_actor_model.json', root / 'models/latest_actor_model.pt'\n"
            "if not (jp.is_file() and pp.is_file()):\n"
            "    print('null')\n"
            "else:\n"
            "    print(jp.read_text(encoding='utf-8').strip())\n",
            timeout=60,
        ).strip()
        if not out or out.splitlines()[-1] == "null":
            return None
        return json.loads(out)

    def pull_model_to_local(self, dst_pt: Path, dst_json: Path) -> dict[str, Any] | None:
        meta = self.read_model_meta()
        if meta is None:
            return None
        self.client.download_atomic(f"{self.root}/models/latest_actor_model.pt", dst_pt, expected_sha=meta.get("sha256"))
        tmp_js = dst_json.parent / f".{dst_json.name}.tmp.{os.getpid()}"
        tmp_js.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_js, dst_json)
        return meta

    def push_model_from_local(self, src_pt: Path, src_json: Path, meta: dict[str, Any]) -> None:
        self.client.upload_atomic(src_pt, f"{self.root}/models/latest_actor_model.pt", expected_sha=meta.get("sha256"))
        self.client.upload_atomic(src_json, f"{self.root}/models/latest_actor_model.json")

    def list_incoming_shards(self) -> list[str]:
        out = self.client.py_exec(
            "import json\n"
            "from pathlib import Path\n"
            f"inc = Path({self.root!r}) / 'incoming'\n"
            "inc.mkdir(parents=True, exist_ok=True)\n"
            "print(json.dumps(sorted(p.name for p in inc.glob('*.npz') if not p.name.startswith('.'))))\n",
            timeout=60,
        ).strip().splitlines()[-1]
        return list(json.loads(out))

    def pull_shard_to_local(self, shard_name: str, local_dst: Path) -> None:
        self.client.download_atomic(f"{self.root}/incoming/{shard_name}", local_dst)
        with np.load(local_dst, allow_pickle=False) as z:
            _ = z["tokens"].shape

    def push_shard_from_local(self, shard_name: str, local_src: Path) -> None:
        self.client.upload_atomic(local_src, f"{self.root}/incoming/{shard_name}")

    def remove_incoming_shard(self, shard_name: str) -> None:
        self.client.py_exec(
            "from pathlib import Path\n"
            f"Path({self.root!r}, 'incoming', {shard_name!r}).unlink(missing_ok=True)\n",
            timeout=60,
        )


def sync_once(learner: SpoolEndpoint, actors: list[tuple[str, SpoolEndpoint]]) -> dict[str, Any]:
    """Perform one resilient sync cycle: push latest model Learner->Actors and pull shards Actors->Learner."""
    stats: dict[str, Any] = {"models_pushed": 0, "shards_moved": 0, "errors": []}
    stage_dir = Path(tempfile.mkdtemp(prefix=".actor_bridge_stage_"))
    try:
        if isinstance(learner, LocalEndpoint):
            l_meta = learner.read_model_meta()
            l_pt = stage_dir / "latest_actor_model.pt"
            l_json = stage_dir / "latest_actor_model.json"
            if l_meta is not None:
                l_meta = learner.pull_model_to_local(l_pt, l_json)
                if l_meta is not None and _sha256_file(l_pt) != str(l_meta.get("sha256", "")):
                    # Retry once if Learner replaced files mid-copy
                    l_meta = learner.pull_model_to_local(l_pt, l_json)
        else:
            l_pt = stage_dir / "latest_actor_model.pt"
            l_json = stage_dir / "latest_actor_model.json"
            l_meta = learner.pull_model_to_local(l_pt, l_json)

        for label, actor in actors:
            try:
                if l_meta is not None:
                    a_meta = actor.read_model_meta()
                    if not a_meta or a_meta.get("sha256") != l_meta.get("sha256"):
                        actor.push_model_from_local(l_pt, l_json, l_meta)
                        stats["models_pushed"] += 1
                        print(f"[bridge] Pushed model r={l_meta.get('round')} sha={str(l_meta.get('sha256'))[:12]} -> {label}", flush=True)

                for shard_name in actor.list_incoming_shards():
                    staged_shard = stage_dir / shard_name
                    actor.pull_shard_to_local(shard_name, staged_shard)
                    learner.push_shard_from_local(shard_name, staged_shard)
                    actor.remove_incoming_shard(shard_name)
                    staged_shard.unlink(missing_ok=True)
                    stats["shards_moved"] += 1
                    print(f"[bridge] Synced shard {shard_name} from {label} -> learner", flush=True)
            except Exception as exc:
                err_msg = f"{label}: {exc}"
                stats["errors"].append(err_msg)
                print(f"[bridge:warn] Transient error on {err_msg}", flush=True)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sync Actor weights and self-play shards across local/Colab sessions.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--local-spool", type=Path, help="Local Learner spool directory.")
    grp.add_argument("--learner-colab", default="", help="Remote Colab Learner as config:session:remote_spool.")
    ap.add_argument("--actor-colab", action="append", default=[], help="Remote Colab Actor as config:session:remote_spool (repeatable).")
    ap.add_argument("--interval", type=float, default=25.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--colab-bin", default="/path/to/engine")
    ap.add_argument("--stop-sentinel", type=Path, default=None)
    args = ap.parse_args(argv)

    learner: SpoolEndpoint = (
        LocalEndpoint(args.local_spool)
        if args.local_spool is not None
        else ColabEndpoint(ColabSpec.parse(args.learner_colab), colab_bin=args.colab_bin)
    )
    actors: list[tuple[str, SpoolEndpoint]] = [
        (spec_str.split(":", 2)[1], ColabEndpoint(ColabSpec.parse(spec_str), colab_bin=args.colab_bin))
        for spec_str in args.actor_colab
    ]

    if args.once:
        res = sync_once(learner, actors)
        print(f"[bridge] --once summary: {res}", flush=True)
        return 0 if not res["errors"] else 1

    print(f"[bridge] Running continuous sync every {args.interval}s across {len(actors)} actor(s)...", flush=True)
    while True:
        if args.stop_sentinel is not None and args.stop_sentinel.exists():
            break
        sync_once(learner, actors)
        time.sleep(max(1.0, float(args.interval)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
