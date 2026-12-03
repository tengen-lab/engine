#!/usr/bin/env python3
"""Atomic pure-REST bridge syncing latest actor models and `.npz` self-play shards across local/Colab spools."""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import uuid

import numpy as np

CHUNK_THRESHOLD_BYTES = 18 * 1024 * 1024
PART_BYTES = 18 * 1024 * 1024
_SHARD_ROUND_RE = re.compile(r"^shard_r(\d+)_")


def _parse_shard_round(name: str) -> int | None:
    m = _SHARD_ROUND_RE.match(str(name))
    return int(m.group(1)) if m else None


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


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
    """Stateless HTTPS Jupyter `/api/contents/` client with automatic proxy token refresh and chunked uploads."""

    def __init__(self, spec: ColabSpec, *, colab_bin: str = "colab") -> None:
        self.spec = spec
        self.colab_bin = str(colab_bin)
        self._known_dirs: set[str] = set()

    def _read_session_creds(self) -> tuple[str, str, datetime | None]:
        data = json.loads(self.spec.config.read_text(encoding="utf-8"))
        entry = data.get(self.spec.session)
        if not isinstance(entry, dict) or not entry.get("url") or not entry.get("token"):
            raise RuntimeError(f"Session {self.spec.session!r} missing from {self.spec.config}")
        base_url = str(entry["url"]).rstrip("/")
        token = str(entry["token"])
        exp_dt: datetime | None = None
        exp_raw = entry.get("token_expires_at")
        if isinstance(exp_raw, str) and exp_raw.strip():
            try:
                exp_dt = datetime.fromisoformat(exp_raw.strip().replace("Z", "+00:00"))
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            except ValueError:
                exp_dt = None
        return base_url, token, exp_dt

    def _ensure_creds(self, *, force_refresh: bool = False) -> tuple[str, str]:
        base_url, token, exp_dt = self._read_session_creds()
        now_utc = datetime.now(timezone.utc)
        near_expiry = exp_dt is None or (exp_dt - now_utc) < timedelta(seconds=600)
        if force_refresh or near_expiry:
            proc = subprocess.run(
                [self.colab_bin, "--config", str(self.spec.config), "ls", "-s", self.spec.session, "/content"],
                capture_output=True,
                text=True,
                timeout=35,
            )
            if proc.returncode != 0 and force_refresh:
                raise RuntimeError(
                    f"colab credential refresh failed for {self.spec.session}: {(proc.stdout + proc.stderr)[-300:]}"
                )
            base_url, token, _ = self._read_session_creds()
        return base_url, token

    def _request(
        self,
        method: str,
        remote_path: str,
        *,
        params: dict[str, str] | None = None,
        json_data: Any = None,
        timeout: int = 120,
    ) -> tuple[int, bytes]:
        rel = remote_path.strip("/")
        quoted = quote(rel, safe="/")
        refreshed = False
        last_exc: Exception | None = None
        body_bytes = None if json_data is None else json.dumps(json_data).encode("utf-8")

        for attempt in range(3):
            base_url, token = self._ensure_creds(force_refresh=False)
            req_params = {"authuser": "0", "colab-runtime-proxy-token": token}
            if params:
                req_params.update(params)
            qs = "&".join(f"{quote(str(k), safe='')}={quote(str(v), safe='')}" for k, v in req_params.items())
            url = f"{base_url}/api/contents/{quoted}?{qs}"
            headers = {"Content-Type": "application/json"} if body_bytes is not None else {}
            req = Request(url, data=body_bytes, headers=headers, method=method)

            try:
                with urlopen(req, timeout=timeout) as resp:
                    return int(resp.getcode()), resp.read()
            except HTTPError as exc:
                status = int(exc.code)
                err_body = exc.read()
                if status in (401, 403) and not refreshed:
                    refreshed = True
                    self._ensure_creds(force_refresh=True)
                    continue
                if status in (502, 503, 504) and attempt < 2:
                    time.sleep(1.5)
                    continue
                return status, err_body
            except (URLError, OSError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5)
                    continue
                raise RuntimeError(f"REST {method} /{rel} on {self.spec.session} failed: {exc}") from exc
        raise RuntimeError(f"REST {method} /{rel} on {self.spec.session} exhausted retries: {last_exc}")

    def rest_mkdir_p(self, remote_dir: str) -> None:
        parts = [p for p in remote_dir.strip("/").split("/") if p]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            if cur in self._known_dirs:
                continue
            st, body = self._request("GET", cur, params={"content": "0"}, timeout=30)
            if st == 200:
                self._known_dirs.add(cur)
                continue
            if st == 404:
                st2, body2 = self._request("PUT", cur, json_data={"type": "directory"}, timeout=30)
                if st2 in (200, 201):
                    self._known_dirs.add(cur)
                    continue
                if st2 == 409:
                    st3, _ = self._request("GET", cur, params={"content": "0"}, timeout=30)
                    if st3 == 200:
                        self._known_dirs.add(cur)
                        continue
                raise RuntimeError(f"REST mkdir PUT /{cur} -> HTTP {st2}: {body2[:200]!r}")
            raise RuntimeError(f"REST mkdir GET /{cur} -> HTTP {st}: {body[:200]!r}")

    def rest_list_dir(self, remote_dir: str, *, missing_ok: bool = True) -> list[dict[str, Any]]:
        st, body = self._request("GET", remote_dir, params={"content": "1"}, timeout=45)
        if st == 404 and missing_ok:
            return []
        if st < 200 or st >= 300:
            raise RuntimeError(f"REST list /{remote_dir.strip('/')} -> HTTP {st}: {body[:200]!r}")
        data = json.loads(body.decode("utf-8"))
        if data.get("type") != "directory":
            return []
        return list(data.get("content") or ())

    def rest_read_bytes(
        self,
        remote_path: str,
        *,
        missing_ok: bool = False,
        timeout: int = 180,
    ) -> bytes | None:
        st, body = self._request("GET", remote_path, params={"content": "1"}, timeout=timeout)
        if st == 404 and missing_ok:
            return None
        if st < 200 or st >= 300:
            raise RuntimeError(f"REST GET /{remote_path.strip('/')} -> HTTP {st}: {body[:200]!r}")
        data = json.loads(body.decode("utf-8"))
        if data.get("type") == "directory":
            raise IsADirectoryError(f"Expected file, got directory: {remote_path}")
        fmt = data.get("format")
        content = data.get("content", "")
        if fmt == "base64":
            return base64.b64decode(content)
        if fmt == "json":
            return json.dumps(content, ensure_ascii=False).encode("utf-8")
        return str(content).encode("utf-8")

    def rest_upload_bytes(self, remote_path: str, payload: bytes, *, timeout: int = 180) -> None:
        rel = remote_path.strip("/")
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if parent:
            self.rest_mkdir_p(parent)
        b64 = base64.b64encode(payload).decode("ascii")
        body = {
            "name": rel.rsplit("/", 1)[-1],
            "path": rel,
            "type": "file",
            "format": "base64",
            "content": b64,
            "chunk": 1,
        }
        st, err = self._request("PUT", rel, json_data=body, timeout=timeout)
        if st == 404 and parent:
            self._known_dirs.discard(parent)
            self.rest_mkdir_p(parent)
            st, err = self._request("PUT", rel, json_data=body, timeout=timeout)
        if st < 200 or st >= 300:
            raise RuntimeError(f"REST PUT /{rel} -> HTTP {st}: {err[:200]!r}")

    def rest_delete(self, remote_path: str, *, missing_ok: bool = True) -> None:
        st, err = self._request("DELETE", remote_path, timeout=45)
        if st == 404 and missing_ok:
            return
        if st < 200 or st >= 300:
            raise RuntimeError(f"REST DELETE /{remote_path.strip('/')} -> HTTP {st}: {err[:200]!r}")

    def rest_rename_overwrite(self, src_remote: str, dst_remote: str) -> None:
        src_rel, dst_rel = src_remote.strip("/"), dst_remote.strip("/")
        self.rest_delete(dst_rel, missing_ok=True)
        st, err = self._request("PATCH", src_rel, json_data={"path": dst_rel}, timeout=45)
        if st < 200 or st >= 300:
            raise RuntimeError(f"REST PATCH /{src_rel} -> /{dst_rel} HTTP {st}: {err[:200]!r}")

    def rest_rename_unique(self, src_remote: str, dst_remote: str) -> None:
        src_rel, dst_rel = src_remote.strip("/"), dst_remote.strip("/")
        st, err = self._request("PATCH", src_rel, json_data={"path": dst_rel}, timeout=45)
        if st == 409:
            self.rest_delete(dst_rel, missing_ok=True)
            st, err = self._request("PATCH", src_rel, json_data={"path": dst_rel}, timeout=45)
        if st < 200 or st >= 300:
            raise RuntimeError(f"REST PATCH /{src_rel} -> /{dst_rel} HTTP {st}: {err[:200]!r}")


class SpoolEndpoint:
    """Uniform read/write interface over either a local filesystem spool or a remote Colab spool."""

    def read_model_meta(self) -> dict[str, Any] | None:
        raise NotImplementedError

    def pull_model_to_local(self, dst_pt: Path, dst_json: Path) -> dict[str, Any] | None:
        raise NotImplementedError

    def push_model_from_local(self, src_pt: Path, src_json: Path, meta: dict[str, Any]) -> None:
        raise NotImplementedError

    def push_model_meta_only(self, meta: dict[str, Any], *, existing_meta: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    def list_incoming_shards(self) -> list[str]:
        raise NotImplementedError

    def pull_shard_to_local(self, shard_name: str, local_dst: Path) -> None:
        raise NotImplementedError

    def push_shard_from_local(self, shard_name: str, local_src: Path) -> None:
        raise NotImplementedError

    def remove_incoming_shard(self, shard_name: str) -> None:
        raise NotImplementedError


def _model_filename(meta):
    return "latest_actor_model.safetensors" if meta.get("weights_format") == "safetensors" else "latest_actor_model.pt"


class LocalEndpoint(SpoolEndpoint):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        (self.root / "models").mkdir(parents=True, exist_ok=True)
        (self.root / "incoming").mkdir(parents=True, exist_ok=True)

    def model_file(self, meta) -> Path:
        return self.root / "models" / _model_filename(meta)

    @property
    def model_json(self) -> Path:
        return self.root / "models" / "latest_actor_model.json"

    def read_model_meta(self) -> dict[str, Any] | None:
        if not self.model_json.is_file():
            return None
        try:
            meta = json.loads(self.model_json.read_text(encoding="utf-8"))
            return meta if self.model_file(meta).is_file() else None
        except Exception:
            return None

    def pull_model_to_local(self, dst_pt: Path, dst_json: Path) -> dict[str, Any] | None:
        meta = self.read_model_meta()
        if meta is None:
            return None
        dst_pt.parent.mkdir(parents=True, exist_ok=True)
        dst_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = dst_pt.parent / f".{dst_pt.name}.tmp.{os.getpid()}"
        tmp_js = dst_json.parent / f".{dst_json.name}.tmp.{os.getpid()}"
        try:
            shutil.copy2(self.model_file(meta), tmp_pt)
            if _sha256_file(tmp_pt) != meta["sha256"]:
                raise RuntimeError("Model changed while copying from learner spool")
            tmp_js.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_pt, dst_pt)
            os.replace(tmp_js, dst_json)
        except BaseException:
            tmp_pt.unlink(missing_ok=True)
            tmp_js.unlink(missing_ok=True)
            raise
        return meta

    def push_model_from_local(self, src_pt: Path, src_json: Path, meta: dict[str, Any]) -> None:
        target = self.model_file(meta)
        tmp_pt = target.parent / f".{target.name}.tmp.{os.getpid()}"
        try:
            shutil.copy2(src_pt, tmp_pt)
            os.replace(tmp_pt, target)
            _save_json_atomic(self.model_json, meta)
        finally:
            tmp_pt.unlink(missing_ok=True)

    def push_model_meta_only(self, meta: dict[str, Any], *, existing_meta: dict[str, Any] | None = None) -> None:
        meta_out = _prepare_meta_only_payload(meta, existing_meta=existing_meta)
        _save_json_atomic(self.model_json, meta_out)

    def list_incoming_shards(self) -> list[str]:
        return sorted(p.name for p in (self.root / "incoming").glob("*.npz") if not p.name.startswith("."))

    def pull_shard_to_local(self, shard_name: str, local_dst: Path) -> None:
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_dst.parent / f".{local_dst.name}.tmp.{os.getpid()}"
        try:
            shutil.copy2(self.root / "incoming" / shard_name, tmp)
            with np.load(tmp, allow_pickle=False) as z:
                if "games" not in z.files:
                    raise ValueError("Missing game records")
            os.replace(tmp, local_dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def push_shard_from_local(self, shard_name: str, local_src: Path) -> None:
        dst = self.root / "incoming" / shard_name
        tmp = dst.parent / f".tmp_{shard_name}.{os.getpid()}"
        shutil.copy2(local_src, tmp)
        os.replace(tmp, dst)

    def remove_incoming_shard(self, shard_name: str) -> None:
        (self.root / "incoming" / shard_name).unlink(missing_ok=True)


class ColabEndpoint(SpoolEndpoint):
    """Pure HTTPS REST Colab spool endpoint (no `colab exec` WebSocket usage in steady state)."""

    def __init__(self, spec: ColabSpec, *, colab_bin: str) -> None:
        self.spec = spec
        self.client = ColabClient(spec, colab_bin=colab_bin)
        self.root = spec.remote_spool

    def read_model_meta(self) -> dict[str, Any] | None:
        raw = self.client.rest_read_bytes(f"{self.root}/models/latest_actor_model.json", missing_ok=True, timeout=45)
        if raw is None:
            return None
        try:
            meta = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        return meta if isinstance(meta, dict) else None

    def pull_model_to_local(self, dst_pt: Path, dst_json: Path) -> dict[str, Any] | None:
        meta = self.read_model_meta()
        if meta is None:
            return None
        expected_sha = str(meta.get("sha256", ""))
        raw_pt = self.client.rest_read_bytes(f"{self.root}/models/{_model_filename(meta)}", missing_ok=True, timeout=300)
        if raw_pt is None:
            return None
        if expected_sha and _sha256_bytes(raw_pt) != expected_sha:
            # Learner may have replaced .pt just before reading .json; re-read both once
            meta = self.read_model_meta()
            if meta is None:
                return None
            expected_sha = str(meta.get("sha256", ""))
            raw_pt = self.client.rest_read_bytes(f"{self.root}/models/{_model_filename(meta)}", missing_ok=True, timeout=300)
            if raw_pt is None or (expected_sha and _sha256_bytes(raw_pt) != expected_sha):
                raise RuntimeError(f"SHA mismatch downloading model from {self.spec.session}")

        dst_pt.parent.mkdir(parents=True, exist_ok=True)
        dst_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = dst_pt.parent / f".{dst_pt.name}.tmp.{os.getpid()}"
        tmp_js = dst_json.parent / f".{dst_json.name}.tmp.{os.getpid()}"
        try:
            tmp_pt.write_bytes(raw_pt)
            tmp_js.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_pt, dst_pt)
            os.replace(tmp_js, dst_json)
        except BaseException:
            tmp_pt.unlink(missing_ok=True)
            tmp_js.unlink(missing_ok=True)
            raise
        return meta

    def push_model_from_local(self, src_pt: Path, src_json: Path, meta: dict[str, Any]) -> None:
        models_dir = f"{self.root}/models"
        self.client.rest_mkdir_p(models_dir)
        pt_bytes = Path(src_pt).read_bytes()
        expected_sha = str(meta.get("sha256") or _sha256_bytes(pt_bytes))
        meta_out = dict(meta)
        meta_out["sha256"] = expected_sha

        if len(pt_bytes) <= CHUNK_THRESHOLD_BYTES:
            meta_out.pop("parts_dir", None)
            meta_out.pop("parts_count", None)
            meta_out.pop("compression", None)
            tmp_pt = f"{models_dir}/.tmp_model_{os.getpid()}_{uuid.uuid4().hex[:6]}.pt"
            self.client.rest_upload_bytes(tmp_pt, pt_bytes, timeout=300)
            self.client.rest_rename_overwrite(tmp_pt, f"{models_dir}/{_model_filename(meta)}")
        else:
            gz_bytes = gzip.compress(pt_bytes, compresslevel=1)
            parts_name = f"parts_{expected_sha[:12]}_{os.getpid()}_{uuid.uuid4().hex[:4]}"
            parts_remote = f"{models_dir}/{parts_name}"
            self.client.rest_mkdir_p(parts_remote)
            n_parts = 0
            for idx, off in enumerate(range(0, len(gz_bytes), PART_BYTES)):
                chunk = gz_bytes[off : off + PART_BYTES]
                part_remote = f"{parts_remote}/part_{idx:03d}.bin"
                self.client.rest_upload_bytes(part_remote, chunk, timeout=300)
                n_parts += 1
            meta_out["parts_dir"] = parts_name
            meta_out["parts_count"] = int(n_parts)
            meta_out["compression"] = "gzip"

        meta_bytes = (json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        tmp_js = f"{models_dir}/.tmp_model_{os.getpid()}_{uuid.uuid4().hex[:6]}.json"
        self.client.rest_upload_bytes(tmp_js, meta_bytes, timeout=60)
        self.client.rest_rename_overwrite(tmp_js, f"{models_dir}/latest_actor_model.json")

    def push_model_meta_only(self, meta: dict[str, Any], *, existing_meta: dict[str, Any] | None = None) -> None:
        models_dir = f"{self.root}/models"
        self.client.rest_mkdir_p(models_dir)
        meta_out = _prepare_meta_only_payload(meta, existing_meta=existing_meta)
        meta_bytes = (json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        tmp_js = f"{models_dir}/.tmp_model_{os.getpid()}_{uuid.uuid4().hex[:6]}.json"
        self.client.rest_upload_bytes(tmp_js, meta_bytes, timeout=60)
        self.client.rest_rename_overwrite(tmp_js, f"{models_dir}/latest_actor_model.json")

    def list_incoming_shards(self) -> list[str]:
        items = self.client.rest_list_dir(f"{self.root}/incoming", missing_ok=True)
        return sorted(
            str(item["name"])
            for item in items
            if item.get("type") != "directory"
            and str(item.get("name", "")).endswith(".npz")
            and not str(item.get("name", "")).startswith(".")
        )

    def pull_shard_to_local(self, shard_name: str, local_dst: Path) -> None:
        raw = self.client.rest_read_bytes(f"{self.root}/incoming/{shard_name}", timeout=180)
        assert raw is not None
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_dst.parent / f".{local_dst.name}.tmp.{os.getpid()}"
        try:
            tmp.write_bytes(raw)
            with np.load(tmp, allow_pickle=False) as z:
                if "games" not in z.files:
                    raise ValueError("Missing game records")
            os.replace(tmp, local_dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def push_shard_from_local(self, shard_name: str, local_src: Path) -> None:
        inc = f"{self.root}/incoming"
        self.client.rest_mkdir_p(inc)
        tmp = f"{inc}/.tmp_{shard_name}_{os.getpid()}_{uuid.uuid4().hex[:4]}"
        self.client.rest_upload_bytes(tmp, Path(local_src).read_bytes(), timeout=180)
        self.client.rest_rename_unique(tmp, f"{inc}/{shard_name}")

    def remove_incoming_shard(self, shard_name: str) -> None:
        self.client.rest_delete(f"{self.root}/incoming/{shard_name}", missing_ok=True)


def _prepare_meta_only_payload(
    meta: dict[str, Any],
    *,
    existing_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update round/tau/mode metadata while keeping chunked-download descriptors valid on the Actor."""
    meta_out = dict(meta)
    for k in ("parts_dir", "parts_count", "compression"):
        meta_out.pop(k, None)
    if existing_meta is not None and str(existing_meta.get("sha256", "")) == str(meta_out.get("sha256", "")):
        for k in ("parts_dir", "parts_count", "compression"):
            if k in existing_meta:
                meta_out[k] = existing_meta[k]
    return meta_out


def _needs_model_push(l_meta: dict[str, Any] | None, a_meta: dict[str, Any] | None, min_round_step: int) -> bool:
    if l_meta is None:
        return False
    l_sha = str(l_meta.get("sha256", ""))
    if not l_sha:
        return False
    if a_meta is None:
        return True
    if str(a_meta.get("sha256", "")) == l_sha:
        return False
    l_round = int(l_meta.get("round", 0))
    a_round = int(a_meta.get("round", -999))
    return (l_round - a_round) >= max(1, int(min_round_step)) or l_round < a_round


def _needs_meta_only_push(l_meta: dict[str, Any] | None, a_meta: dict[str, Any] | None, min_round_step: int) -> bool:
    if l_meta is None or a_meta is None:
        return False
    l_sha = str(l_meta.get("sha256", ""))
    if not l_sha or str(a_meta.get("sha256", "")) != l_sha:
        return False
    l_round = int(l_meta.get("round", 0))
    a_round = int(a_meta.get("round", -999))
    if (l_round - a_round) >= max(1, int(min_round_step)) or l_round < a_round:
        return True
    if bool(l_meta.get("continual", False)) != bool(a_meta.get("continual", False)):
        return True
    if l_round == a_round and l_meta.get("tau_play") != a_meta.get("tau_play"):
        return True
    return False


def sync_once(
    learner: SpoolEndpoint,
    actors: list[tuple[str, SpoolEndpoint]],
    *,
    cache_dir: Path | None = None,
    min_model_round_step: int = 1,
    max_learner_pending_shards: int = 20,
    max_actor_shard_lag: int = 32,
) -> dict[str, Any]:
    """Perform one resilient sync cycle: push latest model/meta Learner->Actors and pull shards newest-first globally."""
    stats: dict[str, Any] = {
        "models_pushed": 0,
        "meta_pushed": 0,
        "shards_moved": 0,
        "stale_shards_pruned": 0,
        "learner_round": None,
        "learner_sha": None,
        "learner_pending_shards": None,
        "shard_sync_paused": False,
        "errors": [],
    }
    stage_dir = Path(tempfile.mkdtemp(prefix=".actor_bridge_stage_"))
    try:
        try:
            l_meta = learner.read_model_meta()
        except Exception as exc:
            stats["errors"].append(f"learner_meta: {exc}")
            l_meta = None

        learner_round: int | None = None
        if l_meta is not None:
            learner_round = int(l_meta.get("round", 0))
            stats["learner_round"] = learner_round
            stats["learner_sha"] = str(l_meta.get("sha256", ""))

        learner_pending = 0
        pending_cap = max(0, int(max_learner_pending_shards))
        try:
            learner_pending = len(learner.list_incoming_shards())
            stats["learner_pending_shards"] = learner_pending
            if pending_cap > 0 and learner_pending >= pending_cap:
                stats["shard_sync_paused"] = True
        except Exception as exc:
            stats["errors"].append(f"learner_incoming: {exc}")
            learner_pending = 0

        cached_pt: Path | None = None
        cached_js: Path | None = None

        def _ensure_learner_model() -> tuple[dict[str, Any] | None, Path | None, Path | None]:
            nonlocal l_meta, learner_round, cached_pt, cached_js
            if l_meta is None:
                return None, None, None
            if cached_pt is not None and cached_js is not None and cached_pt.is_file() and cached_js.is_file():
                return l_meta, cached_pt, cached_js
            sha = str(l_meta.get("sha256", ""))
            if cache_dir is not None and sha:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                pt_c = cdir / f"model_{sha[:16]}.pt"
                js_c = cdir / f"model_{sha[:16]}.json"
                if pt_c.is_file() and js_c.is_file() and _sha256_file(pt_c) == sha:
                    cached_pt, cached_js = pt_c, js_c
                    return l_meta, cached_pt, cached_js
                pulled_meta = learner.pull_model_to_local(pt_c, js_c)
                if pulled_meta is not None:
                    l_meta = pulled_meta
                    learner_round = int(l_meta.get("round", 0))
                    stats["learner_round"] = learner_round
                    stats["learner_sha"] = str(l_meta.get("sha256", ""))
                    cached_pt, cached_js = pt_c, js_c
                    return l_meta, cached_pt, cached_js
                return None, None, None

            pt_s = stage_dir / "latest_actor_model.pt"
            js_s = stage_dir / "latest_actor_model.json"
            pulled_meta = learner.pull_model_to_local(pt_s, js_s)
            if pulled_meta is not None:
                l_meta = pulled_meta
                learner_round = int(l_meta.get("round", 0))
                stats["learner_round"] = learner_round
                stats["learner_sha"] = str(l_meta.get("sha256", ""))
                cached_pt, cached_js = pt_s, js_s
                return l_meta, cached_pt, cached_js
            return None, None, None

        # Phase 1: push model weights or lightweight metadata updates to all actors
        if l_meta is not None:
            for label, actor in actors:
                try:
                    a_meta = actor.read_model_meta()
                    if _needs_model_push(l_meta, a_meta, min_model_round_step):
                        cur_meta, m_pt, m_js = _ensure_learner_model()
                        if cur_meta is not None and m_pt is not None and m_js is not None:
                            actor.push_model_from_local(m_pt, m_js, cur_meta)
                            stats["models_pushed"] += 1
                            print(
                                f"[{_utc_now_iso()}][bridge] Pushed model r={cur_meta.get('round')} "
                                f"sha={str(cur_meta.get('sha256'))[:12]} -> {label}",
                                flush=True,
                            )
                    elif _needs_meta_only_push(l_meta, a_meta, min_model_round_step):
                        actor.push_model_meta_only(l_meta, existing_meta=a_meta)
                        stats["meta_pushed"] += 1
                        print(
                            f"[{_utc_now_iso()}][bridge] Refreshed model meta r={l_meta.get('round')} "
                            f"tau={l_meta.get('tau_play')} -> {label}",
                            flush=True,
                        )
                except Exception as exc:
                    err_msg = f"{label}: {exc}"
                    stats["errors"].append(err_msg)
                    print(f"[{_utc_now_iso()}][bridge:warn] Transient error on {err_msg}", flush=True)

        # Phase 2: prune stale shards per actor and gather global candidate queue
        shard_lag_cap = max(0, int(max_actor_shard_lag))
        all_candidates: list[tuple[int, str, int, str, SpoolEndpoint]] = []
        for idx_actor, (label, actor) in enumerate(actors):
            try:
                for shard_name in actor.list_incoming_shards():
                    sr = _parse_shard_round(shard_name)
                    if shard_lag_cap > 0 and learner_round is not None and sr is not None and (learner_round - sr) > shard_lag_cap:
                        actor.remove_incoming_shard(shard_name)
                        stats["stale_shards_pruned"] += 1
                        continue
                    all_candidates.append((sr if sr is not None else -1, shard_name, idx_actor, label, actor))
            except Exception as exc:
                err_msg = f"{label}: {exc}"
                stats["errors"].append(err_msg)
                print(f"[{_utc_now_iso()}][bridge:warn] Transient error on {err_msg}", flush=True)

        # Phase 3: pull globally newest-first across all actors up to pending_cap
        all_candidates.sort(key=lambda it: (it[0], it[1], -it[2]), reverse=True)
        for _sr, shard_name, _idx_actor, label, actor in all_candidates:
            if pending_cap > 0 and (stats["learner_pending_shards"] is None or learner_pending >= pending_cap):
                stats["shard_sync_paused"] = True
                break
            staged_shard = stage_dir / shard_name
            try:
                actor.pull_shard_to_local(shard_name, staged_shard)
                learner.push_shard_from_local(shard_name, staged_shard)
                actor.remove_incoming_shard(shard_name)
                stats["shards_moved"] += 1
                learner_pending += 1
                stats["learner_pending_shards"] = learner_pending
                print(f"[{_utc_now_iso()}][bridge] Synced shard {shard_name} from {label} -> learner", flush=True)
            except Exception as exc:
                err_msg = f"{label}: {exc}"
                stats["errors"].append(err_msg)
                print(f"[{_utc_now_iso()}][bridge:warn] Transient error on {err_msg}", flush=True)
            finally:
                staged_shard.unlink(missing_ok=True)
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
    ap.add_argument("--min-model-round-step", type=int, default=1)
    ap.add_argument(
        "--max-learner-pending-shards",
        type=int,
        default=20,
        help="Pause moving shards when Learner incoming/ reaches this count (0 disables).",
    )
    ap.add_argument(
        "--max-actor-shard-lag",
        type=int,
        default=32,
        help="Prune actor shards older than (learner_round - lag) before download (0 disables).",
    )
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--status-file", type=Path, default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--colab-bin", default="colab")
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

    totals = {"cycles": 0, "models_pushed_total": 0, "meta_pushed_total": 0, "shards_moved_total": 0, "stale_shards_pruned_total": 0}

    def _record_status(res: dict[str, Any]) -> None:
        totals["cycles"] += 1
        totals["models_pushed_total"] += int(res.get("models_pushed", 0))
        totals["meta_pushed_total"] += int(res.get("meta_pushed", 0))
        totals["shards_moved_total"] += int(res.get("shards_moved", 0))
        totals["stale_shards_pruned_total"] += int(res.get("stale_shards_pruned", 0))
        if args.status_file is not None:
            payload = {
                "updated_at": _utc_now_iso(),
                "actors": [lbl for lbl, _ in actors],
                "min_model_round_step": int(args.min_model_round_step),
                "max_learner_pending_shards": int(args.max_learner_pending_shards),
                "max_actor_shard_lag": int(args.max_actor_shard_lag),
                **totals,
                "last_cycle": res,
            }
            _save_json_atomic(args.status_file, payload)

    if args.once:
        res = sync_once(
            learner,
            actors,
            cache_dir=args.cache_dir,
            min_model_round_step=int(args.min_model_round_step),
            max_learner_pending_shards=int(args.max_learner_pending_shards),
            max_actor_shard_lag=int(args.max_actor_shard_lag),
        )
        _record_status(res)
        print(f"[bridge] --once summary: {res}", flush=True)
        return 0 if not res["errors"] else 1

    print(
        f"[bridge] Running continuous REST sync every {args.interval}s across {len(actors)} actor(s) "
        f"(min_model_round_step={args.min_model_round_step}, "
        f"max_learner_pending_shards={args.max_learner_pending_shards}, "
        f"max_actor_shard_lag={args.max_actor_shard_lag})...",
        flush=True,
    )
    while True:
        if args.stop_sentinel is not None and args.stop_sentinel.exists():
            break
        res = sync_once(
            learner,
            actors,
            cache_dir=args.cache_dir,
            min_model_round_step=int(args.min_model_round_step),
            max_learner_pending_shards=int(args.max_learner_pending_shards),
            max_actor_shard_lag=int(args.max_actor_shard_lag),
        )
        _record_status(res)
        time.sleep(max(1.0, float(args.interval)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
