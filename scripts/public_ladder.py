"""Run the public engine ladder: engines and our checkpoints play each other in pairs of games, close matches first.

The runner keeps every game in `games.jsonl`, so it can be stopped and restarted at any time. With `--worker-config`
it also fetches our latest evaluated checkpoint from the Hub once a day and uploads results as they finish.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.engine_packs import default_engines_cache_dir, resolve_engine_homes
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_engines import EnginePlayer, EnginePool, EngineSpec, play_game
from minimax_flow.xiangqi_recipe import load_xq_eval_openings

GAME = "xiangqi"
# The held-out evaluation openings followed by 74 more (scripts/gen_xiangqi_ladder_openings.py); opening ids index this list.
LADDER_OPENINGS = REPO / "data" / "xiangqi_ladder_openings_124.json"
ROUNDS_APART = 64  # a run's next checkpoint enters this many training rounds later
ACTIVE_CHECKPOINTS = 2  # per run; older ones keep their rating and play no new games
SYNC_SECONDS = 60
RENEW_SECONDS = 300
IDLE_POLL_SECONDS = 60
UPLOAD_GAMES = 40
MAX_FAILURES = 3  # then leave that pair alone until the next start


def default_ladder_cache_dir(game: str = GAME) -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "tengen" / "ladder" / game

ELO = 400 / math.log(10)


def fit(ids: list[str], games: dict[tuple[str, str], tuple[float, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Bradley-Terry ratings and their covariance, centred on the mean of the pool.

    Each player also gets one virtual draw spread over its opponents, which keeps clean sweeps finite.
    """
    index = {name: i for i, name in enumerate(ids)}
    total = np.zeros(len(ids))
    for (a, b), (_, n) in games.items():
        total[index[a]] += n
        total[index[b]] += n
    rows = []
    for (a, b), (score, n) in games.items():
        if n:
            i, j = index[a], index[b]
            prior = n / total[i] + n / total[j]
            rows.append((i, j, score + prior / 2, n + prior))
    theta = np.zeros(len(ids))
    centre = np.ones((len(ids), len(ids))) / len(ids)
    for _ in range(200):
        gradient, info = np.zeros(len(ids)), centre.copy()
        for i, j, score, n in rows:
            p = 1 / (1 + math.exp(theta[j] - theta[i]))
            gradient[i] += score - n * p
            gradient[j] -= score - n * p
            h = n * p * (1 - p)
            info[i, i] += h
            info[j, j] += h
            info[i, j] -= h
            info[j, i] -= h
        step = np.linalg.solve(info + 1e-9 * np.eye(len(ids)), gradient)
        theta += step / max(1.0, np.abs(step).max())
        if np.abs(step).max() < 1e-9:
            break
    covariance = np.linalg.inv(info + 1e-9 * np.eye(len(ids))) - centre
    return theta - theta.mean(), covariance


def tally(records: list[dict]) -> dict[tuple[str, str], tuple[float, int]]:
    out: dict[tuple[str, str], tuple[float, int]] = {}
    for r in records:
        a, b = sorted((r["red"], r["black"]))
        score, n = out.get((a, b), (0.0, 0))
        out[a, b] = (score + (r["red_score"] if r["red"] == a else 1 - r["red_score"]), n + 1)
    return out


def unique(records: list[dict]) -> list[dict]:
    """Keep the first record of each game, so a replayed opening never counts twice."""
    kept: dict = {}
    for r in records:
        kept.setdefault((r["red"], r["black"], r["opening"]), r)
    return list(kept.values())


def next_opening(records: list[dict], pair: tuple[str, str], pending: set[int], count: int) -> int:
    """First opening this pair has not finished with both colours."""
    done = [{r["opening"] for r in records if (r["red"], r["black"]) == order} for order in (pair, pair[::-1])]
    return next(i for i in range(count) if i not in pending and not (i in done[0] and i in done[1]))


def retired(checkpoints: list[dict], archived=frozenset()) -> set[str]:
    """Checkpoints of archived runs, and those that newer ones of the same run have replaced."""
    runs: dict[str, list[dict]] = {}
    for c in sorted(checkpoints, key=lambda c: -c["milestone"]):
        runs.setdefault(c["run_id"], []).append(c)
    return {p["id"] for run, entered in runs.items() for p in checkpoint_players(entered[0 if run in archived else ACTIVE_CHECKPOINTS:])}


def choose(
    ids, played, pending, cap, blocked=frozenset(), resting=frozenset(), *, allowed: Callable[[tuple[str, str]], bool] | None = None,
) -> tuple[str, str] | None:
    """Pick the pairing whose next games shrink the rating errors most. Everyone meets once first."""
    counts = {p: played.get(p, (0, 0))[1] + pending.get(p, 0) for p in combinations(ids, 2)}
    open_pairs = [
        p for p, n in counts.items()
        if n < cap and p not in blocked and resting.isdisjoint(p) and (allowed is None or allowed(p))
    ]
    if not open_pairs:
        return None
    unmet = [p for p in open_pairs if counts[p] == 0]
    if unmet:
        return unmet[0]
    theta, cov = fit(ids, {p: (played.get(p, (0.0, 0))[0] + pending.get(p, 0) / 2, n) for p, n in counts.items()})
    index = {name: i for i, name in enumerate(ids)}

    def gain(pair):
        i, j = index[pair[0]], index[pair[1]]
        p = 1 / (1 + math.exp(theta[j] - theta[i]))
        return p * (1 - p) * float(np.sum((cov[:, i] - cov[:, j]) ** 2))

    return max(open_pairs, key=gain)


def limit_tag(limit: str) -> str:
    kind, amount = limit.split()
    return f"{kind[0]}{amount}"


def _resolve_node_bin(home: Path, *, allow_system_node: bool) -> str:
    local_node = home / "node"
    if local_node.is_file() and os.access(local_node, os.X_OK):
        return str(local_node)
    if allow_system_node:
        return shutil.which("node") or str(local_node)
    return str(local_node)


def load_engines(
    path: Path,
    root: Path | None = None,
    *,
    homes: dict[str, Path] | None = None,
    allow_system_node: bool | None = None,
) -> tuple[dict[str, EngineSpec], list[dict]]:
    """Read the engine list. Each search limit of an engine is a separate player."""
    if homes is None and root is None:
        raise ValueError("Either root or homes must be provided")
    use_system_node = (homes is not None) if allow_system_node is None else allow_system_node
    specs, players = {}, []
    for engine in json.loads(path.read_text())["engines"]:
        if homes is not None:
            if engine["id"] not in homes:
                continue
            home = homes[engine["id"]].resolve()
        else:
            assert root is not None
            home = root.resolve() / engine["dir"]
        node_bin = _resolve_node_bin(home, allow_system_node=use_system_node)
        command = [
            part.replace("{dir}", str(home)).replace("{python}", sys.executable).replace("{node}", node_bin)
            for part in engine["command"]
        ]
        options = {k: v.replace("{dir}", str(home)) for k, v in engine.get("options", {}).items()}
        device = str(engine.get("device", "cpu"))
        max_instances = engine.get("max_instances")
        for limit in engine["limits"]:
            name = f"{engine['id']}@{limit_tag(limit)}"
            specs[name] = EngineSpec(
                command=command,
                limit=limit,
                protocol=engine.get("protocol", "uci"),
                options=options,
                first_rank=engine.get("first_rank", 0),
                cwd=str(home),
                device=device,
                max_instances=(None if max_instances is None else int(max_instances)),
            )
            players.append({
                "id": name, "engine": engine["id"], "name": engine["name"], "version": engine["version"], "search_limit": limit,
                "run_id": None, "milestone": None, "details": {k: engine[k] for k in ("author", "source", "license", "method")},
            })
    return specs, players


def checkpoint_key(player_id: str) -> str:
    """Strip the `@e<evals>` suffix so every search budget of a checkpoint shares one loaded model."""
    return player_id.rsplit("@", 1)[0]


def checkpoint_evals(player_id: str) -> int:
    """Parse the search budget from `<run>:r<milestone>@e<evals>`."""
    tag = player_id.rsplit("@", 1)[1]
    if not tag.startswith("e") or not tag[1:].isdigit():
        raise ValueError(f"Unexpected checkpoint player id {player_id!r}")
    return int(tag[1:])


def _is_gpu_engine(specs: set[str] | frozenset[str] | dict[str, EngineSpec], pid: str) -> bool:
    if not isinstance(specs, dict):
        return False
    spec = specs.get(pid)
    return spec is not None and spec.device == "gpu"


def _is_cpu_engine(specs: set[str] | frozenset[str] | dict[str, EngineSpec], pid: str) -> bool:
    if isinstance(specs, dict):
        spec = specs.get(pid)
        return spec is not None and spec.device == "cpu"
    return pid in specs


def next_scheduled_pair(
    ids: list[str],
    played: dict[tuple[str, str], tuple[float, int]],
    pending_counts: dict[tuple[str, str], int],
    cap: int,
    *,
    blocked: set[tuple[str, str]] | frozenset[tuple[str, str]],
    resting: set[str] | frozenset[str],
    engine_ids: set[str] | frozenset[str] | dict[str, EngineSpec],
    active_pairs: list[tuple[str, str]],
    cpu_workers: int,
    gpu_workers: int,
    gpu_engine_workers: int = 1,
) -> tuple[str, str] | None:
    """Schedule the most informative pairing that fits current GPU and CPU concurrency limits.

    Filters eligible pairings up front so unmet pairs still run first, while honoring `cpu_workers == 0`
    (never launching external CPU engine processes) and leaving CPU headroom when mixed GPU-vs-CPU games run.
    """
    is_gpu_eng = lambda p: _is_gpu_engine(engine_ids, p[0]) or _is_gpu_engine(engine_ids, p[1])
    is_cpu_only = lambda p: _is_cpu_engine(engine_ids, p[0]) and _is_cpu_engine(engine_ids, p[1])
    is_mixed = lambda p: (not is_cpu_only(p)) and (_is_cpu_engine(engine_ids, p[0]) or _is_cpu_engine(engine_ids, p[1]))
    is_net_pair = lambda p: (p[0] not in engine_ids) or (p[1] not in engine_ids)
    active_net = sum(1 for p in active_pairs if is_net_pair(p))
    active_gpu_eng = sum(1 for p in active_pairs if is_gpu_eng(p))
    active_mixed = sum(1 for p in active_pairs if is_mixed(p))
    active_cpu_only = sum(1 for p in active_pairs if is_cpu_only(p))
    cpu_budget = max(1, cpu_workers - active_mixed // 2) if cpu_workers > 0 else 0

    def can_schedule(pair: tuple[str, str]) -> bool:
        if is_cpu_only(pair):
            return active_cpu_only < cpu_budget
        if is_net_pair(pair) and active_net >= gpu_workers:
            return False
        if is_gpu_eng(pair) and active_gpu_eng >= gpu_engine_workers:
            return False
        if is_mixed(pair) and cpu_workers <= 0:
            return False
        return True

    return choose(ids, played, pending_counts, cap, blocked, resting, allowed=can_schedule)


def checkpoint_players(checkpoints: list[dict]) -> list[dict]:
    return [{
        "id": f"{c['run_id']}:r{c['milestone']}@e{evals}", "engine": c["run_id"], "name": c["title"],
        "version": str(c["milestone"]), "search_limit": f"evals {evals}", "run_id": c["run_id"], "milestone": c["milestone"],
        "details": {"method": c["arm"]},
    } for c in checkpoints for evals in c["evals"]]


class HubHTTPError(ConnectionError):
    """HTTP error returned by the Hub, preserving status_code for retry vs permanent handling."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def is_record_validation_error(self) -> bool:
        return self.status_code in (400, 409)

    @property
    def is_auth_error(self) -> bool:
        return self.status_code in (401, 403, 426)


class Hub:
    """The Hub as seen by a worker key that may evaluate."""

    def __init__(self, config: Path) -> None:
        worker = json.loads(config.read_text())
        self.url, self.token = worker["hub_url"].rstrip("/"), worker["api_token"]
        self.node_id = str(worker.get("node_id") or socket.gethostname())
        self.unusable: set[str] = set()
        self.archived: set[str] = set()

    def call(self, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.url}/api/v1/ladder-runner/{path}", data=None if body is None else json.dumps(body).encode(),
            headers={"authorization": f"Bearer {self.token}", "content-type": "application/json", "user-agent": "tengen-ladder/1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read(300).decode(errors="replace")
            raise HubHTTPError(error.code, f"{path}: HTTP {error.code} {detail}") from None
        except http.client.HTTPException as error:
            raise ConnectionError(f"{path}: {error}") from None

    def admit_checkpoints(self, out: Path, checkpoints: list[dict], evals: list[int], check: Callable[[dict], None]) -> None:
        """Enter a run's newest checkpoint once it is far enough ahead of the last one that entered."""
        now = datetime.now(timezone.utc)
        reply = self.call(f"checkpoints/{GAME}")
        self.archived = set(reply["archived"])
        for offer in reply["checkpoints"]:
            last = max((c["milestone"] for c in checkpoints if c["run_id"] == offer["run_id"]), default=None)
            if offer["sha256"] in self.unusable or (last is not None and offer["milestone"] < last + ROUNDS_APART):
                continue
            with urllib.request.urlopen(offer["download"], timeout=600) as response:
                blob = response.read()
            if hashlib.sha256(blob).hexdigest() != offer["sha256"]:
                raise ConnectionError(f"{offer['run_id']} r{offer['milestone']} does not match its fingerprint")
            entry = {k: offer[k] for k in ("run_id", "title", "arm", "seed", "milestone", "sha256")} | {
                "file": f"{offer['run_id']}_r{offer['milestone']}.pt.zst", "evals": evals, "entered_at": now.isoformat(timespec="seconds"),
            }
            (out / entry["file"]).write_bytes(blob)
            try:
                check(entry)
            except Exception as error:
                self.unusable.add(offer["sha256"])
                print(f"Cannot use {entry['file']}: {error!r}", flush=True)
                continue
            checkpoints.append(entry)
            save_json(out / "checkpoints.json", checkpoints)

    def upload(self, out: Path, records: list[dict], players: list[dict], conditions: dict) -> None:
        """Send finished games that the Hub has not confirmed. Resending a game is harmless."""
        marker = out / "uploaded.json"
        done = json.loads(marker.read_text()) if marker.exists() else 0
        while done < len(records):
            batch = records[done : done + UPLOAD_GAMES]
            names = {r[side] for r in batch for side in ("red", "black")}
            self.call("results", {
                "game": GAME, "conditions": conditions, "players": [p for p in players if p["id"] in names],
                "games": [{
                    "first": r["red"], "second": r["black"], "opening": r["opening"], "first_score": r["red_score"],
                    "ending": r["end"], "moves": r["actions"], "first_ms": r["red_ms"], "second_ms": r["black_ms"], "played_at": r["at"],
                } for r in batch],
            })
            done += len(batch)
            save_json(marker, done)

    def lease(
        self,
        *,
        count: int,
        max_openings: int,
        available_engines: list[str],
        allow_networks: bool,
        evals: list[int] | None = None,
        players: list[dict] | None = None,
        lease_ttl_sec: int = 1800,
        idle_fill: bool = False,
    ) -> dict:
        body: dict = {
            "game": GAME,
            "node_id": self.node_id,
            "count": count,
            "max_openings": max_openings,
            "available_engines": available_engines,
            "allow_networks": allow_networks,
            "lease_ttl_sec": lease_ttl_sec,
        }
        if evals is not None:
            body["evals"] = evals
        if players:
            body["players"] = players
        if idle_fill:
            body["idle_fill"] = True
        return self.call("lease", body)

    def renew_leases(self, lease_ids: list[str], lease_ttl_sec: int = 1800) -> dict:
        return self.call(
            "lease/renew",
            {"node_id": self.node_id, "lease_ids": lease_ids, "lease_ttl_sec": lease_ttl_sec},
        )

    def release_leases(self, lease_ids: list[str] | None = None) -> dict:
        if lease_ids is None:
            try:
                return self.call("lease/release", {"node_id": self.node_id})
            except HubHTTPError as error:
                if error.status == 404:
                    return {"ok": False, "released": 0}
                raise
        if not lease_ids:
            return {"ok": True, "released": 0}
        released = 0
        for i in range(0, len(lease_ids), 64):
            batch = list(lease_ids[i : i + 64])
            try:
                reply = self.call("lease/release", {"node_id": self.node_id, "lease_ids": batch})
                released += int(reply.get("released", 0))
            except HubHTTPError as error:
                if error.status == 404:
                    return {"ok": False, "released": released}
                raise
        return {"ok": True, "released": released}

    def upload_batch(
        self,
        records: list[dict],
        players: list[dict],
        conditions: dict,
        *,
        ignore_conflicts: bool = True,
    ) -> dict:
        names = {r[side] for r in records for side in ("red", "black")}
        return self.call(
            "results",
            {
                "game": GAME,
                "conditions": conditions,
                "ignore_conflicts": ignore_conflicts,
                "players": [p for p in players if p["id"] in names],
                "games": [
                    {
                        "first": r["red"],
                        "second": r["black"],
                        "opening": r["opening"],
                        "first_score": r["red_score"],
                        "ending": r["end"],
                        "moves": r["actions"],
                        "first_ms": r["red_ms"],
                        "second_ms": r["black_ms"],
                        "played_at": r["at"],
                    }
                    for r in records
                ],
            },
        )


def _safe_node_slug(node_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", node_id).strip("._-")
    return (slug or "node")[:64]


def _read_jsonl_tolerant(path: Path) -> tuple[list[dict], bool]:
    if not path.exists():
        return [], False
    out: list[dict] = []
    had_corrupt = False
    raw = path.read_text(encoding="utf-8", errors="replace")
    if raw and not raw.endswith("\n"):
        had_corrupt = True
    for lineno, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            had_corrupt = True
            print(f"Skipping malformed line {lineno} in {path}", flush=True)
    return unique(out), had_corrupt


@contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class PendingUploadQueue:
    """Cross-process safe queue of finished games awaiting Hub confirmation (emptied once confirmed)."""

    def __init__(self, path: Path, *, dead_letter_path: Path | None = None) -> None:
        self.path = path
        self.lock_path = path.with_name(f".{path.name}.lock")
        self.dead_letter_path = dead_letter_path or path.with_name(f"dead_letter_{path.name}")
        self._lock = threading.Lock()
        with self._lock, _file_lock(self.lock_path):
            records, had_corrupt = _read_jsonl_tolerant(path)
            self.records: list[dict] = records
            if had_corrupt:
                self._rewrite_locked()

    def _rewrite_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8") as sink:
            for rec in self.records:
                sink.write(json.dumps(rec, separators=(",", ":")) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
        tmp.replace(self.path)

    def _quarantine_record(self, rec: dict, reason: str) -> None:
        self.dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
        with self.dead_letter_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps({"reason": reason, "record": rec}, separators=(",", ":")) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
        print(f"Quarantined rejected game ({rec.get('red')} vs {rec.get('black')} o={rec.get('opening')}): {reason}", flush=True)

    def append(self, items: list[dict]) -> None:
        if not items:
            return
        with self._lock, _file_lock(self.lock_path):
            disk_records, had_corrupt = _read_jsonl_tolerant(self.path)
            seen = {(r["red"], r["black"], r["opening"]) for r in disk_records}
            fresh = []
            for r in items:
                key = (r["red"], r["black"], r["opening"])
                if key in seen:
                    continue
                seen.add(key)
                fresh.append(r)
            self.records = disk_records + fresh
            if had_corrupt:
                self._rewrite_locked()
            elif fresh:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as sink:
                    for rec in fresh:
                        sink.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    sink.flush()
                    os.fsync(sink.fileno())

    def _drop_records(self, batch: list[dict]) -> None:
        with self._lock, _file_lock(self.lock_path):
            disk_records, _ = _read_jsonl_tolerant(self.path)
            confirmed = {(r["red"], r["black"], r["opening"]) for r in batch}
            self.records = [r for r in disk_records if (r["red"], r["black"], r["opening"]) not in confirmed]
            self._rewrite_locked()

    def _upload_with_isolation(
        self, hub: Hub, batch: list[dict], players: list[dict], conditions: dict, *, allow_single_quarantine: bool = False
    ) -> tuple[int, bool]:
        """Returns `(sent_count, any_accepted)`. Only quarantines a record on 400/409 when isolated from good ones."""
        try:
            hub.upload_batch(batch, players, conditions, ignore_conflicts=True)
            self._drop_records(batch)
            return len(batch), True
        except HubHTTPError as err:
            if err.is_auth_error or not err.is_record_validation_error:
                raise
            if len(batch) == 1:
                if allow_single_quarantine or err.status_code == 400:
                    self._quarantine_record(batch[0], str(err))
                    self._drop_records(batch)
                    return 0, False
                raise
            mid = len(batch) // 2
            left, right = batch[:mid], batch[mid:]
            # Probe both halves: only quarantine bad records if at least one half succeeds (not a systemic error).
            left_err = right_err = None
            left_sent = right_sent = 0
            left_ok = right_ok = False
            try:
                hub.upload_batch(left, players, conditions, ignore_conflicts=True)
                self._drop_records(left)
                left_sent, left_ok = len(left), True
            except HubHTTPError as e:
                if e.is_auth_error or not e.is_record_validation_error:
                    raise
                left_err = e
            try:
                hub.upload_batch(right, players, conditions, ignore_conflicts=True)
                self._drop_records(right)
                right_sent, right_ok = len(right), True
            except HubHTTPError as e:
                if e.is_auth_error or not e.is_record_validation_error:
                    raise
                right_err = e
            if not left_ok and not right_ok:
                # Both halves rejected: treat as systemic error and preserve the queue for retry.
                raise left_err or right_err or err
            total = left_sent + right_sent
            if left_err is not None:
                s, _ = self._upload_with_isolation(hub, left, players, conditions, allow_single_quarantine=True)
                total += s
            if right_err is not None:
                s, _ = self._upload_with_isolation(hub, right, players, conditions, allow_single_quarantine=True)
                total += s
            return total, True

    def flush(self, hub: Hub, players: list[dict], conditions: dict) -> int:
        sent = 0
        while True:
            with self._lock, _file_lock(self.lock_path):
                self.records, _ = _read_jsonl_tolerant(self.path)
                if not self.records:
                    return sent
                batch = list(self.records[:UPLOAD_GAMES])
            added, _ = self._upload_with_isolation(hub, batch, players, conditions)
            sent += added


def offer_evals(offer: dict, fallback: list[int]) -> list[int]:
    """Search budgets the Hub fixed for this generation when it entered the ladder; `--evals` only for Hubs that predate it."""
    raw = offer.get("evals")
    if raw is None:
        return list(fallback)
    if not isinstance(raw, list) or not raw or not all(type(e) is int and e >= 1 for e in raw):
        raise ValueError(f"Invalid evals {raw!r} for {offer.get('run_id')} r{offer.get('milestone')}")
    return list(dict.fromkeys(raw))


def sync_distributed_checkpoints(
    cache_dir: Path,
    offers: list[dict],
    evals: list[int],
    check: Callable[[dict], None],
    active_map: dict[str, dict],
    unusable: set[str],
    *,
    in_use_keys: set[str] | frozenset[str] = frozenset(),
) -> list[dict]:
    """Download, verify, and cache active Hub checkpoints; prune superseded files not in use."""
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    keep_files: set[str] = set()
    advertised_keys: set[str] = set()
    newly_added: list[dict] = []

    for k in in_use_keys:
        if k in active_map:
            keep_files.add(Path(active_map[k]["file"]).name)

    for offer in offers:
        sha = str(offer["sha256"]).lower()
        key = f"{offer['run_id']}:r{offer['milestone']}"
        advertised_keys.add(key)
        rel_file = f"checkpoints/{offer['run_id']}_r{offer['milestone']}_{sha[:12]}.pt.zst"
        dest = cache_dir / rel_file
        keep_files.add(dest.name)
        if sha in unusable:
            continue
        existing = active_map.get(key)
        if existing and existing.get("sha256") == sha and dest.is_file():
            continue
        try:
            if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
                try:
                    with urllib.request.urlopen(offer["download"], timeout=600) as response:
                        blob = response.read()
                    if hashlib.sha256(blob).hexdigest() != sha:
                        raise ConnectionError(f"{key} sha256 mismatch")
                    tmp.write_bytes(blob)
                    tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
        except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as error:
            print(f"Failed to fetch checkpoint {key}, will retry later: {error}", flush=True)
            continue
        entry = {k: offer[k] for k in ("run_id", "title", "arm", "seed", "milestone", "sha256")} | {
            "file": rel_file,
            "evals": offer_evals(offer, evals),
            "entered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        try:
            check(entry)
        except Exception as error:
            unusable.add(sha)
            dest.unlink(missing_ok=True)
            print(f"Cannot use {rel_file}: {error!r}", flush=True)
            continue
        active_map[key] = entry
        newly_added.append(entry)

    # Remove superseded checkpoints from active_map once no active job references them.
    for key in list(active_map.keys()):
        if key not in advertised_keys and key not in in_use_keys:
            active_map.pop(key, None)

    now_ts = time.time()
    for path in ckpt_dir.glob("*.pt.zst"):
        if path.name in keep_files:
            continue
        # Grace window prevents pruning a checkpoint file actively used by a sibling GPU process.
        try:
            if now_ts - path.stat().st_mtime < 3600:
                continue
        except OSError:
            continue
        path.unlink(missing_ok=True)
    return newly_added


@contextmanager
def open_pair(open_player, pair: tuple[str, str], *, engine_pool: EnginePool | None = None):
    if engine_pool is not None and pair[0] in engine_pool and pair[1] in engine_pool:
        with engine_pool.pair(pair[0], pair[1]) as (a, b):
            yield a, b
        return
    with open_player(pair[0]) as a, open_player(pair[1]) as b:
        yield a, b


def play_leased_group(
    open_player,
    pair: tuple[str, str],
    opening_id: int,
    opening: list[str],
    sides: list[tuple[str, str]],
    *,
    engine_pool: EnginePool | None = None,
) -> tuple[list[dict], Exception | None]:
    """Play 1 or 2 leased colors of `(pair, opening_id)` reusing a single opened pair of players."""
    game, out = XiangqiGame(max_moves=0), []
    try:
        with open_pair(open_player, pair, engine_pool=engine_pool) as (a, b):
            by_name = {pair[0]: a, pair[1]: b}
            for red_name, black_name in sides:
                result = play_game(game, by_name[red_name], by_name[black_name], opening)
                out.append({
                    "red": red_name,
                    "black": black_name,
                    "opening": opening_id,
                    **result,
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
    except Exception as error:
        return out, error
    return out, None


def group_leases(leases: list[dict]) -> list[tuple[tuple[str, str], int, list[tuple[str, str]], list[str]]]:
    """Combine leased games for the same `(unordered_pair, opening)` so engines open once per pair."""
    grouped: dict[tuple[tuple[str, str], int], tuple[list[tuple[str, str]], list[str]]] = {}
    for item in leases:
        first, second, opening_id = str(item["first"]), str(item["second"]), int(item["opening"])
        pair = (first, second) if first < second else (second, first)
        sides, ids = grouped.setdefault((pair, opening_id), ([], []))
        sides.append((first, second))
        ids.append(str(item["lease_id"]))
    return [(pair, opening_id, sides, ids) for (pair, opening_id), (sides, ids) in grouped.items()]


def save_json(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    temp.replace(path)


def read_records(log: Path) -> list[dict]:
    """Read finished games and drop a last line that was cut off when the runner stopped."""
    if not log.exists():
        return []
    lines = log.read_text().split("\n")
    if lines.pop():
        log.write_text("".join(f"{line}\n" for line in lines))
    return unique([json.loads(line) for line in lines])


def play_pair(
    open_player, pair, opening_id, opening, *, engine_pool: EnginePool | None = None
) -> tuple[list[dict], Exception | None]:
    """Play one opening with both colours. A failed engine ends the pair but keeps the game that finished."""
    game, out = XiangqiGame(max_moves=0), []
    try:
        with open_pair(open_player, pair, engine_pool=engine_pool) as (a, b):
            for red, black, names in ((a, b, pair), (b, a, pair[::-1])):
                result = play_game(game, red, black, opening)
                out.append({"red": names[0], "black": names[1], "opening": opening_id, **result,
                            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    except Exception as error:
        return out, error
    return out, None


def show(ids, records) -> None:
    played = tally(records)
    theta, cov = fit(ids, played)
    for i in np.argsort(-theta):
        n = sum(c for p, (_, c) in played.items() if ids[i] in p)
        ms = [r[f"{s}_ms"] for r in records for s in ("red", "black") if r[s] == ids[i]]
        print(f"{ids[i]:34s} {ELO * theta[i]:8.0f} ±{2 * ELO * math.sqrt(max(0, cov[i, i])):5.0f}  n={n:4d}  {np.mean(ms) if ms else 0:8.1f} ms")


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].replace("(R)", "").replace("(TM)", "").split("@")[0].replace("CPU", "").split())
    return platform.processor() or platform.machine() or "unknown"


def run_distributed(
    hub: Hub,
    cache_dir: Path,
    *,
    specs: dict[str, EngineSpec],
    engine_players: list[dict],
    openings: list[list[str]],
    conditions: dict,
    evals: list[int],
    cpu_workers: int,
    gpu_workers: int,
    open_player: Callable[[str], object],
    check_checkpoint: Callable[[dict], None],
    active_ckpts: dict[str, dict],
    max_games: int = 10**9,
    gpu_engine_workers: int = 1,
    engine_pool: EnginePool | None = None,
    stop_event: threading.Event | None = None,
    idle_poll_seconds: float = IDLE_POLL_SECONDS,
    renew_seconds: float = RENEW_SECONDS,
    exit_on_watchdog: bool = True,
    max_lease_batch: int = 4,
    lease_ttl_sec: int = 1800,
    idle_fill: bool = False,
) -> int:
    """Stateless distributed ladder loop driven by Hub leases and a per-node crash-safe pending queue."""
    if not (1 <= max_lease_batch <= 16):
        raise ValueError(f"max_lease_batch must be 1..16 (got {max_lease_batch})")
    if not (60 <= lease_ttl_sec <= 14400):
        raise ValueError(f"lease_ttl_sec must be 60..14400 (got {lease_ttl_sec})")
    stop = stop_event or threading.Event()
    cache_dir.mkdir(parents=True, exist_ok=True)
    node_slug = _safe_node_slug(hub.node_id)
    queue = PendingUploadQueue(
        cache_dir / f"pending_upload_{node_slug}.jsonl",
        dead_letter_path=cache_dir / f"dead_letter_{node_slug}.jsonl",
    )
    gpu_engine_workers = max(0, int(gpu_engine_workers))
    is_gpu_eng = lambda pid: pid in specs and specs[pid].device == "gpu"
    is_cpu_eng = lambda pid: pid in specs and specs[pid].device == "cpu"
    uses_gpu_eng = lambda pair: is_gpu_eng(pair[0]) or is_gpu_eng(pair[1])
    is_cpu_only_pair = lambda pair: is_cpu_eng(pair[0]) and is_cpu_eng(pair[1])

    cpu_engine_names = sorted({
        p["engine"]
        for p in engine_players
        if p["id"] in specs and specs[p["id"]].device == "cpu"
    })
    gpu_engine_names = sorted({
        p["engine"]
        for p in engine_players
        if p["id"] in specs and specs[p["id"]].device == "gpu"
    })
    has_cpu_engines = cpu_workers > 0 and bool(cpu_engine_names)
    has_gpu_engines = gpu_engine_workers > 0 and bool(gpu_engine_names)

    def select_lease_engines(*, allow_net: bool, cpu_room: int, gpu_eng_room: int) -> list[str]:
        out: list[str] = []
        if allow_net:
            if cpu_workers > 0:
                out.extend(cpu_engine_names)
            if gpu_eng_room > 0:
                out.extend(gpu_engine_names)
        else:
            if cpu_room > 0:
                out.extend(cpu_engine_names)
            if gpu_eng_room > 0:
                out.extend(gpu_engine_names)
        return out

    registered_ids: set[str] = set()
    finished_games = 0
    started_games = 0
    failed_in_a_row = 0
    net_failed_in_a_row = 0
    next_renew = time.monotonic() + renew_seconds
    next_ckpt_poll = 0.0
    next_lease_after = 0.0
    jobs: dict = {}
    held_lease_ids: set[str] = set()
    queued_cpu: deque[tuple[tuple[str, str], int, list[tuple[str, str]], list[str]]] = deque()
    queued_gpu_engine: deque[tuple[tuple[str, str], int, list[tuple[str, str]], list[str]]] = deque()

    def all_known_players() -> list[dict]:
        return engine_players + checkpoint_players(list(active_ckpts.values()))

    def active_ckpt_keys() -> set[str]:
        keys: set[str] = set()
        for meta in jobs.values():
            for pid in meta[0]:
                if pid not in specs:
                    keys.add(checkpoint_key(pid))
        for pair, *_ in queued_gpu_engine:
            for pid in pair:
                if pid not in specs:
                    keys.add(checkpoint_key(pid))
        return keys

    def sync_offers(offers: list[dict]) -> None:
        if gpu_workers <= 0 or not offers:
            return
        sync_distributed_checkpoints(
            cache_dir,
            offers,
            evals,
            check_checkpoint,
            active_ckpts,
            hub.unusable,
            in_use_keys=active_ckpt_keys(),
        )

    def pending_player_defs() -> list[dict]:
        return [p for p in all_known_players() if p["id"] not in registered_ids]

    def mark_registered(defs: list[dict]) -> None:
        for p in defs:
            registered_ids.add(p["id"])

    def ready_player_ids() -> set[str]:
        base = {
            pid
            for pid, spec in specs.items()
            if (spec.device == "cpu" and cpu_workers > 0)
            or (spec.device == "gpu" and gpu_engine_workers > 0)
        }
        return base | {p["id"] for p in checkpoint_players(list(active_ckpts.values()))}

    def try_flush() -> None:
        if not queue.records:
            return
        try:
            queue.flush(hub, all_known_players(), conditions)
        except HubHTTPError as error:
            if error.is_auth_error:
                raise
            print(f"Pending upload flush failed, will retry: {error}", flush=True)
        except (OSError, ValueError) as error:
            print(f"Pending upload flush failed, will retry: {error}", flush=True)

    def renew_active_leases() -> None:
        active_ids = sorted(held_lease_ids)
        if not active_ids:
            return
        for i in range(0, len(active_ids), 32):
            try:
                hub.renew_leases(active_ids[i : i + 32], lease_ttl_sec=lease_ttl_sec)
            except HubHTTPError as error:
                if error.is_auth_error:
                    raise
                print(f"Lease renew failed: {error}", flush=True)
            except (OSError, ValueError) as error:
                print(f"Lease renew failed: {error}", flush=True)

    def try_release(ids: list[str]) -> None:
        if not ids:
            return
        try:
            hub.release_leases(ids)
            held_lease_ids.difference_update(ids)
        except (HubHTTPError, OSError, ValueError) as error:
            print(f"Lease release failed: {error}", flush=True)

    def release_completed_group(sides: list[tuple[str, str]], lease_ids: list[str], finished: list[dict]) -> None:
        if not finished:
            return
        played = {(str(r["red"]), str(r["black"])) for r in finished}
        for side, lid in zip(sides, lease_ids):
            if side in played:
                held_lease_ids.discard(lid)

    def slot_counts() -> tuple[int, int, int, int]:
        active_pairs = [meta[0] for meta in jobs.values()]
        active_gpu_eng = sum(1 for p in active_pairs if uses_gpu_eng(p))
        active_cpu_only = sum(1 for p in active_pairs if is_cpu_only_pair(p))
        active_gpu = len(active_pairs) - active_cpu_only
        active_mixed = sum(
            1 for p in active_pairs if (not is_cpu_only_pair(p)) and (is_cpu_eng(p[0]) or is_cpu_eng(p[1]))
        )
        cpu_budget = max(1, cpu_workers - active_mixed // 2) if cpu_workers > 0 else 0
        return active_gpu, active_gpu_eng, active_cpu_only, cpu_budget

    # Flush any unconfirmed games left over from a prior crash before leasing new work.
    try_flush()

    max_pool_workers = max(1, cpu_workers + max(gpu_workers, gpu_engine_workers if has_gpu_engines else 0))
    pool = ThreadPoolExecutor(max_pool_workers)
    fast_abort = False
    try:
        while True:
            now = time.monotonic()

            if jobs and now >= next_renew:
                renew_active_leases()
                next_renew = time.monotonic() + renew_seconds

            if not stop.is_set() and gpu_workers > 0 and now >= next_ckpt_poll:
                try:
                    reply = hub.call(f"checkpoints/{GAME}")
                    hub.archived = set(reply.get("archived", []))
                    sync_offers(reply.get("checkpoints", []))
                except HubHTTPError as error:
                    if error.is_auth_error:
                        fast_abort = True
                        raise
                    print(f"Checkpoint poll failed: {error}", flush=True)
                except (OSError, ValueError) as error:
                    print(f"Checkpoint poll failed: {error}", flush=True)
                next_ckpt_poll = time.monotonic() + max(SYNC_SECONDS, 300)

            # Drain any locally queued CPU-only and GPU-engine leased games up to current capacity.
            while queued_cpu and not stop.is_set():
                _, _, active_cpu_only, cpu_budget = slot_counts()
                if active_cpu_only >= cpu_budget:
                    break
                q_pair, q_opening, q_sides, q_lids = queued_cpu.popleft()
                fut = pool.submit(
                    play_leased_group, open_player, q_pair, q_opening, openings[q_opening], q_sides, engine_pool=engine_pool
                )
                jobs[fut] = (q_pair, q_opening, q_sides, q_lids)
            while queued_gpu_engine and not stop.is_set():
                _, active_gpu_eng, _, _ = slot_counts()
                if active_gpu_eng >= gpu_engine_workers:
                    break
                q_pair, q_opening, q_sides, q_lids = queued_gpu_engine.popleft()
                fut = pool.submit(
                    play_leased_group, open_player, q_pair, q_opening, openings[q_opening], q_sides, engine_pool=engine_pool
                )
                jobs[fut] = (q_pair, q_opening, q_sides, q_lids)

            if not stop.is_set() and started_games < max_games and time.monotonic() >= next_lease_after:
                leased_any = False
                attempted_lease = False
                for allow_net in (True, False):
                    if stop.is_set() or started_games >= max_games:
                        break
                    active_gpu, active_gpu_eng, active_cpu_only, cpu_budget = slot_counts()
                    remaining = max_games - started_games
                    cpu_room = max(0, cpu_budget - active_cpu_only - len(queued_cpu)) if has_cpu_engines else 0
                    gpu_eng_room = (
                        max(0, gpu_engine_workers - active_gpu_eng - len(queued_gpu_engine))
                        if has_gpu_engines
                        else 0
                    )
                    lease_engines = select_lease_engines(
                        allow_net=allow_net,
                        cpu_room=cpu_room,
                        gpu_eng_room=gpu_eng_room,
                    )
                    if allow_net:
                        queued_net = sum(
                            1 for g_pair, *_ in queued_gpu_engine if g_pair[0] not in specs or g_pair[1] not in specs
                        )
                        net_in_flight = active_gpu + queued_net
                        if gpu_workers <= 0 or not active_ckpts or net_in_flight >= gpu_workers or not lease_engines:
                            continue
                        want_count = min(max_lease_batch, gpu_workers - net_in_flight, max(1, (remaining + 1) // 2))
                    else:
                        ext_room = cpu_room + gpu_eng_room
                        if ext_room <= 0 or not lease_engines:
                            continue
                        want_count = min(max_lease_batch, ext_room, max(1, (remaining + 1) // 2))

                    attempted_lease = True
                    defs = pending_player_defs()
                    try:
                        reply = hub.lease(
                            count=want_count,
                            max_openings=len(openings),
                            available_engines=lease_engines,
                            allow_networks=allow_net,
                            evals=sorted({e for c in active_ckpts.values() for e in c["evals"]}) if allow_net else None,
                            players=defs or None,
                            lease_ttl_sec=lease_ttl_sec,
                            idle_fill=idle_fill,
                        )
                    except HubHTTPError as error:
                        if error.is_auth_error:
                            fast_abort = True
                            raise
                        print(f"Hub lease failed, backing off: {error}", flush=True)
                        next_lease_after = time.monotonic() + min(30.0, max(5.0, idle_poll_seconds))
                        break
                    except (OSError, ValueError) as error:
                        print(f"Hub lease failed, backing off: {error}", flush=True)
                        next_lease_after = time.monotonic() + min(30.0, max(5.0, idle_poll_seconds))
                        break
                    mark_registered(defs)
                    hub.archived = set(reply.get("archived", []))
                    sync_offers(reply.get("checkpoints", []))
                    ready_ids = ready_player_ids()
                    groups = group_leases(reply.get("leases", []))
                    rejected_ids: list[str] = []
                    for pair, opening_id, sides, lease_ids in groups:
                        remaining = max_games - started_games
                        if remaining <= 0:
                            rejected_ids.extend(lease_ids)
                            continue
                        if opening_id < 0 or opening_id >= len(openings):
                            print(f"Skipping out-of-range leased opening {opening_id}", flush=True)
                            rejected_ids.extend(lease_ids)
                            continue
                        if pair[0] not in ready_ids or pair[1] not in ready_ids:
                            print(f"Skipping leased pair {pair} (player unavailable locally)", flush=True)
                            rejected_ids.extend(lease_ids)
                            continue
                        _, cur_gpu_eng, cur_cpu, cur_budget = slot_counts()
                        if uses_gpu_eng(pair) and cur_gpu_eng + len(queued_gpu_engine) >= gpu_engine_workers:
                            rejected_ids.extend(lease_ids)
                            continue
                        if len(sides) > remaining:
                            rejected_ids.extend(lease_ids[remaining:])
                            sides = sides[:remaining]
                            lease_ids = lease_ids[:remaining]
                        held_lease_ids.update(lease_ids)
                        leased_any = True
                        started_games += len(sides)
                        if uses_gpu_eng(pair) and cur_gpu_eng >= gpu_engine_workers:
                            queued_gpu_engine.append((pair, opening_id, sides, lease_ids))
                        elif is_cpu_only_pair(pair) and cur_cpu >= cur_budget:
                            queued_cpu.append((pair, opening_id, sides, lease_ids))
                        else:
                            fut = pool.submit(
                                play_leased_group,
                                open_player,
                                pair,
                                opening_id,
                                openings[opening_id],
                                sides,
                                engine_pool=engine_pool,
                            )
                            jobs[fut] = (pair, opening_id, sides, lease_ids)
                    if rejected_ids:
                        try_release(rejected_ids)

                if not leased_any and not jobs and not queued_cpu and not queued_gpu_engine:
                    if idle_poll_seconds <= 0:
                        break
                    backoff = idle_poll_seconds if attempted_lease else min(idle_poll_seconds, 15.0)
                    next_lease_after = time.monotonic() + backoff

            if not jobs:
                try_flush()
                if stop.is_set() or started_games >= max_games:
                    break
                if idle_poll_seconds <= 0:
                    break
                wait_for = max(0.5, min(idle_poll_seconds, next_lease_after - time.monotonic()))
                stop.wait(wait_for)
                continue

            done = wait(jobs, timeout=min(30.0, max(0.1, renew_seconds)), return_when=FIRST_COMPLETED).done
            if not done:
                continue

            batch_finished: list[dict] = []
            for job in done:
                pair, opening_id, sides, _lease_ids = jobs.pop(job)
                finished, error = job.result()
                release_completed_group(sides, _lease_ids, finished)
                for record in finished:
                    batch_finished.append(record)
                    finished_games += 1
                    print(
                        f"{record['red']} - {record['black']} {record['red_score']:g} {record['end']} "
                        f"{len(record['moves'])} plies {record['red_ms']:g}/{record['black_ms']:g} ms",
                        flush=True,
                    )
                failed_in_a_row = failed_in_a_row + 1 if error else 0
                is_net_pair = pair[0] not in specs or pair[1] not in specs
                if is_net_pair:
                    net_failed_in_a_row = net_failed_in_a_row + 1 if error else 0
                if error:
                    print(f"{pair[0]} - {pair[1]} opening {opening_id} failed: {error!r}", flush=True)
                if failed_in_a_row >= 3 * max_pool_workers or (gpu_workers > 0 and net_failed_in_a_row >= 3 * gpu_workers):
                    print("Every recent game failed; exiting so that a supervisor can restart the runner", flush=True)
                    queue.append(batch_finished)
                    try_flush()
                    if exit_on_watchdog:
                        os._exit(1)
                    fast_abort = True
                    raise RuntimeError("watchdog triggered")

            if batch_finished:
                queue.append(batch_finished)
                try_flush()
    finally:
        pool.shutdown(wait=not fast_abort, cancel_futures=fast_abort)
        stranded: list[dict] = []
        for job in list(jobs.keys()):
            _, _, sides, _lease_ids = jobs.pop(job)
            if job.done():
                try:
                    finished, _ = job.result()
                    release_completed_group(sides, _lease_ids, finished)
                    stranded.extend(finished)
                except Exception:
                    pass
        if stranded:
            queue.append(stranded)
        try:
            try_flush()
        except Exception as flush_err:
            print(f"Final pending upload flush failed: {flush_err}", flush=True)
        try_release(sorted(held_lease_ids))

    return finished_games


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", type=Path, default=REPO / "data" / "public_ladder_xiangqi.json")
    parser.add_argument("--root", type=Path, default=None, help="optional local directory holding engine builds (auto-fetches packs when omitted)")
    parser.add_argument("--engine-packs-manifest", type=Path, default=REPO / "data" / "xiangqi_engine_packs.json")
    parser.add_argument("--engines-cache", type=Path, default=None, help="cache directory for downloaded engine packs (default: ~/.cache/tengen/engines)")
    parser.add_argument("--engine-mirror", action="append", default=[], help="override mirror URL(s) for engine pack downloads")
    parser.add_argument("--only-engines", type=str, default=None, help="comma-separated engine ids to load (default: all available)")
    parser.add_argument("--no-download-engines", action="store_true", help="refuse downloading missing engine packs")
    parser.add_argument("--out", type=Path, default=None, help="directory for checkpoints and cache (default: ~/.cache/tengen/ladder/xiangqi)")
    parser.add_argument("--worker-config", type=Path, help="worker.json of a node that may evaluate; enables Hub sync")
    parser.add_argument("--distributed", action="store_true", help="stateless Hub-leased mode (no local games.jsonl state machine)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--gpu-workers", type=int, default=8, help="concurrent games involving checkpoints to fill GPU batches")
    parser.add_argument("--gpu-engine-workers", type=int, default=1, help="concurrent games using GPU-backed external engines (0 disables)")
    parser.add_argument("--nn-threads", type=int, default=None, help="CUDA inference worker streams (default: 2 on SM>=7.0, 1 on Pascal)")
    parser.add_argument("--eval-cache", type=int, default=200_000, help="cached NN evaluations per checkpoint (0 disables)")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto", help="checkpoint inference precision")
    parser.add_argument("--symmetry-cache", action="store_true", help="canonicalize horizontal-mirror positions before NN evaluation (opt-in)")
    parser.add_argument("--no-cuda-graphs", action="store_true", help="disable CUDA graph capture for checkpoint inference")
    parser.add_argument("--evals", type=int, nargs="+", default=[64], help="evaluations per move for our checkpoints")
    parser.add_argument("--games", type=int, default=10**9, help="stop after this many new games")
    parser.add_argument("--max-lease-batch", type=int, default=4, help="max game pairs per distributed lease call (1..16)")
    parser.add_argument("--lease-ttl-sec", type=int, default=1800, help="distributed ladder lease TTL in seconds (60..14400)")
    parser.add_argument("--idle-fill", action="store_true", help="mark leases as opportunistic idle fill and exit immediately when empty")
    parser.add_argument("--show", action="store_true", help="print the current ratings and exit")
    args = parser.parse_args()

    out_dir = (args.out or default_ladder_cache_dir(GAME)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.distributed and args.worker_config is None:
        parser.error("--distributed requires --worker-config")
    log, entries = out_dir / "games.jsonl", out_dir / "checkpoints.json"
    records = [] if args.distributed else read_records(log)
    checkpoints = [] if args.distributed else (json.loads(entries.read_text()) if entries.exists() else [])
    if args.show:
        # --show 只读取本地记录，绝不触发引擎下载，并纳入历史记录中出现过的所有选手 ID。
        _, all_engine_players = load_engines(args.engines, args.root or Path("."))
        all_ids = {p["id"] for p in all_engine_players + checkpoint_players(checkpoints)}
        all_ids.update(r[side] for r in records for side in ("red", "black"))
        return show(sorted(all_ids), records)

    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    engine_filter = (
        {s.strip() for s in args.only_engines.split(",") if s.strip()}
        if args.only_engines
        else None
    )
    if args.root is not None:
        homes, skipped_engines = resolve_engine_homes(
            args.engines, root=args.root, engine_ids=engine_filter, has_cuda=cuda_available
        )
        if skipped_engines:
            print(f"Skipping unavailable or optional engines: {', '.join(skipped_engines)}", flush=True)
        specs, engine_players = load_engines(args.engines, homes=homes, allow_system_node=False)
    else:
        homes, skipped_engines = resolve_engine_homes(
            args.engines,
            manifest_path=args.engine_packs_manifest,
            cache_dir=args.engines_cache or default_engines_cache_dir(),
            engine_ids=engine_filter,
            mirrors=args.engine_mirror or None,
            allow_download=not args.no_download_engines,
            has_cuda=cuda_available,
        )
        if skipped_engines:
            print(f"Skipping engines unavailable on this platform: {', '.join(skipped_engines)}", flush=True)
        specs, engine_players = load_engines(args.engines, homes=homes)

    engine_pool = EnginePool(specs)

    hub = Hub(args.worker_config) if args.worker_config else None
    _, openings = load_xq_eval_openings(LADDER_OPENINGS)
    conditions = {
        "cpu": cpu_name(),
        "gpu": None,
        "threads": 1,
        "hash_mb": 64,
        "openings": len(openings),
        "precision": args.precision,
        "symmetry_cache": bool(args.symmetry_cache),
    }
    if cuda_available and args.gpu_engine_workers > 0 and any(s.device == "gpu" for s in specs.values()):
        try:
            import torch

            conditions["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass

    shared_executor = None

    def ensure_executor():
        nonlocal shared_executor
        if shared_executor is None:
            import torch

            from minimax_flow.ladder_network import GpuBatchExecutor

            device = torch.device("cuda")
            conditions["gpu"] = torch.cuda.get_device_name(device)
            shared_executor = GpuBatchExecutor(
                device,
                max_batch=128,
                use_cuda_graphs=not args.no_cuda_graphs,
                precision=args.precision,
                num_workers=args.nn_threads,
            )
        return shared_executor

    active_ckpts: dict[str, dict] = {}

    def load_checkpoint(key: str):
        from minimax_flow.ladder_network import NetworkServer

        entry = active_ckpts[key] if args.distributed else next(c for c in checkpoints if f"{c['run_id']}:r{c['milestone']}" == key)
        executor = ensure_executor()
        return NetworkServer(
            out_dir / entry["file"],
            arm=entry["arm"],
            seed=entry["seed"],
            evals=entry["evals"][0],
            device=executor.device,
            max_batch=128,
            executor=executor,
            cache_size=args.eval_cache,
            use_cuda_graphs=not args.no_cuda_graphs,
            symmetry_cache=bool(args.symmetry_cache),
            precision=args.precision,
            ckpt_id=key,
        )

    def check_checkpoint(entry: dict) -> None:
        from minimax_flow.ladder_network import validate_checkpoint

        validate_checkpoint(out_dir / entry["file"], arm=entry["arm"], seed=entry["seed"])

    networks = None

    def open_player(name: str):
        return engine_pool.player(name) if name in engine_pool else networks.player(name)

    def sync() -> None:
        # Results do not wait for a checkpoint download, and a bad checkpoint does not hold back results.
        for step in (
            lambda: hub.upload(out_dir, list(records), engine_players + checkpoint_players(checkpoints), conditions),
            lambda: hub.admit_checkpoints(out_dir, checkpoints, args.evals, check_checkpoint),
        ):
            try:
                step()
            except (OSError, ValueError) as error:
                print(f"Hub sync failed, retrying in {SYNC_SECONDS}s: {error}", flush=True)

    gpu_workers = max(0, int(args.gpu_workers)) if (checkpoints or hub) else 0
    gpu_engine_workers = max(0, int(args.gpu_engine_workers)) if cuda_available else 0
    if args.distributed and gpu_workers > 0:
        if not cuda_available:
            gpu_workers = 0
        else:
            import torch

            conditions["gpu"] = torch.cuda.get_device_name(torch.device("cuda"))
    elif cuda_available:
        try:
            import torch

            conditions["gpu"] = torch.cuda.get_device_name(torch.device("cuda"))
        except Exception:
            pass

    if args.workers <= 0 and gpu_workers <= 0 and (gpu_engine_workers <= 0 or not any(s.device == "gpu" for s in specs.values())):
        parser.error("at least one of --workers, --gpu-workers, or active GPU external engines must be positive")
    if checkpoints or (hub and gpu_workers > 0) or (hub and not args.distributed):
        from minimax_flow.ladder_network import NetworkPool

        networks = NetworkPool(load_checkpoint, key_of=checkpoint_key, evals_of=checkpoint_evals)

    if args.distributed:
        assert hub is not None
        stop_event = threading.Event()

        def _handle_stop(signum, _frame):
            if stop_event.is_set():
                print(f"Received second signal {signum}; forcing immediate exit.", flush=True)
                os._exit(128 + signum)
            print(f"Received signal {signum}; draining active games before exit...", flush=True)
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_stop)
            except (OSError, ValueError):
                pass
        try:
            run_distributed(
                hub,
                out_dir,
                specs=specs,
                engine_players=engine_players,
                openings=openings,
                conditions=conditions,
                evals=args.evals,
                cpu_workers=args.workers,
                gpu_workers=gpu_workers,
                gpu_engine_workers=gpu_engine_workers,
                engine_pool=engine_pool,
                max_games=args.games,
                open_player=open_player,
                check_checkpoint=check_checkpoint,
                active_ckpts=active_ckpts,
                stop_event=stop_event,
                idle_poll_seconds=0.0 if args.idle_fill else IDLE_POLL_SECONDS,
                max_lease_batch=args.max_lease_batch,
                lease_ttl_sec=args.lease_ttl_sec,
                idle_fill=bool(args.idle_fill),
            )
        finally:
            engine_pool.close()
            if networks is not None:
                networks.close()
            if shared_executor is not None:
                shared_executor.close()
        return
    pending: dict[tuple[str, str], set[int]] = {}
    failures: Counter[tuple[str, str]] = Counter()
    started, next_sync, failed_in_a_row, net_failed_in_a_row = 0, 0.0, 0, 0
    has_gpu_engines = gpu_engine_workers > 0 and any(s.device == "gpu" for s in specs.values())
    max_pool_workers = max(1, args.workers + max(gpu_workers, gpu_engine_workers if has_gpu_engines else 0))
    try:
        with ThreadPoolExecutor(max_pool_workers) as pool, ThreadPoolExecutor(1) as background, log.open("a") as sink:
            jobs, syncing = {}, None
            while True:
                if hub and time.monotonic() >= next_sync and (syncing is None or syncing.done()):
                    syncing = background.submit(sync)
                    next_sync = time.monotonic() + SYNC_SECONDS
                ids = sorted(p["id"] for p in engine_players + checkpoint_players(checkpoints))
                while started < args.games:
                    played = tally(records)
                    blocked = {p for p, n in failures.items() if n >= MAX_FAILURES}
                    pair = next_scheduled_pair(
                        ids,
                        played,
                        {p: 2 * len(o) for p, o in pending.items()},
                        2 * len(openings),
                        blocked=blocked,
                        resting=retired(checkpoints, hub.archived if hub else ()),
                        engine_ids=specs,
                        active_pairs=[p for p, _ in jobs.values()],
                        cpu_workers=args.workers,
                        gpu_workers=gpu_workers,
                        gpu_engine_workers=gpu_engine_workers,
                    )
                    if pair is None:
                        break
                    opening_id = next_opening(records, pair, pending.setdefault(pair, set()), len(openings))
                    pending[pair].add(opening_id)
                    started += 2
                    jobs[
                        pool.submit(
                            play_pair,
                            open_player,
                            pair,
                            opening_id,
                            openings[opening_id],
                            engine_pool=engine_pool,
                        )
                    ] = (pair, opening_id)
                if not jobs:
                    if hub is None or started >= args.games:
                        break
                    time.sleep(SYNC_SECONDS)
                    continue
                for job in wait(jobs, timeout=SYNC_SECONDS, return_when=FIRST_COMPLETED).done:
                    pair, opening_id = jobs.pop(job)
                    pending[pair].discard(opening_id)
                    seen = {(r["red"], r["black"]) for r in records if r["opening"] == opening_id}
                    finished, error = job.result()
                    for record in finished:
                        if (record["red"], record["black"]) in seen:
                            continue
                        records.append(record)
                        sink.write(json.dumps(record, separators=(",", ":")) + "\n")
                        print(f"{record['red']} - {record['black']} {record['red_score']:g} {record['end']} "
                              f"{len(record['moves'])} plies {record['red_ms']:g}/{record['black_ms']:g} ms", flush=True)
                    sink.flush()
                    failures[pair] = failures[pair] + 1 if error else 0
                    failed_in_a_row = failed_in_a_row + 1 if error else 0
                    is_net_pair = pair[0] not in specs or pair[1] not in specs
                    if is_net_pair:
                        net_failed_in_a_row = net_failed_in_a_row + 1 if error else 0
                    if error:
                        print(f"{pair[0]} - {pair[1]} opening {opening_id} failed: {error!r}", flush=True)
                    if failed_in_a_row >= 3 * max_pool_workers or (gpu_workers > 0 and net_failed_in_a_row >= 3 * gpu_workers):
                        print("Every recent game failed; exiting so that a supervisor can restart the runner", flush=True)
                        os._exit(1)  # a stuck engine or GPU call would keep a normal exit waiting
            if hub:
                if syncing:
                    syncing.result()
                hub.upload(out_dir, records, engine_players + checkpoint_players(checkpoints), conditions)
    finally:
        engine_pool.close()
        if networks is not None:
            networks.close()
        if shared_executor is not None:
            shared_executor.close()


if __name__ == "__main__":
    main()
