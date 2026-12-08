"""Wire-level client acceptance with a loopback Hub and an in-memory object store."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import signal
import socket
import time
import queue
from urllib.parse import parse_qs, urlsplit

REPO = Path(__file__).resolve().parents[3]


class Hub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def grant_task(self, node, request):
        task = self.server.jobs[node].get(timeout=90)
        if task is None:
            return None
        if isinstance(task, tuple) and task[0] == "idle":
            return dict(lease=None, retry_after_sec=task[1], reason="waiting_for_work")
        assert set(request["roles"]) == {"learner", "actor", "evaluator"}
        with self.server.lock:
            self.server.inventory = request["live_sessions"]
            self.server.sequence += 1
            lease_id = f"job{self.server.sequence}"
            self.server.lease_payloads[lease_id] = task
            self.server.lease_nodes[lease_id] = node
            self.server.resume_commit_events.setdefault(lease_id, threading.Event())
            if task.get("test_tag"):
                self.server.tag_to_lease[task["test_tag"]] = lease_id
        payload = {k: v for k, v in task.items() if k != "test_tag"}
        return dict(
            lease=dict(
                lease_id=lease_id,
                run_id=payload["run"]["id"],
                expires_at=(
                    datetime.now(timezone.utc)
                    + timedelta(seconds=6 if node in ("renew", "cancel", "cancel-execute") else 600)
                ).isoformat(),
                heartbeat_interval_sec=120,
                payload=payload,
            ),
            retry_after_sec=15,
            reason=None,
        )

    def drop_connection(self):
        self.connection.shutdown(socket.SHUT_RDWR)
        self.connection.close()
        self.close_connection = True

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        store = self.server
        node = self.headers["Authorization"].split()[-1]
        endpoint = self.path.split("/")[-1]
        with store.lock:
            store.counts[(node, endpoint)] += 1
            endpoint_count = store.counts[(node, endpoint)]
        if self.path.endswith("/register"):
            caps = data["capabilities"]
            assert caps["client_version"] == int((REPO / "hub_client_version").read_text())
            assert caps.get("gpu_name") is None and caps.get("gpu_vram_mb") is None
            self.send_json(
                dict(
                    node_id="n",
                    owner_user_id="u",
                    owner_name="test",
                    approval_status="approved",
                    can_learn=True,
                    can_evaluate=True,
                    allowed_roles=["actor", "learner", "evaluator"],
                )
            )
        elif self.path.endswith("/lease"):
            with store.lock:
                store.lease_snapshots.setdefault(node, []).append(
                    (list(data.get("live_sessions", [])), set(store.committed_resumes.keys()))
                )
                store.lease_departing.setdefault(node, []).append(bool(data.get("departing")))
            if node == "cancel-execute" and endpoint_count == 2:
                store.cancel_sent.wait()
                store.done[node].put({"cancelled": True})
            result = self.grant_task(node, data)
            if result is None:
                self.send_json({"error": "client_outdated", "min_client_version": 99}, 426)
            else:
                self.send_json(result)
        elif self.path.endswith("/uploads"):
            if node == "cancel-execute":
                store.executing.set()
                store.cancel_sent.wait()
                self.drop_connection()
                return
            task_id = self.path.split("/")[-2]
            with store.lock:
                lease_payload = store.lease_payloads.get(task_id)
                is_completed = task_id in store.applied
                upload_conflict = (
                    task_id in store.resume_upload_conflicts
                    or (lease_payload and lease_payload.get("test_tag") in store.resume_upload_conflicts)
                )
            if data["kind"] == "resume" and lease_payload and lease_payload.get("kind") == "learn_round":
                assert is_completed, f"deferred resume /uploads arrived before /complete for {task_id}"
                assert lease_payload.get("upload_resume") is True
                if upload_conflict:
                    with store.lock:
                        store.resume_conflicts_seen.append(task_id)
                    self.send_json({"error": "lease_not_active"}, 409)
                    return
            key = "/objects/" + data["sha256"]
            with store.lock:
                store.declarations[key] = data
                store.declared.append(dict(data, lease_id=task_id))
                if data["kind"] == "resume":
                    store.resume_uploads[task_id] = dict(data, lease_id=task_id)
            put_url = f"{store.url}{key}?lease={task_id}&kind={data['kind']}"
            self.send_json(
                dict(url=put_url, headers={"Content-Length": str(data["size_bytes"])}, expires_in=60)
            )
        elif self.path.endswith("/resume"):
            task_id = self.path.split("/")[-2]
            assert data == {"node_id": "n"}, data
            with store.lock:
                assert task_id in store.applied, f"POST /resume before /complete for {task_id}"
                declared = store.resume_uploads.get(task_id)
                assert declared is not None, f"POST /resume without uploaded resume for {task_id}"
                if store.applied[task_id].get("actor_model") == "deferred":
                    assert task_id in store.published, f"POST /resume before /publish for {task_id}"
                assert ("/objects/" + declared["sha256"]) in store.objects
                lease_payload = store.lease_payloads.get(task_id, {})
                tag = lease_payload.get("test_tag")
                if store.resume_commit_faults.get(task_id) or (tag and store.resume_commit_faults.get(tag)):
                    fault_key = task_id if store.resume_commit_faults.get(task_id) else tag
                    code = store.resume_commit_faults[fault_key].pop(0)
                    fault = code
                else:
                    fault = None
                commit_conflict = (
                    task_id in store.resume_commit_conflicts
                    or (tag and tag in store.resume_commit_conflicts)
                )
            if fault is not None:
                self.send_response(fault)
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if commit_conflict:
                with store.lock:
                    store.resume_conflicts_seen.append(task_id)
                self.send_json({"error": "stale_resume_round"}, 409)
                return
            with store.lock:
                store.committed_resumes[task_id] = declared.copy()
                store.committed_resume_order.append(task_id)
                ev = store.resume_commit_events.setdefault(task_id, threading.Event())
            ev.set()
            self.send_json(dict(ok=True))
        elif self.path.endswith("/complete"):
            task_id = self.path.split("/")[-2]
            times = data["timings"]
            assert times["total"] > 0 and times["deliver_retries"]["count"] >= 0
            phases = [
                "download",
                "decompress",
                "load_model",
                "compile",
                "run",
                "train",
                "self_check",
                "publish",
                "compress",
                "upload_grant",
                "upload",
            ]
            used = sum(times[k] or 0 for k in phases) + sum(x or 0 for x in times["verify"].values())
            assert used <= 1.05 * times["total"], (used, times)
            if endpoint_count == 1:
                assert times["wait_before"] is None

            if node == "complete-abort":
                store.complete_503_entered.set()
                self.send_response(503)
                self.send_header("Retry-After", "60")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if node == "fail-conflict" and endpoint_count == 1:
                self.send_json({"error": "invalid_completion"}, 400)
                return
            if node == "conflict" and endpoint_count == 1:
                store.done[node].put({"obsolete": True})
                self.send_json({"error": "artifact_registration_changed"}, 409)
                return
            if node == "cancel" and endpoint_count == 1:
                store.completing.set()
                # Release the completion only after the worker has processed the heartbeat response.
                deadline = time.monotonic() + 15
                log = store.base / node / "worker.log"
                while "Heartbeat ended during delivery" not in log.read_text():
                    assert time.monotonic() < deadline, "heartbeat interrupted completion"
                    time.sleep(0.01)
            if node == "renew" and endpoint_count == 1:
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.send_header("Retry-After", "8")
                self.end_headers()
                return
            if store.faults and node == "net":
                action = store.faults.pop(0)
                if action == "drop":
                    self.drop_connection()
                    return
                if action in (429, 503):
                    store.responses.append((action, time.monotonic()))
                    self.send_response(action)
                    self.send_header("Retry-After", "2")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if action == "lost_ack":
                    with store.lock:
                        store.applied[task_id] = data["report"]
                        store.lost_ack.add(task_id)
                    self.drop_connection()
                    return
                if action == "stop_next":
                    assert data["next"] is not None
                    store.processes[node].send_signal(signal.SIGINT)
                    time.sleep(0.12)
                    self.send_json(
                        dict(
                            ok=True,
                            quarantined_shards=[],
                            next=dict(
                                lease=dict(
                                    lease_id="not-started",
                                    run_id="run",
                                    expires_at="2099-01-01T00:00:00Z",
                                    heartbeat_interval_sec=120,
                                    payload=store.after_shutdown,
                                ),
                                retry_after_sec=120,
                                reason=None,
                            ),
                        )
                    )
                    store.done[node].put(data["report"])
                    return
            if data["report"]["kind"] == "learn_done" and task_id not in store.applied:
                with store.lock:
                    pending = store.unpublished.get(node)
                    assert pending is None, f"{task_id} completed before {pending} was published"
                    if data["report"].get("actor_model") == "deferred":
                        store.unpublished[node] = task_id
            with store.lock:
                already_applied = task_id in store.applied
                if already_applied:
                    assert store.applied[task_id] == data["report"]
                    if task_id in store.lost_ack:
                        store.lost_ack.remove(task_id)
                        store.done[node].put(data["report"])
                        store.repeated += 1
                    send_duplicate = True
                else:
                    store.applied[task_id] = data["report"]
                    store.last_completed_lease[node] = task_id
                    send_duplicate = False
            if send_duplicate:
                self.send_json(dict(ok=True, next=None))
                return
            store.done[node].put(data["report"])
            nxt = self.grant_task(node, data["next"]) if data["next"] is not None else None
            if nxt is None and data["next"] is not None:
                store.jobs[node].put(None)
            self.send_json(dict(ok=True, quarantined_shards=[], next=nxt))
        elif self.path.endswith("/publish"):
            task_id = self.path.split("/")[-2]
            with store.lock:
                assert store.applied[task_id].get("actor_model") == "deferred", task_id
                assert any(p["lease_id"] == task_id and p["kind"] == "actor_model" for p in store.puts), task_id
                assert set(data["timings"]) == {"upload", "upload_regrant", "background"}, data
                if store.unpublished.get(node) == task_id:
                    store.unpublished[node] = None
                store.published.add(task_id)
            self.send_json(dict(ok=True))
        elif self.path.endswith("/fail"):
            if node == "fail-conflict":
                self.send_json({"error": "lease_not_active"}, 409)
                store.done[node].put({"obsolete": True})
                return
            lease_id = self.path.split("/")[-2]
            with store.lock:
                store.failed.append(lease_id)
            if lease_id != "not-started":
                store.done[node].put({"error": data["error"]})
            self.send_json(dict(ok=True))
        elif self.path.endswith("/heartbeat"):
            if node == "cancel":
                assert store.completing.wait(12)
            if node == "cancel-execute":
                store.executing.wait()
            self.send_json(
                dict(
                    ok=True,
                    cancel=node in ("cancel", "cancel-execute"),
                    expires_at=(datetime.now(timezone.utc) + timedelta(seconds=600)).isoformat(),
                )
            )
            if node == "cancel-execute":
                store.cancel_sent.set()
        else:
            self.send_error(404)

    def do_PUT(self):
        parsed = urlsplit(self.path)
        key = parsed.path
        qs = parse_qs(parsed.query)
        lease_id = qs.get("lease", [None])[0]
        kind = qs.get("kind", [None])[0]
        size = int(self.headers["Content-Length"])
        body = self.rfile.read(size)
        store = self.server
        gate = None
        if kind == "resume":
            with store.lock:
                store.active_resume_puts += 1
                store.max_concurrent_resume_puts = max(
                    store.max_concurrent_resume_puts, store.active_resume_puts
                )
                lease_payload = store.lease_payloads.get(lease_id, {})
                tag = lease_payload.get("test_tag")
                gate = store.put_gates.get(lease_id) or (store.put_gates.get(tag) if tag else None)
        try:
            if gate is not None:
                entered, release = gate
                entered.set()
                assert release.wait(timeout=30), f"PUT gate timed out for {lease_id}"
            with store.lock:
                h = store.declarations[key]
                assert h["size_bytes"] == size and h["sha256"] == hashlib.sha256(body).hexdigest()
                store.objects[key] = body
                store.puts.append(dict(h, lease_id=lease_id))
        finally:
            if kind == "resume":
                with store.lock:
                    store.active_resume_puts -= 1
        self.send_json(dict(ok=True))

    def do_GET(self):
        parsed = urlsplit(self.path)
        key = parsed.path
        store = self.server
        # A deferred actor model is served once it is published, as by the Hub.
        deadline = time.monotonic() + 10
        while key not in store.objects and time.monotonic() < deadline:
            time.sleep(0.02)
        with store.lock:
            store.gets.append(key)
            store.active_gets += 1
            store.max_concurrent_gets = max(store.max_concurrent_gets, store.active_gets)
            delay = store.get_delays.get(key, 0.0)
            b = store.objects[key]
        try:
            if delay > 0:
                time.sleep(delay)
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        finally:
            with store.lock:
                store.active_gets -= 1


def main():
    binary = str(Path(sys.argv[1]).resolve())
    mode = sys.argv[2] if len(sys.argv) > 2 else "rust-rollout"
    driver = {
        "connections": "rust-rollout",
        "connections-actor": "rust-rollout",
        "connections-retry": "rust-rollout",
        "connections-renew": "rust-rollout",
        "connections-cancel": "rust-rollout",
        "deferred-resume": "rust-rollout",
        "resume-supersede": "rust-rollout",
        "concurrent-shards": "rust-rollout",
        "auto": "pytorch",
    }.get(mode, mode)
    with tempfile.TemporaryDirectory() as td, ThreadingHTTPServer(("127.0.0.1", 0), Hub) as hub, ExitStack() as clients:
        hub.url = f"http://127.0.0.1:{hub.server_port}"
        hub.lock = threading.Lock()
        hub.objects, hub.declarations, hub.puts, hub.gets = {}, {}, [], []
        hub.declared, hub.unpublished, hub.published = [], {}, set()
        hub.lease_payloads, hub.lease_nodes, hub.tag_to_lease = {}, {}, {}
        hub.last_completed_lease = {}
        hub.resume_uploads, hub.committed_resumes, hub.committed_resume_order = {}, {}, []
        hub.resume_commit_events = {}
        hub.resume_upload_conflicts, hub.resume_commit_conflicts = set(), set()
        hub.resume_commit_faults = {}
        hub.resume_conflicts_seen = []
        hub.lease_snapshots = {}
        hub.lease_departing = {}
        hub.complete_503_entered = threading.Event()
        hub.put_gates = {}
        hub.active_resume_puts, hub.max_concurrent_resume_puts = 0, 0
        hub.get_delays = {}
        hub.active_gets, hub.max_concurrent_gets = 0, 0
        thread = threading.Thread(target=hub.serve_forever, daemon=True)
        thread.start()
        base = Path(td)
        run = dict(
            id="run",
            title="test",
            game="othello4" if driver == "pytorch" else "othello8",
            arm="mini",
            seed=22,
            status="active",
            current_round=0,
            target_rounds=40,
            samples_per_round=512,
            reuse=4,
            sample_credit=0,
            milestone_interval=8,
            max_model_lag_rounds=4,
            total_evals=0,
            total_games=0,
            total_rows=0,
            epoch=0,
        )
        overrides = dict(n_parallel_sp=2, n_evals_full=4)

        procs = {}
        logs = {}
        hub.jobs = {}
        hub.base = base
        hub.completing, hub.executing, hub.cancel_sent = (threading.Event() for _ in range(3))
        hub.done = {}
        hub.lost_ack = set()
        hub.faults, hub.failed, hub.responses = [], [], []
        hub.applied, hub.counts, hub.sequence, hub.repeated = {}, Counter(), 0, 0
        hub.processes = procs

        def stop_client(proc):
            if proc.poll() is None:
                proc.kill()
            proc.wait()

        def spawn_worker(node, extra_args=()):
            root = base / node
            root.mkdir(exist_ok=True)
            hub.jobs[node] = queue.Queue()
            hub.done[node] = queue.Queue()
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    dict(
                        hub_url=hub.url,
                        api_token=node,
                        node_name=node,
                        machine_fingerprint=node,
                        node_id=None,
                        cache_dir=str(root / "cache"),
                        work_dir=str(root / "work"),
                    )
                )
            )
            env = dict(
                os.environ,
                NO_PROXY="127.0.0.1",
                no_proxy="127.0.0.1",
                RUST_LOG="info",
                OMP_NUM_THREADS="1",
                TOKIO_WORKER_THREADS="2",
            )
            logs[node] = clients.enter_context((root / "worker.log").open("w+"))
            procs[node] = subprocess.Popen(
                [
                    binary,
                    "--config",
                    str(config),
                    "--python",
                    sys.executable,
                    "join",
                    "--driver",
                    "auto" if mode == "auto" else driver,
                    "--device",
                    "cpu",
                    "--engine-dir",
                    str(REPO),
                    *extra_args,
                ],
                cwd=REPO,
                env=env,
                stdout=logs[node],
                stderr=subprocess.STDOUT,
            )
            clients.callback(stop_client, procs[node])
            return procs[node]

        def command(payload, node):
            root = base / node
            if node not in procs:
                spawn_worker(node)
            hub.jobs[node].put(dict(run=run.copy(), config_overrides=overrides, **payload))
            try:
                report = hub.done[node].get(timeout=90)
            except queue.Empty:
                raise AssertionError((root / "worker.log").read_text()[-3000:])
            assert "error" not in report, (report, (root / "worker.log").read_text()[-3000:])
            return report

        def artifact(kind):
            with hub.lock:
                # A learning round's actor model is uploaded after /complete; the declaration names it at once.
                declared = next(p for p in reversed(hub.declared if kind == "actor_model" else hub.puts) if p["kind"] == kind)
            key = "/objects/" + declared["sha256"]
            return dict(
                url=hub.url + key,
                sha256=declared["sha256"],
                size_bytes=declared["size_bytes"],
                filename=kind + ".zst",
            )

        def wait_resume_committed(lease_id, timeout=30):
            with hub.lock:
                ev = hub.resume_commit_events.setdefault(lease_id, threading.Event())
            assert ev.wait(timeout=timeout), f"timed out waiting for POST /resume of {lease_id}"
            with hub.lock:
                declared = hub.committed_resumes[lease_id]
            key = "/objects/" + declared["sha256"]
            return dict(
                url=hub.url + key,
                sha256=declared["sha256"],
                size_bytes=declared["size_bytes"],
                filename="resume.zst",
            )

        def pending_resume_files(node):
            d = base / node / "work" / "pending_resumes"
            if not d.exists():
                return []
            return sorted(p.name for p in d.iterdir())

        def wait_pending_resumes_empty(node, timeout=10):
            deadline = time.monotonic() + timeout
            while pending_resume_files(node):
                assert time.monotonic() < deadline, (
                    f"pending_resumes not empty for {node}: {pending_resume_files(node)}"
                )
                time.sleep(0.02)

        idle_nodes = set()

        def learn(
            r,
            prev,
            node="a",
            remote=None,
            shards=None,
            models=None,
            upload_resume=None,
            test_tag=None,
            release_session=False,
        ):
            run["current_round"] = r - 1
            if upload_resume is None:
                upload_resume = r == 1 or r % 8 == 0 or r % 16 == 0
            payload = dict(
                kind="learn_round",
                from_round=r - 1,
                target_round=r,
                shards=shards or [],
                verify_models=models or [],
                is_milestone=r % 8 == 0,
                upload_resume=upload_resume,
                release_session=release_session,
                session_id=prev,
                resume_download=remote,
            )
            if test_tag is not None:
                payload["test_tag"] = test_tag
            return command(payload, node)

        last = None
        if mode in ("connections", "connections-actor", "connections-retry", "connections-renew", "connections-cancel"):
            learn(1, None)
            hub.jobs["a"].put(("idle", 60))
            idle_nodes.add("a")
            wait_resume_committed(hub.last_completed_lease["a"])
            task = dict(
                kind="self_play_batch", model_round=1, target_evals=64, model_download=artifact("actor_model")
            )
            if mode in ("connections", "connections-actor"):
                config = base / "a" / "config.json"
                alias = base / "same-config.json"
                alias.symlink_to(config)
                competing = subprocess.run(
                    [binary, "--config", str(alias), "join", "--driver", "rust-rollout", "--once"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                assert competing.returncode != 0 and "Another tengen process is using config" in competing.stderr
                assert hub.counts["a", "register"] == 1 and hub.counts["a", "lease"] == 1
                for _ in range(50):
                    result = command(task, "actor50")
                    assert result["evals_spent"] > 64 and result["model_rounds"] == [1], result
                counts = {k: v for (node, k), v in hub.counts.items() if node == "actor50"}
                assert counts == dict(register=1, lease=1, uploads=50, complete=50), counts
                print(f"[connected actor] Hub requests={sum(counts.values())} {counts}; object PUT=50 GET=1")
            if mode in ("connections", "connections-retry"):
                start = time.monotonic()
                hub.faults = ["drop", "drop", 503, 429, "lost_ack"]
                uploads_before = len(hub.puts)
                command(task, "net")
                assert len(hub.puts) == uploads_before + 1 and hub.repeated == 1 and not hub.failed
                assert time.monotonic() - hub.responses[-1][1] >= 2
                print(
                    f"[delivery retry] two disconnects, 503, 429 and lost ack; one contribution and one upload; elapsed={time.monotonic() - start:.2f}s"
                )
                hub.faults = ["stop_next"]
                hub.after_shutdown = dict(**task, run=run.copy(), config_overrides=overrides)
                command(task, "net")
                procs["net"].wait(timeout=15)
                assert hub.failed == ["not-started"], hub.failed
                print("[shutdown] acquired next task explicitly failed exactly once")
                hub.jobs["net"].put(dict(**task, run=run.copy(), config_overrides=overrides))
                restarted = subprocess.run([*procs["net"].args, "--once"], capture_output=True, text=True, timeout=15)
                assert restarted.returncode == 0, restarted.stderr
                assert hub.done["net"].get(timeout=5)["kind"] == "self_play_done"
                print("[config lock] concurrent alias refused before registration; next process used released config")
            if mode in ("connections", "connections-renew"):
                assert learn(2, None, "conflict", remote=artifact("resume")) == {"obsolete": True}
                command(task, "conflict")
                assert hub.inventory == [] and hub.counts["conflict", "lease"] == 2
                print("[conflict] same process completed its next task after HTTP 409 with empty session inventory")
                assert command(task, "fail-conflict") == {"obsolete": True}
                command(task, "fail-conflict")
                assert hub.counts["fail-conflict", "fail"] == 1 and hub.counts["fail-conflict", "lease"] == 2
                command(task, "renew")
                assert hub.counts["renew", "heartbeat"] >= 1 and hub.counts["renew", "complete"] == 2, hub.counts
                print("[renewal] delivery succeeded after original expiry; heartbeat renewed during retry")
            if mode in ("connections", "connections-cancel"):
                first = learn(1, None, "cancel")
                following = learn(2, first["session_id"], "cancel")
                assert following["new_round"] == 2 and following["session_id"] == first["session_id"]
                assert hub.counts["cancel", "lease"] == 1 and hub.counts["cancel", "complete"] == 2
                assert hub.counts["cancel", "heartbeat"] >= 1 and hub.counts["cancel", "fail"] == 0
                print("[delivery] heartbeat cancelled before complete response; chained lease ran with the same learning session")
                cancelled = command(task, "cancel-execute")
                assert cancelled == {"cancelled": True}, cancelled
                assert hub.counts["cancel-execute", "complete"] == 0 and hub.counts["cancel-execute", "fail"] == 0
                print("[execution] heartbeat cancelled unfinished task")
        elif mode == "deferred-resume":
            # 1. Verify startup cleans stale pending_resumes leftovers.
            stale_dir = base / "async" / "work" / "pending_resumes"
            stale_dir.mkdir(parents=True, exist_ok=True)
            (stale_dir / "stale_leftover_r99.pt").write_bytes(b"stale")

            entered, release = threading.Event(), threading.Event()
            hub.put_gates["slow_r1"] = (entered, release)
            hub.resume_commit_faults["slow_r1"] = [503]

            r1 = learn(1, None, "async", upload_resume=True, test_tag="slow_r1")
            lease_r1 = hub.tag_to_lease["slow_r1"]
            # Dispatch r2 to complete the chained /complete response of r1 and start r2 immediately.
            r2 = learn(2, r1["session_id"], "async", upload_resume=False)
            assert r2["new_round"] == 2
            assert entered.wait(timeout=15), "background resume PUT never started"
            assert "stale_leftover_r99.pt" not in pending_resume_files("async")
            assert lease_r1 not in hub.committed_resumes

            # While r1 resume PUT is still blocked at the gate, r3 also completes immediately!
            r3 = learn(3, r2["session_id"], "async", upload_resume=False)
            assert r3["new_round"] == 3
            assert lease_r1 not in hub.committed_resumes

            # Release r3's chained /complete with an idle wait, then send 1st SIGINT while r1 PUT
            # is still blocked: worker must stay alive in the 30s graceful flush until gate releases.
            hub.jobs["async"].put(("idle", 60))
            deadline = time.monotonic() + 10
            while "目前没有适合这台机器的任务" not in (base / "async" / "worker.log").read_text():
                assert time.monotonic() < deadline, "worker did not enter idle wait after r3"
                time.sleep(0.02)
            procs["async"].send_signal(signal.SIGINT)
            deadline = time.monotonic() + 10
            while "Received Ctrl+C, shutting down cleanly..." not in (base / "async" / "worker.log").read_text():
                assert time.monotonic() < deadline, "worker did not receive 1st SIGINT"
                time.sleep(0.02)
            time.sleep(0.25)
            assert procs["async"].poll() is None, "worker exited before flushing pending resume"
            release.set()
            wait_resume_committed(lease_r1)
            assert procs["async"].poll() is None, "worker exited with unsaved r3 instead of entering departure handover"
            r4 = learn(4, r3["session_id"], "async", upload_resume=True, release_session=True, test_tag="handover_r4")
            assert r4["new_round"] == 4
            assert procs["async"].wait(timeout=15) == 0
            assert lease_r1 in hub.committed_resumes
            assert hub.tag_to_lease["handover_r4"] in hub.committed_resumes
            assert any(hub.lease_departing.get("async", [])), hub.lease_departing
            assert pending_resume_files("async") == [], pending_resume_files("async")

            # 2. Verify --once flushes pending resume upload before exiting 0.
            once_entered, once_release = threading.Event(), threading.Event()
            hub.put_gates["once_r1"] = (once_entered, once_release)
            once_proc = spawn_worker("once-flush", extra_args=("--once",))
            run["current_round"] = 0
            hub.jobs["once-flush"].put(
                dict(
                    run=run.copy(),
                    config_overrides=overrides,
                    kind="learn_round",
                    from_round=0,
                    target_round=1,
                    shards=[],
                    verify_models=[],
                    is_milestone=False,
                    upload_resume=True,
                    session_id=None,
                    resume_download=None,
                    test_tag="once_r1",
                )
            )
            once_report = hub.done["once-flush"].get(timeout=30)
            assert once_report["new_round"] == 1
            assert once_entered.wait(timeout=15)
            lease_once = hub.tag_to_lease["once_r1"]
            assert once_proc.poll() is None, "--once exited before pending resume upload flushed"
            assert lease_once not in hub.committed_resumes
            once_release.set()
            assert once_proc.wait(timeout=15) == 0
            assert lease_once in hub.committed_resumes
            assert pending_resume_files("once-flush") == [], pending_resume_files("once-flush")

            # 3. Verify 2nd SIGINT immediately aborts a stuck background upload and cleans .pt/.pt.zst.
            sig2_entered, sig2_release = threading.Event(), threading.Event()
            hub.put_gates["sig2_r1"] = (sig2_entered, sig2_release)
            learn(1, None, "sigint2", upload_resume=True, test_tag="sig2_r1")
            lease_sig2 = hub.tag_to_lease["sig2_r1"]
            hub.jobs["sigint2"].put(("idle", 60))
            assert sig2_entered.wait(timeout=15), "sigint2 resume PUT never started"
            deadline = time.monotonic() + 10
            while "目前没有适合这台机器的任务" not in (base / "sigint2" / "worker.log").read_text():
                assert time.monotonic() < deadline
                time.sleep(0.02)
            procs["sigint2"].send_signal(signal.SIGINT)
            deadline = time.monotonic() + 10
            while "Received Ctrl+C, shutting down cleanly..." not in (base / "sigint2" / "worker.log").read_text():
                assert time.monotonic() < deadline
                time.sleep(0.02)
            time.sleep(0.2)
            assert procs["sigint2"].poll() is None, "worker aborted before 2nd SIGINT"
            procs["sigint2"].send_signal(signal.SIGINT)
            try:
                assert procs["sigint2"].wait(timeout=5) == 0
                assert lease_sig2 not in hub.committed_resumes
                assert pending_resume_files("sigint2") == [], pending_resume_files("sigint2")
            finally:
                sig2_release.set()

            # 4. Verify fatal loop error (HTTP 426) aborts stuck uploads immediately without hanging.
            err_entered, err_release = threading.Event(), threading.Event()
            hub.put_gates["err_r1"] = (err_entered, err_release)
            er1 = learn(1, None, "err-abort", upload_resume=True, test_tag="err_r1")
            lease_err = hub.tag_to_lease["err_r1"]
            learn(2, er1["session_id"], "err-abort", upload_resume=False)
            assert err_entered.wait(timeout=15), "err-abort resume PUT never started"
            hub.jobs["err-abort"].put(None)
            try:
                rc = procs["err-abort"].wait(timeout=5)
                assert rc != 0, "expected non-zero exit on 426 error"
                assert lease_err not in hub.committed_resumes
                assert pending_resume_files("err-abort") == [], pending_resume_files("err-abort")
            finally:
                err_release.set()

            # 5. Verify dropped session flushes pending resume BEFORE polling /tasks/lease.
            drop_entered, drop_release = threading.Event(), threading.Event()
            hub.put_gates["drop_r1"] = (drop_entered, drop_release)
            dr1 = learn(1, None, "drop-flush", upload_resume=True, test_tag="drop_r1")
            lease_drop = hub.tag_to_lease["drop_r1"]
            # Chain round 2 onto round 1's /complete with a mismatched session_id so round 2 fails
            # and discards the live learning session while round 1's resume PUT is still gated.
            run["current_round"] = 1
            hub.jobs["drop-flush"].put(
                dict(
                    run=run.copy(),
                    config_overrides=overrides,
                    kind="learn_round",
                    from_round=1,
                    target_round=2,
                    shards=[],
                    verify_models=[],
                    is_milestone=False,
                    upload_resume=False,
                    session_id="mismatch-forces-failure",
                    resume_download=None,
                )
            )
            assert drop_entered.wait(timeout=15), "drop-flush resume PUT never started"
            dr2_fail = hub.done["drop-flush"].get(timeout=30)
            assert "error" in dr2_fail, dr2_fail
            # Queue an idle reply for the upcoming 2nd /tasks/lease poll.
            hub.jobs["drop-flush"].put(("idle", 60))
            time.sleep(0.25)
            with hub.lock:
                lease_polls_while_gated = hub.counts[("drop-flush", "lease")]
                committed_while_gated = lease_drop in hub.committed_resumes
            assert lease_polls_while_gated == 1, f"polled /tasks/lease before flushing dropped session: {lease_polls_while_gated}"
            assert not committed_while_gated
            drop_release.set()
            deadline = time.monotonic() + 15
            while True:
                with hub.lock:
                    snaps = list(hub.lease_snapshots.get("drop-flush", []))
                if len(snaps) >= 2:
                    break
                assert time.monotonic() < deadline, "worker never sent 2nd /tasks/lease after drop flush"
                time.sleep(0.02)
            live_at_poll, committed_at_poll = snaps[1]
            assert live_at_poll == [], f"expected empty live_sessions after failure, got {live_at_poll}"
            assert lease_drop in committed_at_poll, (
                f"expected {lease_drop} committed before /tasks/lease reported dropped session, got {committed_at_poll}"
            )
            deadline = time.monotonic() + 10
            while "目前没有适合这台机器的任务" not in (base / "drop-flush" / "worker.log").read_text():
                assert time.monotonic() < deadline
                time.sleep(0.02)
            procs["drop-flush"].send_signal(signal.SIGINT)
            assert procs["drop-flush"].wait(timeout=15) == 0
            assert pending_resume_files("drop-flush") == [], pending_resume_files("drop-flush")

            # 6. Verify 2nd SIGINT breaks a stuck 503 /complete retry loop promptly without hanging on /fail.
            spawn_worker("complete-abort")
            run["current_round"] = 0
            hub.jobs["complete-abort"].put(
                dict(
                    run=run.copy(),
                    config_overrides=overrides,
                    kind="learn_round",
                    from_round=0,
                    target_round=1,
                    shards=[],
                    verify_models=[],
                    is_milestone=False,
                    upload_resume=True,
                    session_id=None,
                    resume_download=None,
                )
            )
            assert hub.complete_503_entered.wait(timeout=15), "complete-abort never reached 503 /complete"
            procs["complete-abort"].send_signal(signal.SIGINT)
            deadline = time.monotonic() + 10
            while "Received Ctrl+C, shutting down cleanly..." not in (base / "complete-abort" / "worker.log").read_text():
                assert time.monotonic() < deadline
                time.sleep(0.02)
            time.sleep(0.2)
            assert procs["complete-abort"].poll() is None, "1st SIGINT should not abort /complete delivery"
            procs["complete-abort"].send_signal(signal.SIGINT)
            rc = procs["complete-abort"].wait(timeout=5)
            assert rc != 0, "expected non-zero exit when 2nd SIGINT aborts stuck /complete"
            assert hub.counts[("complete-abort", "fail")] == 0, hub.counts
            assert pending_resume_files("complete-abort") == [], pending_resume_files("complete-abort")

            print(
                "[deferred-resume] non-blocking learn_done, drop-session pre-lease flush, 1st/2nd SIGINT flush+abort, stuck /complete abort, error abort, --once flush and cleanup passed"
            )
        elif mode == "resume-supersede":
            entered, release = threading.Event(), threading.Event()
            hub.put_gates["sup_r1"] = (entered, release)

            r1 = learn(1, None, "sup", upload_resume=True, test_tag="sup_r1")
            lease_r1 = hub.tag_to_lease["sup_r1"]
            # r2 releases r1's chained /complete so r1 starts uploading and blocks on put_gate.
            r2 = learn(2, r1["session_id"], "sup", upload_resume=True, test_tag="sup_r2")
            lease_r2 = hub.tag_to_lease["sup_r2"]
            assert entered.wait(timeout=15), "r1 never entered PUT gate"

            # r3 releases r2's /complete (enqueuing r2); r4 releases r3's /complete (enqueuing r3 and superseding r2!).
            r3 = learn(3, r2["session_id"], "sup", upload_resume=True, test_tag="sup_r3")
            lease_r3 = hub.tag_to_lease["sup_r3"]
            r4 = learn(4, r3["session_id"], "sup", upload_resume=False)
            assert r4["new_round"] == 4

            deadline = time.monotonic() + 10
            while any(lease_r2 in name for name in pending_resume_files("sup")):
                assert time.monotonic() < deadline, f"superseded file for {lease_r2} was not deleted"
                time.sleep(0.02)

            release.set()
            wait_resume_committed(lease_r1)
            wait_resume_committed(lease_r3)
            wait_pending_resumes_empty("sup")
            assert hub.max_concurrent_resume_puts == 1, hub.max_concurrent_resume_puts
            assert lease_r2 not in hub.resume_uploads
            assert lease_r2 not in hub.committed_resumes

            # Verify HTTP 409 on both /uploads and /resume is discarded without crashing the worker.
            hub.resume_upload_conflicts.add("conflict_upload_r5")
            hub.resume_commit_conflicts.add("conflict_commit_r6")
            r5 = learn(5, r4["session_id"], "sup", upload_resume=True, test_tag="conflict_upload_r5")
            r6 = learn(6, r5["session_id"], "sup", upload_resume=True, test_tag="conflict_commit_r6")
            r7 = learn(7, r6["session_id"], "sup", upload_resume=True, test_tag="ok_r7")
            # Release r7's chained /complete so r7 enters the background uploader.
            hub.jobs["sup"].put(("idle", 60))
            idle_nodes.add("sup")
            lease_r5 = hub.tag_to_lease["conflict_upload_r5"]
            lease_r6 = hub.tag_to_lease["conflict_commit_r6"]
            lease_r7 = hub.tag_to_lease["ok_r7"]
            wait_resume_committed(lease_r7)
            wait_pending_resumes_empty("sup")
            assert lease_r5 not in hub.committed_resumes
            assert lease_r6 not in hub.committed_resumes
            assert lease_r5 in hub.resume_conflicts_seen and lease_r6 in hub.resume_conflicts_seen
            assert procs["sup"].poll() is None
            print("[resume-supersede] single-lane superseding and HTTP 409 resilience passed")
        elif mode == "concurrent-shards":
            learn(1, None, "sp", upload_resume=False)
            weights = artifact("actor_model")
            valid_shards = []
            for i in range(5):
                play = command(
                    dict(
                        kind="self_play_batch",
                        model_round=1,
                        target_evals=64 + i * 16,
                        model_download=weights,
                    ),
                    "sp",
                )
                art = artifact("shard")
                # Serve each shard at a distinct path with reverse delays to verify concurrency and order.
                unique_path = f"/objects/shard_copy_{i}_{art['sha256']}"
                with hub.lock:
                    hub.objects[unique_path] = hub.objects["/objects/" + art["sha256"]]
                valid_shards.append((unique_path, art, play))

            bad_zstd = b"definitely-not-a-zstd-stream"
            bad_zstd_sha = hashlib.sha256(bad_zstd).hexdigest()
            bad_zstd_path = f"/objects/bad_zstd_{bad_zstd_sha}"
            with hub.lock:
                hub.objects[bad_zstd_path] = bad_zstd

            def mk_shard(shard_id, url_path, sha, size, play):
                return dict(
                    url=hub.url + url_path,
                    sha256=sha,
                    size_bytes=size,
                    model_round=1,
                    shard_id=shard_id,
                    actor_id="actor",
                    node_id="n",
                    producer_epoch=0,
                    target_evals=64,
                    model_rounds=play["model_rounds"],
                    check_level="normal",
                    evals_spent=play["evals_spent"],
                    games_count=play["games_count"],
                    rows_count=play["rows_count"],
                    signature_json=play["signature_json"],
                )

            p0, a0, pl0 = valid_shards[0]
            p1, a1, pl1 = valid_shards[1]
            p2, a2, pl2 = valid_shards[2]
            p3, a3, pl3 = valid_shards[3]
            p4, a4, pl4 = valid_shards[4]

            # 8 shards: 5 valid + 3 distinct corrupt kinds at indices 1, 4, 6.
            mixed_shards = [
                mk_shard("s0", p0, a0["sha256"], a0["size_bytes"], pl0),
                mk_shard("s1_bad_sha", p1, "f" * 64, a1["size_bytes"], pl1),
                mk_shard("s2", p1, a1["sha256"], a1["size_bytes"], pl1),
                mk_shard("s3", p2, a2["sha256"], a2["size_bytes"], pl2),
                mk_shard("s4_bad_zstd", bad_zstd_path, bad_zstd_sha, len(bad_zstd), pl2),
                mk_shard("s5", p3, a3["sha256"], a3["size_bytes"], pl3),
                mk_shard("s6_oversize", p4, a4["sha256"], 512 * 1024 * 1024, pl4),
                mk_shard("s7", p4, a4["sha256"], a4["size_bytes"], pl4),
            ]
            # Reverse delays so later shards finish before earlier shards.
            with hub.lock:
                hub.get_delays = {
                    p0: 0.25,
                    p1: 0.20,
                    p2: 0.15,
                    bad_zstd_path: 0.12,
                    p3: 0.08,
                    p4: 0.03,
                }
                hub.max_concurrent_gets = 0

            res = learn(1, None, "learner", shards=mixed_shards, upload_resume=False)
            assert 2 <= hub.max_concurrent_gets <= 6, f"unexpected shard GET concurrency: {hub.max_concurrent_gets}"
            verdicts = res["shard_verdicts"]
            assert [v["shard_id"] for v in verdicts] == [
                "s0",
                "s1_bad_sha",
                "s2",
                "s3",
                "s4_bad_zstd",
                "s5",
                "s6_oversize",
                "s7",
            ], verdicts
            for idx, v in enumerate(verdicts):
                if idx in (1, 4, 6):
                    assert v["outcome"] == "rejected" and v["reason_code"] == "corrupt", (idx, v)
                else:
                    assert v["outcome"] == "ingested" and v["reason_code"] is None, (idx, v)
            print(
                f"[concurrent-shards] 8 shards (5 valid, 3 corrupt) downloaded with peak concurrency={hub.max_concurrent_gets} in strict order"
            )
        elif driver == "rust-rollout":
            uploaded = {}
            pending_resume_round = None
            for r in range(1, 41):
                # Wait for the previous resume round (already released by subsequent chained rounds)
                # before dispatching the next upload_resume round so none are superseded in this 40-round test.
                if pending_resume_round is not None and (r == 1 or r % 8 == 0):
                    prev_r, prev_lease = pending_resume_round
                    uploaded[prev_r] = wait_resume_committed(prev_lease)
                    assert len(uploaded[prev_r]["sha256"]) == 64
                    pending_resume_round = None
                report = learn(r, last)
                if r > 1:
                    assert hub.inventory == [dict(run_id="run", session_id=last, round=r - 1, epoch=0)], (
                        r,
                        hub.inventory,
                    )
                last = report["session_id"]
                if r == 1 or r % 8 == 0:
                    pending_resume_round = (r, hub.last_completed_lease["a"])
            # Release round 40's chained /complete cleanly and wait for round 40 resume commit before SIGINT exit.
            hub.jobs["a"].put(("idle", 60))
            idle_nodes.add("a")
            if pending_resume_round is not None:
                prev_r, prev_lease = pending_resume_round
                uploaded[prev_r] = wait_resume_committed(prev_lease)
                assert len(uploaded[prev_r]["sha256"]) == 64
            procs["a"].send_signal(signal.SIGINT)
            assert procs["a"].wait(timeout=15) == 0
            assert not hub.gets
            counts = Counter(x["kind"] for x in hub.puts)
            assert counts == {"actor_model": 40, "resume": 6}, counts
            assert hub.counts["a", "resume"] == 6, hub.counts
            # Rounds 1-39 publish after /complete; round 40 of 40 ends the session and uploads before it.
            assert hub.counts["a", "publish"] == 39 and "a" not in hub.unpublished.values(), hub.counts
            assert pending_resume_files("a") == [], pending_resume_files("a")
            # A fresh process on another machine has no local copy of the rollback point.
            run["epoch"] = 1
            rollback = uploaded[32]
            next_report = learn(33, None, "b", rollback)
            assert next_report["new_round"] == 33 and len(hub.gets) == 1
            learn(34, next_report["session_id"], "b")
            assert len(hub.gets) == 1
            print(
                "40 rounds: actor_model=40 resume=6, same-node downloads=0; new node rollback from round 32 downloaded once"
            )
        else:
            first = learn(1, None)
            lease_r1 = hub.last_completed_lease["a"]
            weights = artifact("actor_model")
            play = command(
                dict(kind="self_play_batch", model_round=1, target_evals=240, model_download=weights), "a"
            )
            wait_resume_committed(lease_r1)
            shard = dict(
                artifact("shard"),
                model_round=1,
                shard_id="s",
                actor_id="actor",
                node_id="n",
                producer_epoch=0,
                target_evals=240,
                model_rounds=play["model_rounds"],
                check_level="normal",
                evals_spent=play["evals_spent"],
                games_count=play["games_count"],
                rows_count=play["rows_count"],
                signature_json=play["signature_json"],
            )
            model = dict(weights, round=1)
            corrupt = dict(shard, shard_id="corrupt", sha256="a" * 64)
            # The current learning session continues without a local checkpoint.
            result = learn(2, first["session_id"], shards=[shard, corrupt], models=[model])
            verdicts = {v["shard_id"]: v for v in result["shard_verdicts"]}
            assert verdicts["s"]["outcome"] == "ingested" and verdicts["corrupt"]["reason_code"] == "corrupt", (
                result
            )
            ev = command(
                dict(kind="eval_milestone", milestone=2, checkpoint_download=artifact("actor_model")), "a"
            )
            assert set(ev) == {"kind", "milestone", "wall_sec", "self_check_sec"}
            report = json.loads(hub.objects["/objects/" + artifact("report")["sha256"]])
            assert len(report["games"]) == report["games_played"] and len(report["sample_games"]) == 2
            print("PyTorch compressed actor, learner and evaluation flow passed")
        for node, proc in procs.items():
            if proc.poll() is None:
                if node in idle_nodes:
                    proc.send_signal(signal.SIGINT)
                else:
                    hub.jobs[node].put(None)
                proc.wait(timeout=15)
            if driver == "pytorch":
                for line in (base / node / "worker.log").read_text().splitlines():
                    if (
                        "Compressed artifact" in line
                        or "executor ready" in line
                        or "Executor task finished" in line
                    ):
                        print(line)
        hub.shutdown()
        thread.join()


if __name__ == "__main__":
    main()
