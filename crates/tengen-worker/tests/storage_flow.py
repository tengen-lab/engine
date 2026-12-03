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
        assert set(request["roles"]) == {"learner", "actor", "evaluator"}
        self.server.inventory = request["live_sessions"]
        self.server.sequence += 1
        return dict(
            lease=dict(
                lease_id=f"job{self.server.sequence}",
                run_id="run",
                expires_at=(
                    datetime.now(timezone.utc) + timedelta(seconds=6 if node in ("renew", "cancel", "cancel-execute") else 600)
                ).isoformat(),
                heartbeat_interval_sec=120,
                payload=task,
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
        store.counts[(node, self.path.split("/")[-1])] += 1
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
                    can_learn=True, can_evaluate=True,
                    allowed_roles=["actor", "learner", "evaluator"],
                )
            )
        elif self.path.endswith("/lease"):
            if node == "cancel-execute" and store.counts[node, "lease"] == 2:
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
            key = "/objects/" + data["sha256"]
            store.declarations[key] = data
            self.send_json(
                dict(url=store.url + key, headers={"Content-Length": str(data["size_bytes"])}, expires_in=60)
            )
        elif self.path.endswith("/complete"):
            task_id = self.path.split("/")[-2]
            times = data["timings"]
            assert times["total"] > 0 and times["deliver_retries"]["count"] >= 0
            phases = ["download","decompress","load_model","compile","run","train","self_check","publish","compress","upload_grant","upload"]
            used = sum(times[k] or 0 for k in phases) + sum(x or 0 for x in times["verify"].values())
            assert used <= 1.05 * times["total"], (used,times)
            if store.counts[node,"complete"] == 1: assert times["wait_before"] is None

            if node == "fail-conflict" and store.counts[node, "complete"] == 1:
                self.send_json({"error": "invalid_completion"}, 400)
                return
            if node == "conflict" and store.counts[node, "complete"] == 1:
                store.done[node].put({"obsolete": True})
                self.send_json({"error": "artifact_registration_changed"}, 409)
                return
            if node == "cancel" and store.counts[node, "complete"] == 1:
                store.completing.set()
                # Release the completion only after the worker has processed the heartbeat response.
                deadline = time.monotonic() + 15
                log = store.base / node / "worker.log"
                while "Heartbeat ended during delivery" not in log.read_text():
                    assert time.monotonic() < deadline, "heartbeat interrupted completion"
                    time.sleep(0.01)
            if node == "renew" and store.counts[node, "complete"] == 1:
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
            if task_id in store.applied:
                assert store.applied[task_id] == data["report"]
                if task_id in store.lost_ack:
                    store.lost_ack.remove(task_id)
                    store.done[node].put(data["report"])
                    store.repeated += 1
                self.send_json(dict(ok=True, next=None))
                return
            store.applied[task_id] = data["report"]
            store.done[node].put(data["report"])
            nxt = self.grant_task(node, data["next"]) if data["next"] is not None else None
            if nxt is None and data["next"] is not None:
                store.jobs[node].put(None)
            self.send_json(dict(ok=True, quarantined_shards=[], next=nxt))
        elif self.path.endswith("/fail"):
            if node == "fail-conflict":
                self.send_json({"error": "lease_not_active"}, 409)
                store.done[node].put({"obsolete": True})
                return
            store.failed.append(self.path.split("/")[-2])
            if self.path.split("/")[-2] != "not-started":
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
        size = int(self.headers["Content-Length"])
        body = self.rfile.read(size)
        h = self.server.declarations[self.path]
        assert h["size_bytes"] == size and h["sha256"] == hashlib.sha256(body).hexdigest()
        self.server.objects[self.path] = body
        self.server.puts.append(h.copy())
        self.send_json(dict(ok=True))

    def do_GET(self):
        self.server.gets.append(self.path)
        b = self.server.objects[self.path]
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def main():
    binary = str(Path(sys.argv[1]).resolve())
    mode = sys.argv[2] if len(sys.argv) > 2 else "rust-rollout"
    driver = {"connections": "rust-rollout", "auto": "pytorch"}.get(mode, mode)
    with tempfile.TemporaryDirectory() as td, ThreadingHTTPServer(("127.0.0.1", 0), Hub) as hub, ExitStack() as clients:
        hub.url = f"http://127.0.0.1:{hub.server_port}"
        hub.objects, hub.declarations, hub.puts, hub.gets = {}, {}, [], []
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
            samples_per_round=512, reuse=4, sample_credit=0,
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

        def command(payload, node):
            root = base / node
            root.mkdir(exist_ok=True)
            if node not in procs:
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
                    os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", RUST_LOG="info", OMP_NUM_THREADS="1", TOKIO_WORKER_THREADS="2"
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
                    ],
                    cwd=REPO,
                    env=env,
                    stdout=logs[node],
                    stderr=subprocess.STDOUT,
                )
                clients.callback(stop_client, procs[node])
            hub.jobs[node].put(dict(run=run.copy(), config_overrides=overrides, **payload))
            try:
                report = hub.done[node].get(timeout=90)
            except queue.Empty:
                raise AssertionError((root / "worker.log").read_text()[-3000:])
            assert "error" not in report, (report, (root / "worker.log").read_text()[-3000:])
            return report

        def artifact(kind):
            declared = next(p for p in reversed(hub.puts) if p["kind"] == kind)
            key = "/objects/" + declared["sha256"]
            return dict(
                url=hub.url + key,
                sha256=declared["sha256"],
                size_bytes=declared["size_bytes"],
                filename=kind + ".zst",
            )

        def learn(r, prev, node="a", remote=None, shards=None, models=None):
            run["current_round"] = r - 1
            return command(
                dict(
                    kind="learn_round",
                    from_round=r - 1,
                    target_round=r,
                    shards=shards or [],
                    verify_models=models or [],
                    is_milestone=r % 8 == 0,
                    upload_resume=r == 1 or r % 8 == 0 or r % 16 == 0,
                    session_id=prev,
                    resume_download=remote,
                ),
                node,
            )

        last = None
        if mode == "connections":
            learn(1, None)
            task = dict(
                kind="self_play_batch", model_round=1, target_evals=64, model_download=artifact("actor_model")
            )
            config = base / "a" / "config.json"
            alias = base / "same-config.json"
            alias.symlink_to(config)
            competing = subprocess.run(
                [binary, "--config", str(alias), "join", "--driver", "rust-rollout", "--once"],
                capture_output=True, text=True, timeout=5,
            )
            assert competing.returncode != 0 and "Another tengen process is using config" in competing.stderr
            assert hub.counts["a", "register"] == 1 and hub.counts["a", "lease"] == 1
            for _ in range(50):
                result = command(task, "actor50")
                assert result["evals_spent"] > 64 and result["model_rounds"] == [1], result
            counts = {k: v for (node, k), v in hub.counts.items() if node == "actor50"}
            assert counts == dict(register=1, lease=1, uploads=50, complete=50), counts
            print(f"[connected actor] Hub requests={sum(counts.values())} {counts}; object PUT=50 GET=1")
            start = time.monotonic()
            hub.faults = ["drop", "drop", 503, 429, "lost_ack"]
            uploads_before = len(hub.puts)
            command(task, "net")
            assert len(hub.puts) == uploads_before + 1 and hub.repeated == 1 and not hub.failed
            assert time.monotonic() - hub.responses[-1][1] >= 2
            print(
                f"[delivery retry] two disconnects, 503, 429 and lost ack; one contribution and one upload; elapsed={time.monotonic() - start:.2f}s"
            )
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
        elif driver == "rust-rollout":
            uploaded = {}
            for r in range(1, 41):
                report = learn(r, last)
                if r > 1:
                    assert hub.inventory == [dict(run_id="run", session_id=last, round=r - 1, epoch=0)], (
                        r,
                        hub.inventory,
                    )
                last = report["session_id"]
                if r == 1 or r % 8 == 0:
                    uploaded[r] = artifact("resume")
                    assert len(uploaded[r]["sha256"]) == 64
            assert not hub.gets
            counts = Counter(x["kind"] for x in hub.puts)
            assert counts == {"actor_model": 40, "resume": 6}, counts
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
            weights = artifact("actor_model")
            play = command(
                dict(kind="self_play_batch", model_round=1, target_evals=240, model_download=weights), "a"
            )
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
