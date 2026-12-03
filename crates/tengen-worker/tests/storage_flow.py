"""Wire-level client acceptance with a loopback Hub and an in-memory object store."""

import hashlib
import json
import os
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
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

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        store = self.server
        if self.path.endswith("/register"):
            assert data["capabilities"]["client_version"] == int((REPO / "hub_client_version").read_text())
            self.send_json(
                dict(
                    node_id="n",
                    owner_user_id="u",
                    owner_name="test",
                    approval_status="approved",
                    can_learn=True,
                    allowed_roles=["actor", "learner", "evaluator"],
                )
            )
        elif self.path.endswith("/lease"):
            node = self.headers["Authorization"].split()[-1]
            task = store.jobs[node].get(timeout=90)
            if task is None:
                self.send_json({"error": "client_outdated", "min_client_version": 99}, 426)
                return
            store.inventory = data["live_sessions"]
            self.send_json(
                dict(
                    lease=dict(
                        lease_id="job",
                        run_id="run",
                        expires_at="2099-01-01T00:00:00Z",
                        heartbeat_interval_sec=120,
                        payload=task,
                    ),
                    retry_after_sec=15,
                    reason=None,
                )
            )
        elif self.path.endswith("/uploads"):
            key = "/objects/" + data["sha256"]
            store.declarations[key] = data
            self.send_json(
                dict(url=store.url + key, headers={"Content-Length": str(data["size_bytes"])}, expires_in=60)
            )
        elif self.path.endswith("/complete"):
            store.done.put(data["report"])
            self.send_json(dict(ok=True, quarantined_shards=[]))
        elif self.path.endswith("/fail"):
            store.done.put({"error": data["error"]})
            self.send_json(dict(ok=True))
        elif self.path.endswith("/heartbeat"):
            self.send_json(dict(ok=True, cancel=False))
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
    driver = sys.argv[2] if len(sys.argv) > 2 else "rust-rollout"
    with tempfile.TemporaryDirectory() as td, ThreadingHTTPServer(("127.0.0.1", 0), Hub) as hub:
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
            evals_per_round=320,
            evals_per_shard=160,
            shards_per_round=2,
            milestone_interval=8,
            max_model_lag_rounds=4,
            max_pending_shards=8,
            total_evals=0,
            total_games=0,
            total_rows=0,
            epoch=0,
        )
        overrides = dict(n_parallel_sp=2, n_evals_full=4, train_steps_per_round=2)

        procs = {}
        logs = {}
        hub.jobs = {}
        hub.done = queue.Queue()

        def command(payload, node):
            root = base / node
            root.mkdir(exist_ok=True)
            if node not in procs:
                hub.jobs[node] = queue.Queue()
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
                    os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", RUST_LOG="info", OMP_NUM_THREADS="1"
                )
                logs[node] = (root / "worker.log").open("w+")
                procs[node] = subprocess.Popen(
                    [
                        binary,
                        "--config",
                        str(config),
                        "--python",
                        sys.executable,
                        "join",
                        "--driver",
                        driver,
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
            hub.jobs[node].put(dict(run=run.copy(), config_overrides=overrides, **payload))
            try:
                report = hub.done.get(timeout=90)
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
                    upload_resume=r == 1 or r % 8 == 0 or r % 16 == 0,
                    session_id=prev,
                    resume_download=remote,
                ),
                node,
            )

        last = None
        if driver == "rust-rollout":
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
            logs[node].close()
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
