"""Loopback release mirror and Hub used by the clean-container acceptance test."""

from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
declared = {}
objects = {}
reports = []
# A learning round committed with a deferred actor model, until its /publish.
unpublished = set()
mirror_bytes = 0
first_lease = {}
run = dict(
    id="clean",
    title="clean",
    game="othello8",
    arm="mini",
    seed=17,
    status="active",
    epoch=0,
    current_round=0,
    target_rounds=0,
    samples_per_round=512,
    reuse=4,
    sample_credit=0,
    milestone_interval=8,
    max_model_lag_rounds=32,
    total_evals=0,
    total_games=0,
    total_rows=0,
)


def artifact(kind):
    sha = next(k for k, v in reversed(declared.items()) if k in objects and v["kind"] == kind)
    return dict(url="/objects/" + sha, sha256=sha, size_bytes=len(objects[sha]), filename=kind + ".zst")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def payload(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global mirror_bytes
        if self.path == "/":
            return self.payload({"ok": True})
        if self.path.startswith("/objects/"):
            data = objects[self.path.rsplit("/", 1)[1]]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/state":
            return self.payload(
                {
                    "reports": reports,
                    "mirror_bytes": mirror_bytes,
                    "first_lease": first_lease,
                }
            )
        parts = self.path.strip("/").split("/")
        if len(parts) != 3 or parts[1] not in ("download", "v1", "v0.2.0"):
            return self.send_error(404)
        version = (
            (root / "latest").read_text().strip()
            if parts[:2] == ["latest", "download"]
            else parts[1][1:]
        )
        if version not in ("1", "0.2.0") or not parts[2] or parts[2] in (".", ".."):
            return self.send_error(404)
        path = root / version / parts[2]
        if not path.is_file():
            return self.send_error(404)
        size = path.stat().st_size
        requested = self.headers.get("Range", "")
        if requested.startswith("bytes=0-") and requested[8:].isdigit():
            length = min(size, int(requested[8:]) + 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{length-1}/{size}")
        else:
            length = size
            self.send_response(200)
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with path.open("rb") as f:
            while length:
                chunk = f.read(min(1 << 18, length))
                self.wfile.write(chunk)
                mirror_bytes += len(chunk)
                length -= len(chunk)

    def do_PUT(self):
        key = self.path.rsplit("/", 1)[1]
        data = self.rfile.read(int(self.headers["Content-Length"]))
        assert hashlib.sha256(data).hexdigest() == key
        objects[key] = data
        self.payload({"ok": True})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer local-acceptance":
            return self.payload({}, 401)
        if self.path.endswith("/register"):
            return self.payload(
                dict(
                    node_id="node",
                    owner_user_id="user",
                    owner_name="test",
                    approval_status="approved",
                    can_learn=True,
                    can_evaluate=True,
                    allowed_roles=["actor", "learner", "evaluator"],
                )
            )
        if self.path.endswith("/lease"):
            if not first_lease:
                rx = Path("/sys/class/net/eth0/statistics/rx_bytes")
                first_lease.update(
                    at=time.monotonic(),
                    mirror_bytes=mirror_bytes,
                    rx=int(rx.read_text()) if rx.exists() else 0,
                )
            if unpublished:
                # The Hub hands out work on a model only once it is published.
                return self.payload(dict(lease=None, retry_after_sec=1, reason="waiting_for_work"))
            if (root / "refuse-once").exists():
                (root / "refuse-once").unlink()
                (root / "latest").write_text("0.2.0")
                return self.payload({"error": "client_outdated"}, 426)
            if not reports:
                task = dict(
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
            elif len(reports) == 2:
                game = reports[1]
                shard = dict(
                    **artifact("shard"), producer_epoch=0, node_id="node", actor_id="user", target_evals=1600,
                    model_rounds=game["model_rounds"], check_level="normal", shard_id="first", model_round=game["model_round"],
                    **{k: game[k] for k in ("games_count", "evals_spent", "rows_count", "signature_json")},
                )
                task = dict(kind="learn_round", from_round=1, target_round=2, shards=[shard],
                            verify_models=[dict(round=1, **artifact("actor_model"))], is_milestone=False,
                            upload_resume=False, session_id=None, resume_download=artifact("resume"))
            else:
                task = dict(kind="self_play_batch", model_round=run["current_round"], target_evals=1600, model_download=artifact("actor_model"))
            task.update(
                run=run,
                config_overrides=dict(
                    n_parallel_sp=8, n_evals_full=4, compile_eval="reduce-overhead"
                ),
            )
            return self.payload(
                dict(
                    lease=dict(
                        lease_id="lease" + str(len(reports)),
                        run_id="clean",
                        heartbeat_interval_sec=120,
                        expires_at=(
                            datetime.now(timezone.utc) + timedelta(minutes=10)
                        ).isoformat(),
                        payload=task,
                    ),
                    retry_after_sec=15,
                    reason=None,
                )
            )
        if self.path.endswith("/uploads"):
            key = body["sha256"]
            declared[key] = body
            return self.payload(
                dict(
                    url="/objects/" + key,
                    headers={"Content-Length": str(body["size_bytes"])},
                    expires_in=60,
                )
            )
        if self.path.endswith("/complete"):
            (root / ("timing-" + str(len(reports)) + ".json")).write_text(json.dumps(body.get("timings")))
            report = body["report"]
            if report["kind"] == "learn_done":
                assert report["from_round"] == run["current_round"]
                assert report["new_round"] == run["current_round"] + 1
                run["current_round"] = report["new_round"]
                if report.get("actor_model") == "deferred":
                    unpublished.add(self.path.split("/")[-2])
            reports.append(report)
            (root / "results.json").write_text(json.dumps(reports))
            return self.payload(dict(ok=True, next=None, quarantined_shards=[]))
        if self.path.endswith("/publish"):
            lease_id = self.path.split("/")[-2]
            assert lease_id in unpublished and any(v["kind"] == "actor_model" and k in objects for k, v in declared.items())
            unpublished.discard(lease_id)
            return self.payload(dict(ok=True))
        if self.path.endswith("/prefetch"):
            return self.payload(dict(ok=True, shards=[], verify_models=[]))
        if self.path.endswith("/fail"):
            (root / "failure").write_text(body["error"])
            return self.payload(dict(ok=True))
        return self.send_error(404)


with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2]) if len(sys.argv) > 2 else 18763), Handler) as server:
    (root / "port").write_text(str(server.server_port))
    server.serve_forever()
