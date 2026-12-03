"""Run one real native join --once against a loopback Hub and save its uploaded shard."""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "storage_flow", ROOT / "crates/tengen-worker/tests/storage_flow.py"
)
storage_flow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(storage_flow)


class Hub(storage_flow.Hub):
    def do_POST(self):
        s = self.server
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        route = self.path.split("/")[-1]
        if route == "register":
            s.capabilities = data["capabilities"]
            self.send_json(
                dict(
                    node_id="actor",
                    owner_user_id="test",
                    owner_name="test",
                    approval_status="approved",
                    can_learn=False,
                    can_evaluate=False,
                    allowed_roles=["actor"],
                )
            )
        elif route == "lease":
            s.lease_request = data
            task, lease_id = s.task, s.lease_id
            if s.unsupported_task and "future-network" not in data.get("exclude_runs", []):
                task, lease_id = s.unsupported_task, "unsupported-lease"
            self.send_json(
                dict(
                    lease=dict(
                        lease_id=lease_id,
                        run_id=task["run"]["id"],
                        expires_at=s.expires,
                        heartbeat_interval_sec=30,
                        payload=task,
                    ),
                    retry_after_sec=1,
                    reason=None,
                )
            )
        elif route == "uploads":
            key = "/objects/" + data["sha256"]
            s.declarations[key] = data
            self.send_json(
                dict(
                    url=s.url + key,
                    headers={"Content-Length": str(data["size_bytes"])},
                    expires_in=300,
                )
            )
        elif route == "complete":
            s.complete = data
            self.send_json(dict(ok=True, next=None))
        elif route == "heartbeat":
            self.send_json(dict(ok=True, cancel=False, expires_at=s.expires))
        elif route == "fail":
            if s.unsupported_task and self.path.endswith("/unsupported-lease/fail"):
                s.returned.append(data["error"])
                if s.returned == ["unsupported_network"]:
                    self.send_json(dict(ok=True))
                    return
            s.fail = data
            self.send_json(dict(ok=True))
        else:
            self.send_error(404)


def validate_delivery(details, raw):
    complete = details["report"]
    if (
        details["registered_backend"] != "native-cuda"
        or complete["timings"].get("actor_backend") != "native-cuda"
    ):
        raise ValueError("registered and delivered backend must both be native-cuda")
    with np.load(io.BytesIO(raw), allow_pickle=False) as w:
        meta = json.loads(w["meta_json"].tobytes())
        delivered = complete["report"]
        expected = dict(
            kind="self_play_done",
            epoch=meta["epoch"],
            model_round=meta["model_round"],
            model_rounds=meta["model_rounds"],
            evals_spent=meta["evals"],
            games_count=len(w["games"]),
            rows_count=meta["rows"],
        )
        for k, v in expected.items():
            if delivered.get(k) != v:
                raise ValueError(
                    f"Hub {k}={delivered.get(k)!r}, uploaded shard expects {v!r}"
                )
        signature = json.loads(delivered["signature_json"])
        for k in (
            "game_name",
            "arch",
            "depth",
            "d_model",
            "continual",
            "tau_play",
            "model_round",
        ):
            if signature.get(k) != meta[k]:
                raise ValueError(f"Hub signature {k} differs from uploaded shard")
        if signature.get("n_evals_full") != 32:
            raise ValueError("Hub signature differs from the leased full-search budget")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lease", type=int, required=True)
    p.add_argument(
        "--check-unsupported", action="store_true",
        help="offer an unknown network first and require the client to return it and finish the supported run",
    )
    p.add_argument("--target", type=int, default=150000)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("output already exists")
    raw = a.weights.read_bytes()
    blocks = (raw[i : i + 65536] for i in range(0, len(raw), 65536))
    wire = subprocess.run(
        ["zstd", "-q", "-c"],
        input=b"".join(b[::2] + b[1::2] for b in blocks),
        capture_output=True,
        check=True,
    ).stdout
    with (
        tempfile.TemporaryDirectory() as scratch,
        ThreadingHTTPServer(("127.0.0.1", 0), Hub) as hub,
    ):
        temp = Path(scratch)
        hub.url = f"http://127.0.0.1:{hub.server_port}"
        hub.objects, hub.gets, hub.puts, hub.declarations = (
            {"/weights": wire},
            [],
            [],
            {},
        )
        hub.expires = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
        hub.lease_id = f"native-{a.lease}"
        run = dict(
            id="native-reference",
            title="acceptance",
            game="xiangqi",
            arm="XQ_b4c384",
            seed=17,
            status="active",
            current_round=1,
            target_rounds=0,
            samples_per_round=65536,
            reuse=4,
            sample_credit=0,
            milestone_interval=32,
            max_model_lag_rounds=32,
            total_evals=105468,
            total_games=109,
            total_rows=3094,
            epoch=0,
        )
        artifact = dict(
            url=hub.url + "/weights",
            sha256=hashlib.sha256(wire).hexdigest(),
            size_bytes=len(wire),
            filename="actor.zst",
        )
        hub.task = dict(
            kind="self_play_batch",
            run=run,
            config_overrides={},
            model_round=1,
            target_evals=a.target,
            model_download=artifact,
        )
        hub.unsupported_task, hub.returned = None, []
        if a.check_unsupported:
            header = json.dumps({"__metadata__": {
                "format": "tengen-actor-1", "arm": "future", "game": "xiangqi",
                "config": json.dumps({"arch": "future", "value_bins": 3}),
            }}).encode()
            header += b" " * (-len(header) % 8)
            content = len(header).to_bytes(8, "little") + header
            future = subprocess.check_output(["zstd", "-q", "-c"], input=content[::2] + content[1::2])
            hub.objects["/future"] = future
            hub.unsupported_task = dict(
                hub.task, run=dict(run, id="future-network", arm="future"),
                model_download=dict(
                    artifact, url=hub.url + "/future",
                    sha256=hashlib.sha256(future).hexdigest(), size_bytes=len(future),
                ),
            )
        hub.complete, hub.fail, hub.capabilities, hub.lease_request = (
            None,
            None,
            None,
            None,
        )
        thread = threading.Thread(target=hub.serve_forever, daemon=True)
        thread.start()
        cfg = temp / "config.json"
        cfg.write_text(
            json.dumps(
                dict(
                    hub_url=hub.url,
                    api_token="fixture",
                    node_name="native-test",
                    machine_fingerprint="fixture",
                    node_id=None,
                    cache_dir=str(temp / "cache"),
                    work_dir=str(temp / "work"),
                )
            )
        )
        try:
            result = subprocess.run(
                [
                    str(a.binary.resolve()),
                    "--config",
                    str(cfg),
                    *(["--python", str(temp / "missing-python")] if a.check_unsupported else []),
                    "join",
                    "--driver",
                    "native",
                    "--roles",
                    "actor",
                    "--device",
                    "cuda:0",
                    "--once",
                ],
                timeout=120 if a.check_unsupported else None,
                cwd=ROOT,
                env=dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1"),
            )
        finally:
            hub.shutdown()
            thread.join()
        details = dict(
            returncode=result.returncode,
            report=hub.complete,
            failure=hub.fail,
            registered_backend=(hub.capabilities or {}).get("actor_backend"),
            lease_roles=(hub.lease_request or {}).get("roles"),
            weights_sha256=hashlib.sha256(raw).hexdigest(),
        )
        if a.check_unsupported:
            details.update(returned=hub.returned, exclude_runs=(hub.lease_request or {}).get("exclude_runs"))
            if details["returned"] != ["unsupported_network"] or details["exclude_runs"] != ["future-network"]:
                raise ValueError(f"Unexpected network compatibility handling: {details}")
        a.report.write_text(json.dumps(details, indent=2) + "\n")
        if result.returncode or hub.fail or not hub.complete or len(hub.puts) != 1:
            raise SystemExit(
                f"native lease did not deliver one shard: {hub.fail}, exit {result.returncode}"
            )
        key = "/objects/" + hub.puts[0]["sha256"]
        upload = subprocess.run(
            ["zstd", "-dq", "-c"],
            input=hub.objects[key],
            capture_output=True,
            check=True,
        ).stdout
        validate_delivery(details, upload)
        a.out.write_bytes(upload)


if __name__ == "__main__":
    main()
