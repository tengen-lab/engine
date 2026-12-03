import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from minimax_flow.test_hub_continual_eval import _learn_task, _run_meta, _selfplay_task
from scripts import run_hub_task as hub


class HubSessions(unittest.TestCase):
    def test_resident_and_checkpoint_resume_match_bit_for_bit(self):
        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = {"n_parallel_sp": 2, "n_evals_full": 4}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            fixtures = {}
            def train(resident):
                executor = hub.HubExecutor()
                token = hub._active.set(executor if resident else None)
                run["sample_credit"] = 0
                ckpt = None
                live = None
                try:
                    for r in range(1, 5):
                        directory = root / str(resident) / str(r)
                        if not resident and r > 1:
                            play = _selfplay_task(root, run, ckpt.parent / "actor.pt", f"sample{r}", model_round=r-1,
                                                  target_evals=1300, config_overrides=opts)
                            res = hub._handle_selfplay(play, torch.device("cpu"))
                            fixtures[r] = dict(shard_id=f"s{r}", path=play["output_shard_path"], model_round=r-1,
                                               producer_epoch=0, target_evals=1300,
                                               **{k:res[k] for k in ("rows_count","model_rounds","evals_spent")})
                        task = _learn_task(
                            directory,
                            run,
                            shards=[fixtures[r]] if r>1 else [],
                            verify_models=[dict(round=r-1,path=str(ckpt.parent/"actor.pt"))] if r>1 else [],
                            from_round=r - 1,
                            target_round=r,
                            resume_path=ckpt if not resident else None,
                            session_id=live if resident else None,
                            upload_resume=not resident or r == 4,
                            config_overrides=opts,
                        )
                        result = hub._handle_learn(task, torch.device("cpu"))
                        earned = run["sample_credit"] + result["rows_added"] * run["reuse"]
                        run["sample_credit"] = min(run["samples_per_round"], earned - result["samples_trained"])
                        live = result["session_id"]
                        ckpt = directory / "resume.pt"
                        self.assertEqual(ckpt.exists(), task["upload_resume"])
                        torch.rand(16)
                        np.random.uniform(size=16)
                    return torch.load(ckpt, weights_only=False)
                finally:
                    hub._active.reset(token)

            cold, live = train(False), train(True)
            self.assertGreater(live["train_root_rows"],0)
            self.assertEqual(live["sp_slots"], [])
            self.assertNotIn("rgsc_pool", live)

            def same(a, b):
                if torch.is_tensor(a):
                    self.assertTrue(torch.equal(a, b))
                elif isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                elif isinstance(a, dict):
                    self.assertEqual(a.keys(), b.keys())
                    for k in a:
                        same(a[k], b[k])
                elif isinstance(a, (list, tuple)):
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        same(x, y)
                else:
                    self.assertEqual(a, b)

            for field in (
                "model",
                "optimizer",
                "scaler",
                "buf",
                "sp_slots",
                "torch_rng_state",
                "gen_rng_state",
                "loop_depth_rng_state",
                "n_trajs",
                "cum_evals",
                "train_rows",
                "latest_loss",
            ):
                same(cold[field], live[field])

    def test_fifty_actor_tasks_one_process(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = _run_meta("othello4", "mini", samples_per_round=512)
            opts = {"n_parallel_sp": 2, "n_evals_full": 4}
            hub._handle_learn(_learn_task(root, run, config_overrides=opts), torch.device("cpu"))
            process = subprocess.Popen(
                [sys.executable, "-u", hub.__file__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            try:
                ready = json.loads(process.stdout.readline())
                times, loads, rss = [], [], []
                for i in range(50):
                    t = _selfplay_task(
                        root,
                        run,
                        root / "actor.pt",
                        str(i),
                        target_evals=48,
                        model_digest="unchanged",
                        config_overrides=opts,
                    )
                    process.stdin.write(json.dumps({"id": i, "task": t}) + "\n")
                    process.stdin.flush()
                    while True:
                        result = json.loads(process.stdout.readline())
                        if result["event"] != "progress":
                            break
                    self.assertEqual(result["event"], "result", result)
                    self.assertEqual(i, result["id"])
                    times.append(result["execution_sec"] - result["load_sec"])
                    loads.append(result["load_sec"])
                    rss.append(int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(process.pid)])) / 1024)
                self.assertLess(max(rss[10:]) - min(rss[10:]), max(16, rss[10] * 0.05))
                print(
                    f"[resident x50] import={ready['import_sec']:.4f}s first load/execute={loads[0]:.4f}/{times[0]:.4f}s "
                    f"warm median={np.median(loads[1:]):.6f}/{np.median(times[1:]):.4f}s compile=0s (CPU) "
                    f"RSS(MiB) first={rss[0]:.1f} warm_min={min(rss[10:]):.1f} warm_max={max(rss[10:]):.1f} last={rss[-1]:.1f}"
                )
            finally:
                process.stdin.close()
                process.wait(timeout=10)
                process.stdout.close()

    def test_discard_one_session_then_recover_from_process_loss(self):
        run = _run_meta("othello4", "mini", samples_per_round=512)
        opts = {"n_parallel_sp": 1, "n_evals_full": 4}

        def start():
            proc = subprocess.Popen(
                [sys.executable, "-u", hub.__file__],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self.assertEqual(json.loads(proc.stdout.readline())["event"], "ready")
            return proc

        def request(p, t):
            p.stdin.write(json.dumps({"id": 1, "task": t}) + "\n")
            p.stdin.flush()
            while True:
                res = json.loads(p.stdout.readline())
                if res["event"] != "progress":
                    return res

        def stop(p):
            p.kill()
            p.wait(timeout=5)
            p.stdin.close()
            p.stdout.close()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = start()
            try:
                first = request(p, _learn_task(root / "r1", run, config_overrides=opts))
                self.assertEqual(first["event"], "result", first)
                sid = first["data"]["session_id"]
                other_run = dict(run, id="other")
                other = request(p, _learn_task(root / "other", other_run, config_overrides=opts))
                self.assertEqual(len(other["live_sessions"]), 2)
                dropped = request(p, dict(kind="discard_learning_session", run=other_run, device="cpu"))
                self.assertEqual(dropped["live_sessions"], first["live_sessions"])
                path = root / "r1" / "actor.pt"

                def play(r, n, tag):
                    return _selfplay_task(
                        root,
                        run,
                        path,
                        tag,
                        target_evals=n,
                        model_round=r,
                        config_overrides=opts,
                    )

                self.assertEqual(request(p, play(1, 2, "a"))["data"]["games_count"], 1)
            finally:
                stop(p)
            p = start()
            try:
                bad = request(
                    p,
                    _learn_task(
                        root / "lost", run, from_round=1, target_round=2, session_id=sid, config_overrides=opts
                    ),
                )
                self.assertEqual((bad["event"], bad["live_sessions"]), ("error", []))
                restored = request(
                    p,
                    _learn_task(
                        root / "r2",
                        run,
                        from_round=1,
                        target_round=2,
                        resume_path=str(root / "r1" / "resume.pt"),
                        config_overrides=opts,
                    ),
                )
                self.assertEqual(restored["event"], "result", restored)
                self.assertNotEqual(restored["data"]["session_id"], sid)
                path = root / "r2" / "actor.pt"
                result = request(p, play(2, 80, "b"))
                self.assertEqual(result["data"]["model_rounds"], [2])
            finally:
                stop(p)
