"""Unit tests verifying `scripts/run_hub_task.py` across learn_round -> self_play_batch -> eval_milestone."""
from __future__ import annotations

from contextlib import redirect_stdout
from contextvars import copy_context
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import weakref
from minimax_flow.script_runner import run_script

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class HubTaskRunnerTests(unittest.TestCase):
    def test_verify_retries_after_releasing_weights_and_clearing_cache(self) -> None:
        import torch
        from scripts import run_hub_task as hub

        executor = hub.HubExecutor()
        cached = torch.nn.Linear(1, 1)
        weights = [weakref.ref(cached)]
        executor.models["current"] = cached
        del cached

        def search(task):
            if len(weights) == 1:
                opponent = torch.nn.Linear(1, 1)
                weights.append(weakref.ref(opponent))
                raise torch.OutOfMemoryError("opponent search ran out of memory")
            self.assertEqual(events, ["cache cleared"])
            return {"outcome": "accepted"}

        events = []

        def clear_cache():
            self.assertEqual(len(weights), 2)
            self.assertTrue(all(ref() is None for ref in weights))
            events.append("cache cleared")

        task = {"kind": "verify_eval", "device": "cpu", "run": {"game": "xiangqi", "arm": "XQ_b3c320"}}
        stdin = io.StringIO(json.dumps({"id": 1, "task": task}) + "\n")
        with (
            mock.patch.object(sys, "stdin", stdin),
            mock.patch.object(hub.os, "getpgrp", return_value=-1),
            mock.patch.object(hub, "HubExecutor", return_value=executor),
            mock.patch.object(hub, "execute", side_effect=search) as execute,
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=clear_cache),
            redirect_stdout(io.StringIO()) as wire,
        ):
            copy_context().run(hub.main)

        self.assertEqual(execute.call_args_list, [mock.call(task), mock.call(task)])
        ready, result = [json.loads(line) for line in wire.getvalue().splitlines()]
        self.assertEqual(ready["event"], "ready")
        self.assertEqual((result["event"], result["data"]), ("result", {"outcome": "accepted"}))

    def test_learn_round_clears_cached_verification_models_before_training(self) -> None:
        from time import perf_counter
        import torch
        from scripts import run_hub_task as hub

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            executor = hub.HubExecutor()
            executor.models[("othello4", "dummy", "cuda:0")] = ("sha", object(), object())
            executor.prefetched_shards[("keep",)] = object()

            run_meta = {
                "id": "run_ot4_cache",
                "title": "Othello4 Cache Clear",
                "game": "othello4",
                "arm": "mini",
                "seed": 17,
                "status": "active",
                "current_round": 0,
                "epoch": 0,
                "target_rounds": 0,
                "samples_per_round": 512,
                "reuse": 4,
                "sample_credit": 0,
                "milestone_interval": 1,
                "max_model_lag_rounds": 4,
                "total_evals": 0,
                "total_games": 0,
                "total_rows": 0,
            }
            out_actor = root / "out" / "actor_r1.pt"
            task = {
                "kind": "learn_round",
                "run": run_meta,
                "node_id": "node_learner",
                "device": "cuda:0",
                "from_round": 0,
                "target_round": 1,
                "shards": [],
                "verify_models": [],
                "resume_path": None,
                "session_id": None,
                "upload_resume": False,
                "output_actor_model_path": str(out_actor),
                "output_resume_path": str(root / "out" / "resume_r1.pt"),
                "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8},
            }

            observed: dict[str, object] = {}

            def _fake_train_rounds(*_args, **kwargs):
                live_round = kwargs["live_round"]
                spool = hub.ActorSpool(kwargs["actor_spool_dir"])

                def _gen():
                    live_round["ingest_started_at"] = perf_counter()
                    live_round["on_train_start"](8, 512)
                    observed["models_after_hook"] = dict(executor.models)
                    observed["prefetched_after_hook"] = dict(executor.prefetched_shards)
                    spool.model_path.parent.mkdir(parents=True, exist_ok=True)
                    spool.model_path.write_bytes(b"actor-weights")
                    live_round["metrics_sec"] = 0.0
                    live_round["diag_sec"] = 0.0
                    live_round["load_session_sec"] = 0.0
                    yield {
                        "completed_rounds": 1,
                        "shard_verdicts": [],
                        "training_metrics": {},
                        "history": [
                            {
                                "sp_len_mean": 0.0,
                                "verify_forward_sec": 0.0,
                                "verify_tree_sec": 0.0,
                                "verify_research_sec": 0.0,
                                "verification_sec": 0.0,
                                "samples_trained": 0,
                                "train_seconds": 0.0,
                                "publish_seconds": 0.0,
                                "lr": 1e-4,
                                "train_loss": 0.0,
                                "train_policy_loss": 0.0,
                                "train_value_loss": 0.0,
                                "grad_norm": 0.0,
                                "wnorm": 1.0,
                                "replay_window": 0,
                                "root_buf_size": 0,
                                "spotcheck_moves": 0,
                                "ingested_evals": 0,
                                "local_sp_evals": 0,
                                "rows_added": 0,
                                "n_trajs": 0,
                                "total_petaflops": 0.0,
                                "sample_credit_after": 0,
                            }
                        ],
                    }

                return _gen()

            tok = hub._active.set(executor)
            try:
                with (
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
                    mock.patch.object(torch.cuda, "empty_cache") as empty_cache_mock,
                    mock.patch.object(hub, "train_gumbel_rounds", side_effect=_fake_train_rounds),
                ):
                    res = hub._handle_learn(task, torch.device("cuda", 0))
            finally:
                hub._active.reset(tok)

            self.assertEqual(observed["models_after_hook"], {})
            self.assertIn(("keep",), observed["prefetched_after_hook"])
            self.assertGreaterEqual(empty_cache_mock.call_count, 1)
            self.assertEqual(res["new_round"], 1)

    def test_end_to_end_learn_selfplay_eval_othello4(self) -> None:
        script = REPO / "scripts" / "run_hub_task.py"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_meta = {
                "id": "run_ot4_smoke",
                "title": "Othello4 Smoke",
                "game": "othello4",
                "arm": "mini",
                "seed": 17,
                "status": "active",
                "current_round": 0, "epoch":0,
                "target_rounds": 0,  # no endpoint: keep training until the Hub stops dispatching
                "samples_per_round": 512, "reuse": 4, "sample_credit": 0,
                "milestone_interval": 1,
                "max_model_lag_rounds": 4,
                "total_evals": 0,
                "total_games": 0,
                "total_rows": 0,
            }

            proc = subprocess.Popen([sys.executable,"-u",str(script)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            def close():
                proc.stdin.close()
                proc.wait(timeout=10)
                proc.stdout.close()
            self.addCleanup(close)
            self.assertEqual(json.loads(proc.stdout.readline())["event"],"ready")
            seq=0
            def step(task_path,result_path):
                nonlocal seq
                seq+=1
                proc.stdin.write(json.dumps({"id":seq,"task":json.loads(task_path.read_text())})+"\n")
                proc.stdin.flush()
                while True:
                    msg=json.loads(proc.stdout.readline())
                    if msg["event"]!="progress":
                        break
                self.assertEqual(msg["event"],"result",msg)
                self.assertEqual(msg["id"],seq)
                result_path.write_text(json.dumps(msg["data"]))
            # 1. Learn round 0 -> 1 bootstrap
            r1_dir = root / "learn1"
            r1_dir.mkdir(parents=True)
            t1_json = r1_dir / "task.json"
            res1_json = r1_dir / "res.json"
            t1_json.write_text(
                json.dumps(
                    {
                        "kind": "learn_round",
                        "run": run_meta,
                        "node_id": "node_learner",
                        "device": "cpu",
                        "from_round": 0,
                        "target_round": 1,
                        "shards": [], "verify_models": [],
                        "resume_path": None, "session_id":None, "upload_resume":True,
                        "output_actor_model_path": str(r1_dir / "actor_r1.pt"),
                        "output_resume_path": str(r1_dir / "resume_r1.pt"),
                        "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8},
                    }
                ),
                encoding="utf-8",
            )
            step(t1_json,res1_json)
            out1 = json.loads(res1_json.read_text(encoding="utf-8"))
            self.assertEqual(out1["new_round"], 1)
            self.assertTrue((r1_dir / "actor_r1.pt").is_file())
            self.assertTrue((r1_dir / "resume_r1.pt").is_file())

            # 2. Two self_play_batch shards from actor_r1.pt
            shard_paths = []
            for idx in range(2):
                sp_dir = root / f"sp_{idx}"
                sp_dir.mkdir(parents=True)
                sp_t = sp_dir / "task.json"
                sp_r = sp_dir / "res.json"
                sp_t.write_text(
                    json.dumps(
                        {
                            "kind": "self_play_batch",
                            "lease_id": f"lease_{idx}",
                            "run": run_meta,
                            "node_id": f"actor_{idx}",
                            "device": "cpu",
                            "model_round": 1,
                            "target_evals": 320,
                            "model_path": str(r1_dir / "actor_r1.pt"),
                            "output_shard_path": str(sp_dir / f"shard_{idx}.npz"),
                            "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8},
                        }
                    ),
                    encoding="utf-8",
                )
                step(sp_t,sp_r)
                sp_out = json.loads(sp_r.read_text(encoding="utf-8"))
                self.assertGreater(sp_out["games_count"], 0)
                self.assertGreater(sp_out["rows_count"], 0)
                shard_paths.append({"shard_id": f"sh_{idx}", "path": str(sp_dir / f"shard_{idx}.npz"), "model_round": 1, "producer_epoch":0, "target_evals":320, "model_rounds":sp_out["model_rounds"], "evals_spent":sp_out["evals_spent"],"rows_count":sp_out["rows_count"]})

            # 3. Learn round 1 -> 2 consuming both shards
            r2_dir = root / "learn2"
            r2_dir.mkdir(parents=True)
            t2_json = r2_dir / "task.json"
            res2_json = r2_dir / "res.json"
            run_meta["current_round"] = 1
            t2_json.write_text(
                json.dumps(
                    {
                        "kind": "learn_round",
                        "run": run_meta,
                        "node_id": "node_learner",
                        "device": "cpu",
                        "from_round": 1,
                        "target_round": 2,
                        "shards": shard_paths, "verify_models": [{"round":1,"path":str(r1_dir / "actor_r1.pt")}],
                        "resume_path": None, "session_id":out1["session_id"], "upload_resume":False,
                        "output_actor_model_path": str(r2_dir / "actor_r2.pt"),
                        "output_resume_path": str(r2_dir / "resume_r2.pt"),
                        "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8},
                    }
                ),
                encoding="utf-8",
            )
            step(t2_json,res2_json)
            out2 = json.loads(res2_json.read_text(encoding="utf-8"))
            self.assertEqual(out2["session_id"],out1["session_id"])
            self.assertFalse((r2_dir/"resume_r2.pt").exists())
            self.assertEqual(out2["new_round"], 2)
            self.assertEqual(sorted(v["shard_id"] for v in out2["shard_verdicts"] if v["outcome"]=="ingested"), ["sh_0", "sh_1"])
            self.assertTrue(all(v["outcome"]=="ingested" for v in out2["shard_verdicts"]),out2["shard_verdicts"])

            # 4. Eval milestone on ckpt_r2.pt
            ev_dir = root / "eval"
            ev_dir.mkdir(parents=True)
            ev_t = ev_dir / "task.json"
            ev_r = ev_dir / "res.json"
            ev_t.write_text(
                json.dumps(
                    {
                        "kind": "eval_milestone",
                        "run": run_meta,
                        "node_id": "eval_0",
                        "device": "cpu",
                        "milestone": 2,
                        "checkpoint_path": str(r2_dir / "actor_r2.pt"),
                        "output_report_path": str(ev_dir / "report.json"),
                        "config_overrides": {"eval_mcts_evals": 4, "eval_pairs": 1},
                    }
                ),
                encoding="utf-8",
            )
            step(ev_t,ev_r)
            self.assertEqual(set(json.loads(ev_r.read_text())), {"wall_sec", "self_check_sec"})
            ev_out = json.loads((ev_dir / "report.json").read_text())
            self.assertEqual(ev_out["games_played"], 2)
            self.assertEqual(len(ev_out["sample_games"]), 2)


if __name__ == "__main__":
    unittest.main()
