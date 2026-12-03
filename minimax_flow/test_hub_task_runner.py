"""Unit tests verifying `scripts/run_hub_task.py` across learn_round -> self_play_batch -> eval_milestone."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class HubTaskRunnerTests(unittest.TestCase):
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
                "evals_per_round": 640,
                "evals_per_shard": 320,
                "shards_per_round": 2,
                "milestone_interval": 1,
                "max_model_lag_rounds": 4,
                "max_pending_shards": 8,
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
                        "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8, "train_steps_per_round": 2},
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
                shard_paths.append({"shard_id": f"sh_{idx}", "path": str(sp_dir / f"shard_{idx}.npz"), "model_round": 1, "producer_epoch":0, "target_evals":320, "model_rounds":sp_out["model_rounds"], "evals_spent":sp_out["evals_spent"]})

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
                        "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8, "train_steps_per_round": 2},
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
