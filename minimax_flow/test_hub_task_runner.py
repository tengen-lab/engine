"""Unit tests verifying `scripts/run_hub_task.py` across learn_round -> self_play_batch -> eval_milestone."""
from __future__ import annotations

from contextlib import redirect_stdout
from contextvars import copy_context
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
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
        import gc
        from time import perf_counter
        import torch
        from minimax_flow.games import GAMES
        from minimax_flow.pb_bvw import CompiledEvalWrapper, _build_gumbel_model_and_eval
        from minimax_flow.test_distributed_decoupled import _mini_cfg
        from safetensors.torch import save_file as save_safetensors
        from scripts import run_hub_task as hub

        g = GAMES["othello4"]
        cfg = replace(
            _mini_cfg(n_parallel_sp=1),
            arch="u_dw_ray",
            d_model=32,
            n_heads=2,
            depth=2,
            compile_train=True,
            compile_eval=True,
            compile_eval_mode="reduce-overhead",
        )
        st = g.initial_state()
        tok = torch.from_numpy(g.encode_tokens(st)[None].astype("int64"))
        msk = torch.from_numpy(g.legal_mask(st)[None])
        orig_compile = torch.compile

        def _eager_compile(fn, **kw):
            return orig_compile(fn, backend="eager", dynamic=kw.get("dynamic", False))

        with tempfile.TemporaryDirectory() as td, mock.patch.object(torch, "compile", _eager_compile):
            root = Path(td)
            executor = hub.HubExecutor()
            m_act = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].eval()
            w_act = CompiledEvalWrapper(m_act, mode="default")
            _ = w_act(tok, msk)
            verify_ckpt = root / "verify_r0.safetensors"
            save_safetensors({k: v.cpu() for k, v in m_act.state_dict().items()}, str(verify_ckpt))

            # HubExecutor.model() must never allocate compile_train or bucketed CUDA graph eval pools.
            seen_model_cfgs: list[tuple[bool, str]] = []
            orig_build = hub._build_gumbel_model_and_eval

            def _spy_build(game, bcfg, dev):
                seen_model_cfgs.append((bool(bcfg.compile_train), str(bcfg.compile_eval_mode)))
                return orig_build(game, bcfg, dev)

            with mock.patch.object(hub, "_build_gumbel_model_and_eval", side_effect=_spy_build):
                executor.model(SimpleNamespace(game=g, cfg=cfg), verify_ckpt, torch.device("cpu"), "sha0")
            self.assertEqual(seen_model_cfgs, [(False, "default")])

            # CompiledEvalWrapper.close() drops compiled refs so actors tear down cleanly.
            m_close = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].eval()
            w_close = CompiledEvalWrapper(m_close, mode="default")
            _ = w_close(tok, msk)
            m_close_ref = weakref.ref(m_close)
            del m_close
            w_close.close()
            del w_close
            gc.collect()
            self.assertIsNone(m_close_ref())

            executor.actors[("other", 0, "cfg", "cuda:0")] = SimpleNamespace(model=m_act, eval_model=w_act)
            m_act_ref = weakref.ref(m_act)
            del m_act, w_act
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
                "verify_models": [{"round": 0, "path": str(verify_ckpt), "sha256": "abc"}],
                "resume_path": None,
                "session_id": None,
                "upload_resume": False,
                "output_actor_model_path": str(out_actor),
                "output_resume_path": str(root / "out" / "resume_r1.pt"),
                "config_overrides": {"n_parallel_sp": 4, "n_evals_full": 8, "compile_eval": "reduce-overhead"},
            }
            observed: dict[str, object] = {}

            def _fake_train_rounds(*_args, **kwargs):
                live_round = kwargs["live_round"]
                spool = hub.ActorSpool(kwargs["actor_spool_dir"])

                def _gen():
                    live_round["ingest_started_at"] = perf_counter()
                    live_round["on_train_start"](8, 512)
                    gc.collect()
                    observed["models_after_hook"] = dict(executor.models)
                    observed["actors_after_hook"] = dict(executor.actors)
                    observed["m_act_dead_in_hook"] = (m_act_ref() is None)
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

            tok_ctx = hub._active.set(executor)
            try:
                with (
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
                    mock.patch.object(torch.cuda, "empty_cache") as empty_cache_mock,
                    mock.patch.object(hub, "train_gumbel_rounds", side_effect=_fake_train_rounds),
                ):
                    res = hub._handle_learn(task, torch.device("cuda", 0))
            finally:
                hub._active.reset(tok_ctx)

            self.assertEqual(observed["models_after_hook"], {})
            self.assertEqual(observed["actors_after_hook"], {})
            self.assertTrue(observed["m_act_dead_in_hook"])
            self.assertIn(("keep",), observed["prefetched_after_hook"])
            self.assertGreaterEqual(empty_cache_mock.call_count, 1)
            self.assertEqual(res["new_round"], 1)

    def test_pure_learner_skips_compiled_eval_wrapper(self) -> None:
        import torch
        from minimax_flow import pb_bvw, shard_verification
        from minimax_flow.games import GAMES
        from minimax_flow.model import BoardTransformer
        from minimax_flow.pb_bvw import CompiledEvalWrapper
        from minimax_flow.test_distributed_decoupled import _mini_cfg

        g = GAMES["othello4"]
        cfg = replace(
            _mini_cfg(n_parallel_sp=1),
            arch="u_dw_ray",
            d_model=32,
            n_heads=2,
            depth=2,
            compile_eval=True,
            compile_eval_mode="default",
        )
        seen_self_test: list[tuple[bool, type]] = []
        orig_self_test = shard_verification.verifier_self_test

        def _spy_self_test(game, scfg, eval_model, dev):
            seen_self_test.append((bool(scfg.compile_eval), type(eval_model)))
            return orig_self_test(game, scfg, eval_model, dev)

        prev_verified = set(shard_verification._verified_configs)
        shard_verification._verified_configs.clear()
        try:
            with (
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(shard_verification, "verifier_self_test", side_effect=_spy_self_test),
            ):
                gen = pb_bvw.train_gumbel_rounds(
                    g,
                    cfg,
                    seed=17,
                    rounds=0,
                    evals_per_round=None,
                    train_steps_per_round=1,
                    device=torch.device("cpu"),
                    save_dir=None,
                    actor_spool_dir=Path(td) / "spool",
                )
                try:
                    next(gen)
                except StopIteration as stop:
                    res = stop.value

            self.assertEqual(seen_self_test, [(False, BoardTransformer)])
            self.assertFalse(res["compile_eval_active"])
            self.assertTrue(cfg.compile_eval)

            raw_model = res["model"].eval()
            shard_verification.verifier_self_test(g, cfg, raw_model, torch.device("cpu"))
            with mock.patch.object(
                torch,
                "compile",
                lambda _fn, **_kw: lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("broken compiled forward")),
            ):
                broken_compiled = CompiledEvalWrapper(raw_model, mode="default")
            with self.assertRaisesRegex(shard_verification.VerifierSelfTestFailed, "broken compiled forward"):
                shard_verification.verifier_self_test(g, cfg, broken_compiled, torch.device("cpu"))
        finally:
            shard_verification._verified_configs.clear()
            shard_verification._verified_configs.update(prev_verified)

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

    def test_width_and_fast_evals_overrides_and_hot_patch_transition(self):
        import torch
        from scripts import run_hub_task as hub

        cpu = torch.device("cpu")
        run = {"id": "run_wf", "game": "xiangqi", "arm": "XQ_b3c320", "seed": 17, "samples_per_round": 512}
        setup = hub.resolve_run_setup(run, {"max_considered_actions": 8, "n_evals_fast": 4}, cpu)
        self.assertEqual(setup.cfg.max_considered_actions, 8)
        self.assertEqual(setup.cfg.n_evals_fast, 4)

        gm_run = {"id": "run_gm", "game": "gomoku15_multirule", "arm": "GM15_b3c320", "seed": 17, "samples_per_round": 512}
        gm_setup = hub.resolve_run_setup(gm_run, {"max_considered_actions": 8, "n_evals_fast": 4}, cpu)
        self.assertEqual(gm_setup.cfg.max_considered_actions, 8)
        self.assertEqual(gm_setup.cfg.n_evals_fast, 4)

        for bad in (
            {"max_considered_actions": 1},
            {"max_considered_actions": 0},
            {"max_considered_actions": "8"},
            {"max_considered_actions": True},
            {"n_evals_fast": 0},
            {"n_evals_fast": -1},
            {"n_evals_fast": "4"},
            {"n_evals_fast": False},
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad}"):
                hub.resolve_run_setup(run, bad, cpu)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            small_run = {
                "id": "run_wf_hot",
                "game": "othello4",
                "arm": "mini",
                "seed": 19,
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
            ov0 = {"n_parallel_sp": 4, "n_evals_full": 8}
            ov1 = {"n_parallel_sp": 4, "n_evals_full": 8, "max_considered_actions": 8, "n_evals_fast": 4}
            ov2 = {"n_parallel_sp": 4, "n_evals_full": 8, "max_considered_actions": 6, "n_evals_fast": 2}
            executor = hub.HubExecutor()
            tok_ctx = hub._active.set(executor)
            try:
                r1_dir = root / "r1"
                r1_dir.mkdir()
                out1 = hub._handle_learn(
                    {
                        "kind": "learn_round",
                        "run": dict(small_run),
                        "node_id": "l0",
                        "from_round": 0,
                        "target_round": 1,
                        "shards": [],
                        "verify_models": [],
                        "resume_path": None,
                        "session_id": None,
                        "upload_resume": True,
                        "output_actor_model_path": str(r1_dir / "actor_r1.pt"),
                        "output_resume_path": str(r1_dir / "resume_r1.pt"),
                        "config_overrides": ov0,
                    },
                    cpu,
                )
                self.assertEqual(out1["new_round"], 1)

                small_run["current_round"] = 1
                sh_old = root / "sp_old.npz"
                sh_new = root / "sp_new.npz"
                sp_old = hub._handle_selfplay(
                    {
                        "kind": "self_play_batch",
                        "run": dict(small_run),
                        "lease_id": "lease_old",
                        "node_id": "a0",
                        "model_round": 1,
                        "target_evals": 320,
                        "model_path": str(r1_dir / "actor_r1.pt"),
                        "output_shard_path": str(sh_old),
                        "config_overrides": ov0,
                    },
                    cpu,
                )
                sp_new = hub._handle_selfplay(
                    {
                        "kind": "self_play_batch",
                        "run": dict(small_run),
                        "lease_id": "lease_new",
                        "node_id": "a0",
                        "model_round": 1,
                        "target_evals": 400,
                        "model_path": str(r1_dir / "actor_r1.pt"),
                        "output_shard_path": str(sh_new),
                        "config_overrides": ov1,
                    },
                    cpu,
                )

                # 1) Resident-session hot-patch (ov0 -> ov1) ingesting both ov0 and ov1 shards in the same round.
                r2_dir = root / "r2"
                r2_dir.mkdir()
                out2 = hub._handle_learn(
                    {
                        "kind": "learn_round",
                        "run": dict(small_run),
                        "node_id": "l0",
                        "from_round": 1,
                        "target_round": 2,
                        "shards": [
                            {
                                "shard_id": "old",
                                "path": str(sh_old),
                                "model_round": 1,
                                "producer_epoch": 0,
                                "model_rounds": sp_old["model_rounds"],
                                "target_evals": 320,
                                "rows_count": sp_old["rows_count"],
                                "evals_spent": sp_old["evals_spent"],
                                "config_overrides": ov0,
                            },
                            {
                                "shard_id": "new",
                                "path": str(sh_new),
                                "model_round": 1,
                                "producer_epoch": 0,
                                "model_rounds": sp_new["model_rounds"],
                                "target_evals": 400,
                                "rows_count": sp_new["rows_count"],
                                "evals_spent": sp_new["evals_spent"],
                                "config_overrides": ov1,
                            },
                        ],
                        "verify_models": [{"round": 1, "path": str(r1_dir / "actor_r1.pt")}],
                        "resume_path": None,
                        "session_id": out1["session_id"],
                        "upload_resume": True,
                        "output_actor_model_path": str(r2_dir / "actor_r2.pt"),
                        "output_resume_path": str(r2_dir / "resume_r2.pt"),
                        "config_overrides": ov1,
                    },
                    cpu,
                )
                self.assertEqual(out2["new_round"], 2)
                self.assertEqual(out2["session_id"], out1["session_id"])
                self.assertTrue((r2_dir / "resume_r2.pt").is_file())
                self.assertTrue(
                    all(v["outcome"] == "ingested" for v in out2["shard_verdicts"]),
                    out2["shard_verdicts"],
                )

                # 2) Cold checkpoint-resume hot-patch (ov1 -> ov2) verifying persisted max_considered_actions and allow_hot_patch.
                small_run["current_round"] = 2
                sh_r2 = root / "sp_r2.npz"
                sp_r2 = hub._handle_selfplay(
                    {
                        "kind": "self_play_batch",
                        "run": dict(small_run),
                        "lease_id": "lease_r2",
                        "node_id": "a0",
                        "model_round": 2,
                        "target_evals": 320,
                        "model_path": str(r2_dir / "actor_r2.pt"),
                        "output_shard_path": str(sh_r2),
                        "config_overrides": ov2,
                    },
                    cpu,
                )
                r3_dir = root / "r3"
                r3_dir.mkdir()
                out3 = hub._handle_learn(
                    {
                        "kind": "learn_round",
                        "run": dict(small_run),
                        "node_id": "l0",
                        "from_round": 2,
                        "target_round": 3,
                        "shards": [
                            {
                                "shard_id": "r2",
                                "path": str(sh_r2),
                                "model_round": 2,
                                "producer_epoch": 0,
                                "model_rounds": sp_r2["model_rounds"],
                                "target_evals": 320,
                                "rows_count": sp_r2["rows_count"],
                                "evals_spent": sp_r2["evals_spent"],
                                "config_overrides": ov2,
                            },
                        ],
                        "verify_models": [{"round": 2, "path": str(r2_dir / "actor_r2.pt")}],
                        "resume_path": str(r2_dir / "resume_r2.pt"),
                        "session_id": None,
                        "upload_resume": False,
                        "output_actor_model_path": str(r3_dir / "actor_r3.pt"),
                        "output_resume_path": str(r3_dir / "resume_r3.pt"),
                        "config_overrides": ov2,
                    },
                    cpu,
                )
                self.assertEqual(out3["new_round"], 3)
                self.assertTrue(
                    all(v["outcome"] == "ingested" for v in out3["shard_verdicts"]),
                    out3["shard_verdicts"],
                )

                # 3) Reverting overrides back to ov0 while playing against actor_r3.pt (whose header had 6/2) must play & verify cleanly as 16/1.
                small_run["current_round"] = 3
                sh_r3 = root / "sp_r3_reverted.npz"
                sp_r3 = hub._handle_selfplay(
                    {
                        "kind": "self_play_batch",
                        "run": dict(small_run),
                        "lease_id": "lease_r3_revert",
                        "node_id": "a0",
                        "model_round": 3,
                        "target_evals": 320,
                        "model_path": str(r3_dir / "actor_r3.pt"),
                        "output_shard_path": str(sh_r3),
                        "config_overrides": ov0,
                    },
                    cpu,
                )
                r4_dir = root / "r4"
                r4_dir.mkdir()
                out4 = hub._handle_learn(
                    {
                        "kind": "learn_round",
                        "run": dict(small_run),
                        "node_id": "l0",
                        "from_round": 3,
                        "target_round": 4,
                        "shards": [
                            {
                                "shard_id": "r3_rev",
                                "path": str(sh_r3),
                                "model_round": 3,
                                "producer_epoch": 0,
                                "model_rounds": sp_r3["model_rounds"],
                                "target_evals": 320,
                                "rows_count": sp_r3["rows_count"],
                                "evals_spent": sp_r3["evals_spent"],
                                "config_overrides": ov0,
                            },
                        ],
                        "verify_models": [{"round": 3, "path": str(r3_dir / "actor_r3.pt")}],
                        "resume_path": None,
                        "session_id": out3["session_id"],
                        "upload_resume": False,
                        "output_actor_model_path": str(r4_dir / "actor_r4.pt"),
                        "output_resume_path": str(r4_dir / "resume_r4.pt"),
                        "config_overrides": ov0,
                    },
                    cpu,
                )
                self.assertEqual(out4["new_round"], 4)
                self.assertTrue(
                    all(v["outcome"] == "ingested" for v in out4["shard_verdicts"]),
                    out4["shard_verdicts"],
                )
            finally:
                for sess in list(executor.sessions.values()):
                    sess["rounds"].close()
                executor.sessions.clear()
                hub._active.reset(tok_ctx)

    def test_local_spool_actor_syncs_fast_evals_and_width_from_published_meta(self):
        import torch
        from minimax_flow.distributed import SelfPlayActorWorker, ingest_shards_for_round, publish_actor_model
        from minimax_flow.games import GAMES
        from minimax_flow.pb_bvw import RootReplayBuffer, _build_gumbel_model_and_eval
        from scripts import run_hub_task as hub

        cpu = torch.device("cpu")
        base_run = {"id": "run_spool", "game": "othello4", "arm": "mini", "seed": 23, "samples_per_round": 512}
        actor_setup = hub.resolve_run_setup(base_run, {"n_parallel_sp": 4, "n_evals_full": 8}, cpu)
        learner_setup = hub.resolve_run_setup(
            base_run,
            {"n_parallel_sp": 4, "n_evals_full": 8, "n_evals_fast": 4, "max_considered_actions": 8},
            cpu,
        )
        game = GAMES["othello4"]
        torch.manual_seed(23)
        model = _build_gumbel_model_and_eval(game, learner_setup.cfg, cpu)[0].eval()
        with tempfile.TemporaryDirectory() as td:
            spool_dir = Path(td) / "spool"
            publish_actor_model(
                spool_dir,
                model=model,
                round_idx=1,
                cum_evals=0,
                game_name=game.name,
                arm_name="mini",
                cfg=learner_setup.cfg,
                tau_play=0.25,
            )
            worker = SelfPlayActorWorker(
                game,
                actor_setup.cfg,
                spool_dir=spool_dir,
                device=cpu,
                actor_id="spool_actor",
                evals_per_shard=256,
                seed=23,
            )
            self.assertEqual((worker.cfg.n_evals_fast, worker.cfg.max_considered_actions), (1, 16))
            self.assertTrue(worker.maybe_reload_model())
            self.assertEqual((worker.cfg.n_evals_fast, worker.cfg.max_considered_actions), (4, 8))
            worker.run_complete_shard(None)
            buf = RootReplayBuffer(1024, game.n_cells, game.n_actions)
            ing = ingest_shards_for_round(
                spool_dir,
                buf=buf,
                game_name=game.name,
                cfg=learner_setup.cfg,
                current_round=1,
                target_evals=512,
                max_model_lag_rounds=4,
                traj_counter_start=0,
                game=game,
                device=cpu,
                recent={},
                verify_models={1: spool_dir / "models" / "round_1.safetensors"},
            )
            self.assertEqual(ing["shards_consumed"], 1)
            self.assertGreater(ing["n_trajs_added"], 0)

            # Switching 4/8 -> 1/16 across unfinished run_one_shard slots must clear sp_slots so games never mix step formats.
            worker.evals_per_shard = 48
            sh_a = worker.run_one_shard()
            self.assertIsNotNone(sh_a)
            self.assertGreater(len(worker.sp_slots), 0)
            publish_actor_model(
                spool_dir,
                model=model,
                round_idx=2,
                cum_evals=100,
                game_name=game.name,
                arm_name="mini",
                cfg=actor_setup.cfg,
                tau_play=0.25,
            )
            sh_a.unlink(missing_ok=True)
            worker.evals_per_shard = 256
            sh_b = worker.run_one_shard()
            self.assertIsNotNone(sh_b)
            self.assertEqual((worker.cfg.n_evals_fast, worker.cfg.max_considered_actions), (1, 16))
            ing2 = ingest_shards_for_round(
                spool_dir,
                buf=buf,
                game_name=game.name,
                cfg=actor_setup.cfg,
                current_round=2,
                target_evals=512,
                max_model_lag_rounds=4,
                traj_counter_start=ing["new_traj_counter"],
                game=game,
                device=cpu,
                recent={},
                verify_models={
                    1: spool_dir / "models" / "round_1.safetensors",
                    2: spool_dir / "models" / "round_2.safetensors",
                },
            )
            self.assertEqual(ing2["shards_consumed"], 1)
            self.assertGreater(ing2["n_trajs_added"], 0)


if __name__ == "__main__":
    unittest.main()
