"""Unit and integration tests for decoupled Actor-Learner-Evaluator training and evaluation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.distributed import (
    ActorSpool,
    EvaluatorDaemon,
    SelfPlayActorWorker,
    ingest_shards_for_round,
    publish_actor_model,
    write_selfplay_shard,
)
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.idea30_kit import build_idea30_model, save_json_atomic
from minimax_flow.rust_bridge import HAS_RUST
from minimax_flow.pb_bvw import (
    FlopLedger,
    PBBVWConfig,
    RootReplayBuffer,
    _build_gumbel_model_and_eval,
    collect_gumbel_selfplay_batch,
    train_gumbel_az,
)
from minimax_flow.script_runner import run_script


def _mini_cfg(*, store_intra: bool = True, n_parallel_sp: int = 4) -> PBBVWConfig:
    return PBBVWConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        depth=2,
        node_batch_size=8,
        td_batch_size=8,
        n_parallel_sp=int(n_parallel_sp),
        n_evals_full=8,
        n_evals_fast=1,
        p_full_search=0.5,
        intra_tree_policy=bool(store_intra),
        intra_tree_min_visits=2,
        compile_eval=False,
        compile_train=False,
        use_grad_checkpoint=False,
        root_buf_cap=4096,
    )


def completed_evals(path, game, *, seen=None, row_counts=None):
    """Count concrete nonterminal expansion positions from the wire, including promoted probes."""
    seen = set() if seen is None else seen
    total = 0
    m = t = e = 0
    with np.load(path, allow_pickle=False) as z:
        moves, steps, edges = z["moves"], z["steps"], z["edges"]
        for rule, _, start, length, _ in z["games"].tolist():
            fingerprint = (rule,start,tuple(moves[m:m+length].tolist()))
            unique = fingerprint not in seen
            seen.add(fingerprint)
            if row_counts is not None and unique:
                row_counts.append(int(np.count_nonzero(steps["mode"][t:t+length-start])))
            state = game.initial_state(rule) if game.name == "gomoku15_multirule" else game.initial_state()
            for ply, act in enumerate(moves[m:m+length]):
                if ply >= start:
                    row = steps[t]
                    count = int(row["edges"])
                    states = {0:state}
                    total += int(unique) * (1 + int(row["mode"] == 2))
                    for parent, move, child, _ in sorted(edges[e:e+count].tolist(), key=lambda x:x[2]):
                        states[child] = game.step(states[parent],move)
                        total += int(unique and game.terminal_value(states[child]) is None)
                    e += count
                    t += 1
                state = game.step(state,int(act))
            m += length
    return total


class DistributedDecoupledTests(unittest.TestCase):
    def test_01_actor_learner_end_to_end_zero_local_sp_and_disjoint_trajs(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg()
        dev = torch.device("cpu")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_dir = root / "save"
            spool_dir = root / "spool"

            # Phase 1: Learner runs round 0 locally and publishes round=1 weights to spool
            res_r1 = train_gumbel_az(
                g,
                cfg,
                seed=17,
                rounds=3,
                evals_per_round=640,
                train_steps_per_round=2,
                device=dev,
                save_dir=save_dir,
                arm_name="ot4_test",
                eval_every=1,
                checkpoint_every=1,
                resume=False,
                stop_after_round=1,
                actor_spool_dir=spool_dir,
                max_model_lag_rounds=4,
            )
            r1_evals = int(res_r1["cum_nn_evals"])
            r1_flops = float(res_r1["cum_eval_flops_total"])
            self.assertGreaterEqual(r1_evals, 128)

            spool = ActorSpool(spool_dir)
            meta1 = json.loads(spool.model_json_path.read_text(encoding="utf-8"))
            self.assertEqual(int(meta1["round"]), 1)

            # Both actors hot-load round 1. Actor B supplies whole games until the learner has a full round.
            actor_a = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="actor_a", evals_per_shard=415, max_pending_shards=8, seed=101,
            )
            actor_b = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="actor_b", evals_per_shard=1, seed=202,
            )
            model_obj_id = id(actor_a.model)
            eval_model_obj_id = id(actor_a.eval_model)
            raw_mod = getattr(actor_a.model, "_orig_mod", actor_a.model)
            first_param_ptr = next(raw_mod.parameters()).data_ptr()

            sampling_state = torch.get_rng_state()
            shard_a = actor_a.run_one_shard(tau_play=0.35)
            self.assertIsNotNone(shard_a)
            self.assertTrue(actor_b.maybe_reload_model())
            self.assertEqual(actor_a.loaded_round, 1)
            self.assertEqual(actor_b.loaded_round, 1)

            seen, counts_a, counts_b = set(), [], []
            expected_ingested_evals = completed_evals(shard_a, g, seen=seen, row_counts=counts_a)
            b_shards = 0
            while expected_ingested_evals < 640:
                self.assertLess(b_shards, 64, "Actor B did not supply a full learner round")
                shard_b, _ = actor_b.run_complete_shard(None)
                expected_ingested_evals += completed_evals(shard_b, g, seen=seen, row_counts=counts_b)
                b_shards += 1
            rows_a, rows_b = sum(counts_a), sum(counts_b)
            self.assertGreater(rows_a,0)
            self.assertGreater(rows_b,0)
            # Independent actors using the same seed must get one contribution for their common games.
            replica = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="actor_a_repeat",
                evals_per_shard=actor_a.evals_per_shard, max_pending_shards=2 + b_shards, seed=actor_a.seed,
            )
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(sampling_state)
                repeated = replica.run_one_shard(tau_play=0.35)
            with np.load(shard_a, allow_pickle=False) as first, np.load(repeated, allow_pickle=False) as second:
                self.assertGreater(len(first["games"]), 0)
                np.testing.assert_array_equal(first["games"], second["games"])
                np.testing.assert_array_equal(first["moves"], second["moves"])
                repeated_games = len(first["games"])

            captured_bufs: list[RootReplayBuffer] = []

            def _cap_cb(_r: int, _m, _swa, b: RootReplayBuffer, _entry: dict) -> None:
                captured_bufs.append(b)

            # Phase 2: Resume Learner for round 2 with evals_per_round == 640; must consume both contributions and the duplicate shard with zero local self-play
            with mock.patch("minimax_flow.pb_bvw.collect_gumbel_selfplay_batch", wraps=collect_gumbel_selfplay_batch) as sp_spy:
                res_r2 = train_gumbel_az(
                    g,
                    cfg,
                    seed=17,
                    rounds=3,
                    evals_per_round=640,
                    train_steps_per_round=2,
                    device=dev,
                    save_dir=save_dir,
                    arm_name="ot4_test",
                    eval_every=1,
                    checkpoint_every=1,
                    resume=True,
                    stop_after_round=2,
                    round_callback=_cap_cb,
                    actor_spool_dir=spool_dir,
                    max_model_lag_rounds=4,
                )
                self.assertEqual(sp_spy.call_count, 0, (expected_ingested_evals,res_r2["shard_verdicts"]))

            sp_lines = (save_dir / "othello4_ot4_test_sp_rounds.jsonl").read_text(encoding="utf-8").splitlines()
            r2_rec = json.loads(sp_lines[-1])
            self.assertEqual(int(r2_rec["round"]), 2)
            self.assertEqual(int(r2_rec["ingested_shards"]), 2 + b_shards)
            duplicate = next(v for v in res_r2["shard_verdicts"] if v["shard_id"] == repeated.name)
            self.assertEqual((duplicate["outcome"], duplicate["games_skipped"]), ("ingested", repeated_games))
            self.assertEqual((duplicate["evals_verified"], duplicate["games_verified"]), (0, 0))
            self.assertEqual(int(r2_rec["ingested_evals"]), expected_ingested_evals)
            self.assertEqual(int(r2_rec["local_sp_evals"]), 0)
            self.assertEqual(int(res_r2["cum_nn_evals"]), r1_evals + expected_ingested_evals)

            # Verify FLOPs accounted identically to single-process FlopLedger
            ledger = FlopLedger.for_model(res_r2["model"], g, cfg)
            expected_r2_flops = r1_flops + float(expected_ingested_evals) * ledger.fwd_flops
            self.assertAlmostEqual(float(res_r2["cum_eval_flops_total"]), expected_r2_flops, places=1)

            # Verify globally disjoint trajectory IDs added to RootReplayBuffer
            buf_r2 = captured_bufs[-1]
            # The last (rows_a + rows_b) entries inserted (or checking ring tail before wrap) correspond to the 2 shards
            tail_end = buf_r2.size
            tail_start = tail_end - (rows_a + rows_b)
            tids_first = set(int(x) for x in buf_r2.traj_id[tail_start : tail_start + rows_a])
            tids_second = set(int(x) for x in buf_r2.traj_id[tail_start + rows_a : tail_end])
            # Files at the same round sort by name, placing actor A before actor B.
            self.assertTrue(tids_first)
            self.assertTrue(tids_second)
            self.assertTrue(tids_first.isdisjoint(tids_second), f"Colliding traj_ids across actors: {tids_first & tids_second}")

            # Verify round=2 model was published & Actor hot-reloads strictly in-place (`assign=False`)
            meta2 = json.loads(spool.model_json_path.read_text(encoding="utf-8"))
            self.assertEqual(int(meta2["round"]), 2)
            self.assertNotEqual(meta2["sha256"], meta1["sha256"])
            reloaded = actor_a.maybe_reload_model()
            self.assertTrue(reloaded)
            self.assertEqual(actor_a.loaded_round, 2)
            self.assertEqual(id(actor_a.model), model_obj_id)
            self.assertEqual(id(actor_a.eval_model), eval_model_obj_id)
            raw_after = getattr(actor_a.model, "_orig_mod", actor_a.model)
            after_ptr = next(raw_after.parameters()).data_ptr()
            self.assertEqual(after_ptr, first_param_ptr, "Hot reload re-allocated parameter storage instead of in-place load!")

    def test_02_quarantine_stale_spec_mismatch_and_corrupt_shards(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg(store_intra=False)
        buf = RootReplayBuffer(1024, g.n_cells, g.n_actions, store_opp_pi=False, store_intra=False)

        with tempfile.TemporaryDirectory() as td:
            spool = ActorSpool(Path(td) / "spool")
            model, _, _ = _build_gumbel_model_and_eval(g,cfg,torch.device("cpu"))
            publish_actor_model(spool.root,model=model,round_idx=4,cum_evals=100,game_name=g.name,arm_name="test",cfg=cfg)
            actor = SelfPlayActorWorker(g,cfg,spool_dir=spool.root,device=torch.device("cpu"),evals_per_shard=320)
            fresh_fp = actor.run_one_shard()
            expected_evals = completed_evals(fresh_fp,g)
            with np.load(fresh_fp,allow_pickle=False) as archive:
                payload = dict(archive)
            base_meta = json.loads(payload["meta_json"].tobytes())
            self.assertGreater(base_meta["rows"],0)
            def altered(name, **changes):
                path = spool.incoming_dir / name
                meta = np.frombuffer(json.dumps({**base_meta,**changes}).encode(),np.uint8)
                np.savez(path, **{**payload,"meta_json":meta})
                return path
            old_rounds = payload["rounds"].copy()
            old_rounds[old_rounds >= 0] = 0
            stale_fp = altered("stale.npz",model_round=0, model_rounds=[0])
            with np.load(stale_fp,allow_pickle=False) as archive:
                stale = dict(archive)
            np.savez(stale_fp, **{**stale,"rounds":old_rounds})
            mismatch_fp = altered("mismatch.npz",arch="wrong_arch")
            corrupt_fp = spool.incoming_dir / "shard_r00004_corrupt.npz"
            corrupt_fp.write_bytes(b"NOT_A_VALID_ZIP")

            ing = ingest_shards_for_round(
                spool.root,
                buf=buf,
                game_name=g.name,
                cfg=cfg,
                current_round=5,
                target_evals=320,
                max_model_lag_rounds=2,
                traj_counter_start=10,
            )
            self.assertEqual(ing["shards_consumed"], 1)
            self.assertEqual(ing["ingested_evals"], expected_evals)
            self.assertEqual(buf.size, base_meta["rows"])
            self.assertFalse(fresh_fp.exists())
            self.assertEqual([p for p in spool.incoming_dir.glob("*.npz")], [])

            for bad in (stale_fp.name, mismatch_fp.name, corrupt_fp.name):
                self.assertTrue((spool.rejected_dir / bad).is_file(), f"Missing quarantined shard {bad}")

            rej_lines = [json.loads(ln) for ln in spool.rejected_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            reasons = {rec["file"]: rec["reason"] for rec in rej_lines}
            self.assertEqual(reasons[stale_fp.name], "stale")
            self.assertEqual(reasons[mismatch_fp.name], "violation")
            self.assertEqual(reasons[corrupt_fp.name], "corrupt")

    def test_03_preemption_graceful_fallback_partial_shard(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg()
        dev = torch.device("cpu")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_dir = root / "save"
            spool_dir = root / "spool"

            m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)
            publish_actor_model(spool_dir, model=m, round_idx=0, cum_evals=0, game_name=g.name, arm_name="ot4_preempt", cfg=cfg)

            actor = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="preempted_actor", evals_per_shard=64, max_pending_shards=4, seed=31,
            )
            shard_fp = actor.run_one_shard()
            self.assertIsNotNone(shard_fp)
            with np.load(shard_fp, allow_pickle=False) as z:
                shard_evals = completed_evals(shard_fp,g)

            from minimax_flow.shard_verification import verifier_self_test
            verifier_self_test(g,cfg,m,dev)
            with mock.patch("minimax_flow.pb_bvw.collect_gumbel_selfplay_batch", wraps=collect_gumbel_selfplay_batch) as sp_spy:
                res = train_gumbel_az(
                    g,
                    cfg,
                    seed=17,
                    rounds=1,
                    evals_per_round=shard_evals + 64,
                    train_steps_per_round=2,
                    device=dev,
                    save_dir=save_dir,
                    arm_name="ot4_preempt",
                    eval_every=1,
                    checkpoint_every=1,
                    resume=False,
                    actor_spool_dir=spool_dir,
                    max_model_lag_rounds=4,
                )
                self.assertEqual(sp_spy.call_count, 1, "Expected Learner local fallback top-up call!")

            sp_rec = json.loads((save_dir / "othello4_ot4_preempt_sp_rounds.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(int(sp_rec["ingested_shards"]), 1)
            self.assertEqual(int(sp_rec["ingested_evals"]), shard_evals)
            self.assertGreaterEqual(int(sp_rec["local_sp_evals"]), 64)
            self.assertEqual(int(res["cum_nn_evals"]), shard_evals + int(sp_rec["local_sp_evals"]))

    def test_04_actor_backpressure_enforced(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg(store_intra=False)
        dev = torch.device("cpu")

        with tempfile.TemporaryDirectory() as td:
            spool_dir = Path(td) / "spool"
            spool = ActorSpool(spool_dir)
            m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)
            publish_actor_model(spool_dir, model=m, round_idx=0, cum_evals=0, game_name=g.name, arm_name="bp_arm", cfg=cfg)

            worker = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="bp_actor", evals_per_shard=48, max_pending_shards=2, seed=41,
            )
            dummy_a = spool.incoming_dir / "shard_r00000_dummy_a.npz"
            dummy_b = spool.incoming_dir / "shard_r00000_dummy_b.npz"
            dummy_a.write_bytes(b"placeholder")
            dummy_b.write_bytes(b"placeholder")

            self.assertIsNone(worker.run_one_shard())
            self.assertEqual(worker.pending_shard_count(), 2)

            dummy_a.unlink()
            out_fp = worker.run_one_shard()
            self.assertIsNotNone(out_fp)
            self.assertTrue(out_fp.is_file())
            self.assertEqual(worker.pending_shard_count(), 2)

    def test_05_evaluator_daemon_sidecar_and_idempotency(self) -> None:
        from scripts.run_gomoku15_multirule_scale import SPECS as GM_SPECS, save_tag_for

        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td)
            arm = "GM15_b3c320"
            seed = 17
            save_tag = save_tag_for(arm, seed=seed)
            prefix = f"gomoku15_multirule_{save_tag}"
            spec = GM_SPECS[arm]
            game = GAMES["gomoku15_multirule"]
            m = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).eval()

            daemon = EvaluatorDaemon(
                save_dir=save_dir,
                game_kind="gomoku15_multirule",
                arm=arm,
                seed=seed,
                extra_args=["--skip-rapfi", "--our-eval-m", "4", "--ladder-eval-m", "4"],
                device="cpu",
            )
            # Not ready yet before milestone checkpoint + meta + sp_rounds
            self.assertEqual(daemon.find_pending_milestones(), [])

            ms = 64
            torch.save(m.state_dict(), save_dir / f"{prefix}_e{ms}.pt")
            meta = {
                "game": "gomoku15_multirule",
                "rule_cond_modes": 4,
                "arm": save_tag,
                "arm_short": arm,
                "arch": str(spec["arch"]),
                "d_model": int(spec["d_model"]),
                "n_heads": int(spec["n_heads"]),
                "depth": int(spec["depth"]),
                "pos_mode": str(spec["pos_mode"]),
                "edge_dist_k": int(spec["edge_dist_k"]),
                "pass_token_mode": "legacy",
                "value_bins": 3,
                "loop_mid_iters": int(spec["loop_mid_iters"]),
                "loop_train_iters": list(spec["loop_train_iters"]),
                "n_outer_override": int(spec["n_outer_override"]),
                "d_outer_override": int(spec["d_outer_override"]),
                "d_inner_override": int(spec["d_inner_override"]),
                "n_heads_override": int(spec["n_heads_override"]),
                "ffn_hidden_override": int(spec["ffn_hidden_override"]),
                "cond_mode": str(spec["cond_mode"]),
                "cond_start_layer": int(spec["cond_start_layer"]),
                "cond_norm": bool(spec["cond_norm"]),
                "swa_count": 0,
                "cum_nn_evals": ms,
                "completed_rounds": 1,
                "milestone_records": {
                    str(ms): {"milestone": ms, "round": 1, "cum_nn_evals": ms, "swa_count": 0, "swa_saved": False},
                },
            }
            save_json_atomic(save_dir / f"{prefix}_meta.json", meta)
            # Deliberately incomplete sp_rounds -> must still wait
            (save_dir / f"{prefix}_sp_rounds.jsonl").write_text(json.dumps({"round": 1, "cum_nn_evals": 32}) + "\n", encoding="utf-8")
            self.assertEqual(daemon.find_pending_milestones(), [])

            # Complete sp_rounds up to milestone -> EvaluatorDaemon runs once and skips cleanly on repeat
            with (save_dir / f"{prefix}_sp_rounds.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"round": 2, "cum_nn_evals": ms}) + "\n")

            self.assertEqual(daemon.find_pending_milestones(), [ms])
            evaluated_first = daemon.run_pending_evaluations()
            self.assertEqual(evaluated_first, [ms])

            report_fp = save_dir / f"eval_{save_tag}_m{ms}.json"
            self.assertTrue(report_fp.is_file())
            rep = json.loads(report_fp.read_text(encoding="utf-8"))
            self.assertEqual(rep["exp"], "gomoku15_multirule_eval")
            self.assertEqual(len(rep["opening_probes"]), 2)

            # Second invocation must be an idempotent no-op
            evaluated_second = daemon.run_pending_evaluations()
            self.assertEqual(evaluated_second, [])

    def test_06_cli_entrypoints_help(self) -> None:
        scripts = (
            "scripts/run_gomoku15_multirule_scale.py",
            "scripts/run_xiangqi_scale.py",
            "scripts/run_actor_worker.py",
            "scripts/run_evaluator_daemon.py",
            "scripts/colab_actor_bridge.py",
        )
        for rel in scripts:
            proc = run_script([sys.executable, str(REPO / rel), "--help"], capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, f"{rel} --help failed: {proc.stderr}")

    def test_07_rust_native_go9_actor_learner_roundtrip(self) -> None:
        if not HAS_RUST:
            self.skipTest("pgrm_core Rust extension unavailable")
        g = Go9Game(max_moves=6)
        cfg = _mini_cfg(store_intra=True, n_parallel_sp=4)
        dev = torch.device("cpu")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool_dir = root / "spool_go9"
            save_dir = root / "save_go9"
            torch.manual_seed(17)
            m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)
            publish_actor_model(spool_dir, model=m, round_idx=0, cum_evals=0, game_name=g.name, arm_name="go9_rust", cfg=cfg)

            worker = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="rust_go9_actor", evals_per_shard=384, max_pending_shards=4, seed=53,
            )
            shard_fp = worker.run_one_shard()
            self.assertIsNotNone(shard_fp)

            verified_evals = completed_evals(shard_fp,g)
            from minimax_flow.shard_verification import verifier_self_test
            verifier_self_test(g,cfg,m,dev)
            with mock.patch("minimax_flow.pb_bvw.collect_gumbel_selfplay_batch", wraps=collect_gumbel_selfplay_batch) as sp_spy:
                res = train_gumbel_az(
                    g,
                    cfg,
                    seed=17,
                    rounds=1,
                    evals_per_round=verified_evals,
                    train_steps_per_round=2,
                    device=dev,
                    save_dir=save_dir,
                    arm_name="go9_rust",
                    eval_every=1,
                    checkpoint_every=1,
                    resume=False,
                    actor_spool_dir=spool_dir,
                    max_model_lag_rounds=4,
                )
                self.assertEqual(sp_spy.call_count, 0)
            self.assertEqual(int(res["cum_nn_evals"]), verified_evals)
            self.assertGreater(int(res["train_rows"]), 0)
            self.assertTrue(math.isfinite(float(res["history"][-1]["train_loss"])))

    def test_08_bf16_chunked_actor_model_and_tau_play_tracking(self) -> None:
        import gzip
        import shutil
        from minimax_flow.idea30_kit import compute_file_sha256

        g = GAMES["othello4"]
        cfg = _mini_cfg(store_intra=True, n_parallel_sp=4)
        dev = torch.device("cpu")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool_dir = root / "spool_bf16"
            spool = ActorSpool(spool_dir)
            m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)

            meta = publish_actor_model(
                spool_dir,
                model=m,
                round_idx=128,
                cum_evals=4096811,
                game_name=g.name,
                arm_name="ot4_bf16",
                cfg=cfg,
                tau_play=0.285,
            )
            self.assertEqual(meta["save_dtype"], "bfloat16")
            self.assertAlmostEqual(float(meta["tau_play"]), 0.285, places=6)
            from safetensors import safe_open
            from minimax_flow.actor_weights import load_actor_weights
            with safe_open(spool.model_path, framework="pt") as weights:
                self.assertEqual(weights.metadata()["format"], "tengen-actor-1")
                self.assertEqual(json.loads(weights.metadata()["config"])["depth"], cfg.depth)
            sd_disk = load_actor_weights(spool.model_path)
            first_float_key = next(k for k, v in sd_disk.items() if v.is_floating_point())
            self.assertEqual(sd_disk[first_float_key].dtype, torch.bfloat16)

            worker = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="bf16_actor", evals_per_shard=48, max_pending_shards=4, seed=61,
            )
            shard1 = worker.run_one_shard(tau_play=-1.0)
            self.assertIsNotNone(shard1)
            self.assertEqual(worker.loaded_round, 128)
            self.assertAlmostEqual(float(worker.loaded_tau_play or 0.0), 0.285, places=6)
            with np.load(shard1, allow_pickle=False) as z1:
                m1 = json.loads(bytes(z1["meta_json"].tobytes()).decode("utf-8"))
                self.assertAlmostEqual(float(m1["tau_play"]), 0.285, places=6)

            # Simulate chunked gzip model update (two parts) + changed weights + new tau_play
            with torch.no_grad():
                for p in m.parameters():
                    if p.is_floating_point():
                        p.add_(0.05)
            src_tmp = root / "src_chunked"
            meta2 = publish_actor_model(
                src_tmp,
                model=m,
                round_idx=131,
                cum_evals=4192811,
                game_name=g.name,
                arm_name="ot4_bf16",
                cfg=cfg,
                tau_play=0.242,
            )
            pt_bytes = (ActorSpool(src_tmp).model_path).read_bytes()
            self.assertEqual(compute_file_sha256(ActorSpool(src_tmp).model_path), meta2["sha256"])
            gz_bytes = gzip.compress(pt_bytes, compresslevel=1)
            split_idx = max(1, len(gz_bytes) // 2)
            parts_name = "parts_test_chunked"
            parts_dir = spool.models_dir / parts_name
            parts_dir.mkdir(parents=True, exist_ok=True)
            (parts_dir / "part_000.bin").write_bytes(gz_bytes[:split_idx])
            (parts_dir / "part_001.bin").write_bytes(gz_bytes[split_idx:])
            meta2_chunked = {**meta2, "parts_dir": parts_name, "parts_count": 2, "compression": "gzip"}
            save_json_atomic(spool.model_json_path, meta2_chunked)

            raw_mod = getattr(worker.model, "_orig_mod", worker.model)
            ptr_before = next(raw_mod.parameters()).data_ptr()
            self.assertTrue(worker.maybe_reload_model())
            self.assertEqual(worker.loaded_round, 131)
            self.assertEqual(worker.loaded_sha256, meta2["sha256"])
            self.assertAlmostEqual(float(worker.loaded_tau_play or 0.0), 0.242, places=6)
            self.assertEqual(next(raw_mod.parameters()).data_ptr(), ptr_before)
            self.assertFalse(parts_dir.exists(), "Assembled parts directory should be cleaned up")

            shard2 = worker.run_one_shard(tau_play=-1.0)
            self.assertIsNotNone(shard2)
            with np.load(shard2, allow_pickle=False) as z2:
                m2 = json.loads(bytes(z2["meta_json"].tobytes()).decode("utf-8"))
                self.assertAlmostEqual(float(m2["tau_play"]), 0.242, places=6)

            # Verify colab_actor_bridge sync_once caching and min_model_round_step gating
            from scripts.colab_actor_bridge import LocalEndpoint, sync_once

            learner_ep = LocalEndpoint(src_tmp)
            actor_spool = LocalEndpoint(root / "actor_ep")
            cache_dir = root / "bridge_cache"
            st1 = sync_once(learner_ep, [("l4_a", actor_spool)], cache_dir=cache_dir, min_model_round_step=3)
            self.assertEqual(st1["errors"], [])
            self.assertEqual(st1["models_pushed"], 1)
            self.assertTrue((cache_dir / f"model_{meta2['sha256'][:16]}.pt").is_file())
            publish_actor_model(
                src_tmp, model=m, round_idx=132, cum_evals=4224811,
                game_name=g.name, arm_name="ot4_bf16", cfg=cfg, tau_play=0.23,
            )
            st2 = sync_once(learner_ep, [("l4_a", actor_spool)], cache_dir=cache_dir, min_model_round_step=3)
            self.assertEqual(st2["models_pushed"], 0, "Should skip push when round delta < min_model_round_step")
            shutil.rmtree(src_tmp, ignore_errors=True)

    def test_bridge_publishes_only_bytes_matching_the_selected_metadata(self) -> None:
        import hashlib
        from scripts.colab_actor_bridge import LocalEndpoint, sync_once

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            learner = LocalEndpoint(root / "learner")
            actor = LocalEndpoint(root / "actor")
            cached = root / "selected.pt"
            first, second = b"first weights", b"second weights"
            m1 = {"round": 1, "sha256": hashlib.sha256(first).hexdigest()}
            m2 = {"round": 2, "sha256": hashlib.sha256(second).hexdigest()}
            learner.model_file(m1).write_bytes(first)
            learner.model_json.write_text(json.dumps(m1))
            selected = learner.read_model_meta()
            learner.model_json.write_text(json.dumps(m2))
            self.assertTrue(learner.pull_model_to_local(cached, selected))
            actor.push_model_from_local(cached, selected)
            self.assertEqual(actor.read_model_meta(), m1)
            self.assertEqual(actor.model_file(m1).read_bytes(), first)

            learner.model_file(m1).write_bytes(second)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                learner.pull_model_to_local(cached, selected)
            self.assertEqual(cached.read_bytes(), first)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                actor.push_model_from_local(cached, m2)
            self.assertEqual(actor.read_model_meta(), m1)
            self.assertEqual(actor.model_file(m1).read_bytes(), first)
            self.assertEqual(set(actor.model_file(m1).parent.iterdir()), {actor.model_json, actor.model_file(m1)})

            cache = root / "cache"
            self.assertEqual(sync_once(learner, [("actor", actor)], cache_dir=cache)["models_pushed"], 1)
            learner.model_json.write_text(json.dumps({**m2, "round": 3}))
            fresh = LocalEndpoint(root / "fresh")
            self.assertEqual(sync_once(learner, [("fresh", fresh)], cache_dir=cache)["models_pushed"], 1)
            self.assertEqual(fresh.read_model_meta(), {**m2, "round": 3})
            self.assertEqual(fresh.model_file(m2).read_bytes(), second)

    def test_09_bridge_max_learner_pending_shards(self) -> None:
        from scripts.colab_actor_bridge import LocalEndpoint, sync_once

        g = GAMES["othello4"]
        cfg = _mini_cfg(store_intra=False)
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            learner_root = root / "learner_spool"
            actor_root = root / "actor_spool"
            learner_ep = LocalEndpoint(learner_root)
            actor_ep = LocalEndpoint(actor_root)

            m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)
            publish_actor_model(
                learner_root, model=m, round_idx=10, cum_evals=1000, game_name=g.name, arm_name="cap_arm", cfg=cfg
            )
            # Pre-populate Learner incoming/ with 1 shard and Actor incoming/ with 2 valid shards.
            (learner_root / "incoming" / "shard_r00009_existing.npz").write_bytes(b"existing")
            worker = SelfPlayActorWorker(
                g, cfg, spool_dir=actor_root, device=dev, actor_id="cap_actor", evals_per_shard=32, max_pending_shards=8, seed=71,
            )
            # Push model to actor first via cap=0? No, test model push happens even when cap is reached!
            (learner_root / "incoming" / "shard_r00009_existing_2.npz").write_bytes(b"existing2")
            st_init = sync_once(
                learner_ep, [("l4_a", actor_ep)], min_model_round_step=1, max_learner_pending_shards=2,
            )
            self.assertEqual(st_init["models_pushed"], 1)
            self.assertEqual(st_init["shards_moved"], 0)
            self.assertTrue(st_init["shard_sync_paused"])

            s1 = worker.run_one_shard()
            s2 = worker.run_one_shard()
            self.assertIsNotNone(s1)
            self.assertIsNotNone(s2)

            # Cap = 3 -> moves 1 shard, pauses on the 2nd; model already up-to-date.
            st_cap3 = sync_once(
                learner_ep, [("l4_a", actor_ep)], min_model_round_step=1, max_learner_pending_shards=3,
            )
            self.assertEqual(st_cap3["errors"], [])
            self.assertEqual(st_cap3["shards_moved"], 1)
            self.assertEqual(st_cap3["learner_pending_shards"], 3)
            self.assertTrue(st_cap3["shard_sync_paused"])
            self.assertEqual(len(learner_ep.list_incoming_shards()), 3)
            self.assertEqual(len(actor_ep.list_incoming_shards()), 1)

            # Another sync still stays paused until Learner consumes shards.
            st_still_paused = sync_once(
                learner_ep, [("l4_a", actor_ep)], min_model_round_step=1, max_learner_pending_shards=3,
            )
            self.assertEqual(st_still_paused["shards_moved"], 0)
            self.assertTrue(st_still_paused["shard_sync_paused"])

    def test_10_continual_same_sha_refresh_lazy_slots_mismatch_quarantine_and_bridge_newest_prune(self) -> None:
        from scripts.colab_actor_bridge import LocalEndpoint, sync_once

        g = GAMES["othello4"]
        cfg = _mini_cfg(store_intra=False, n_parallel_sp=2)
        cfg.replay_window_enabled = True
        cfg.random_opening_max_plies = 1
        cfg.balanced_opening_prob = 1.0
        cfg.random_opening_prob = 0.0
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool_dir = root / "actor_spool"
            learner_dir = root / "learner_spool"
            actor_ep = LocalEndpoint(spool_dir)
            learner_ep = LocalEndpoint(learner_dir)

            m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)
            publish_actor_model(spool_dir, model=m, round_idx=0, cum_evals=0, game_name=g.name, arm_name="c", cfg=cfg, tau_play=0.55)
            worker = SelfPlayActorWorker(
                g, cfg, spool_dir=spool_dir, device=dev, actor_id="a_cont", evals_per_shard=40, max_pending_shards=8, seed=31,
            )
            self.assertEqual(worker.sp_slots, [], "Actor sp_slots must initialize lazily after model load")
            self.assertTrue(worker.maybe_reload_model())
            self.assertEqual(worker.loaded_round, 0)
            self.assertAlmostEqual(float(worker.loaded_tau_play), 0.55, places=6)

            # Re-publishing same weights with updated round / tau_play must refresh metadata without tensor reload
            publish_actor_model(spool_dir, model=m, round_idx=5, cum_evals=160000, game_name=g.name, arm_name="c", cfg=cfg, tau_play=0.25)
            self.assertFalse(worker.maybe_reload_model())
            self.assertEqual(worker.loaded_round, 5)
            self.assertEqual(worker.loaded_cum_evals, 160000)
            self.assertAlmostEqual(float(worker.loaded_tau_play), 0.25, places=6)

            with mock.patch("minimax_flow.pb_bvw._select_wdl_balanced_opening", wraps=__import__("minimax_flow.pb_bvw", fromlist=["_select_wdl_balanced_opening"])._select_wdl_balanced_opening) as open_spy:
                shard_fp = worker.run_one_shard()
                self.assertIsNotNone(shard_fp)
                self.assertGreaterEqual(open_spy.call_count, 2)
                with np.load(shard_fp, allow_pickle=False) as z:
                    shard_meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
                self.assertTrue(bool(shard_meta["continual"]))
                self.assertGreaterEqual(int(shard_meta["root_evals"]), 4)

            # Legacy (continual=False) learner rejects continual actor shard via quarantine
            legacy_cfg = _mini_cfg(store_intra=False, n_parallel_sp=2)
            legacy_cfg.replay_window_enabled = False
            buf_leg = RootReplayBuffer(128, g.n_cells, g.n_actions)
            ing = ingest_shards_for_round(
                spool_dir, buf=buf_leg, game_name=g.name, cfg=legacy_cfg,
                current_round=5, target_evals=100, max_model_lag_rounds=8, traj_counter_start=0,
            )
            self.assertEqual(ing["shards_consumed"], 0)
            rej_files = list((spool_dir / "rejected").glob("*.npz"))
            self.assertEqual(len(rej_files), 1)
            rej_logs = list((spool_dir / "rejected").glob("*.jsonl"))
            self.assertGreaterEqual(len(rej_logs), 1)
            self.assertIn("continual differs", rej_logs[0].read_text(encoding="utf-8"))

            # Untagged shard ("continual" missing) must ALSO be quarantined as continual_mode_mismatch by continual Learner
            untagged_fp = write_selfplay_shard(
                spool_dir,
                meta={"schema_version": 3, "actor_id":"untagged", "rows":0, "n_trajs_added":0, "tau_play":.25,"model_rounds":[],"model_round": 5, "evals": 32, "root_evals": 32, "leaf_evals": 0, "game_name": g.name, "arch": cfg.arch, "d_model": cfg.d_model, "depth": cfg.depth},
                records=[],
            )
            ing_untagged = ingest_shards_for_round(
                spool_dir, buf=RootReplayBuffer(128, g.n_cells, g.n_actions), game_name=g.name, cfg=cfg,
                current_round=5, target_evals=100, max_model_lag_rounds=8, traj_counter_start=0,
            )
            self.assertEqual(ing_untagged["shards_consumed"], 0)
            self.assertFalse(untagged_fp.exists())

            # Global newest-first ordering across TWO actors + stale pruning + same-SHA meta-only refresh
            actor_b_dir = root / "actor_b_spool"
            actor_b_ep = LocalEndpoint(actor_b_dir)
            publish_actor_model(learner_dir, model=m, round_idx=10, cum_evals=1000, game_name=g.name, arm_name="b", cfg=cfg, tau_play=0.50)
            sync_once(learner_ep, [("actor_a", actor_ep), ("actor_b", actor_b_ep)], min_model_round_step=1, max_learner_pending_shards=10)
            publish_actor_model(learner_dir, model=m, round_idx=50, cum_evals=100000, game_name=g.name, arm_name="b", cfg=cfg, tau_play=0.25)

            for stale in (spool_dir / "incoming").glob("*.npz"):
                stale.unlink()
            for stale in (actor_b_dir / "incoming").glob("*.npz"):
                stale.unlink()
            (spool_dir / "incoming" / "shard_r00010_stale.npz").write_bytes(b"stale")
            r45_name = "shard_r00045_actor_older.npz"
            sh_a = write_selfplay_shard(
                spool_dir,
                meta={"schema_version": 3, "model_round": 45, "evals": 32, "root_evals": 32, "leaf_evals": 0, "game_name": g.name, "arch": cfg.arch, "d_model": cfg.d_model, "depth": cfg.depth, "continual": True},
                records=[],
            )
            sh_a.rename(spool_dir / "incoming" / r45_name)
            r49_name = "shard_r00049_actor_b_newest.npz"
            sh_b = write_selfplay_shard(
                actor_b_dir,
                meta={"schema_version": 3, "model_round": 49, "evals": 32, "root_evals": 32, "leaf_evals": 0, "game_name": g.name, "arch": cfg.arch, "d_model": cfg.d_model, "depth": cfg.depth, "continual": True},
                records=[],
            )
            sh_b.rename(actor_b_dir / "incoming" / r49_name)

            st_bridge = sync_once(
                learner_ep, [("actor_a", actor_ep), ("actor_b", actor_b_ep)],
                min_model_round_step=1, max_learner_pending_shards=1, max_actor_shard_lag=10,
            )
            self.assertEqual(st_bridge["errors"], [])
            self.assertEqual(st_bridge["models_pushed"], 0)
            self.assertEqual(st_bridge["meta_pushed"], 2)
            self.assertEqual(int(actor_ep.read_model_meta()["round"]), 50)
            self.assertAlmostEqual(float(actor_ep.read_model_meta()["tau_play"]), 0.25, places=6)
            self.assertEqual(st_bridge["stale_shards_pruned"], 1)
            self.assertEqual(st_bridge["shards_moved"], 1)
            self.assertFalse((spool_dir / "incoming" / "shard_r00010_stale.npz").exists())
            self.assertTrue((learner_dir / "incoming" / r49_name).is_file())
            self.assertTrue((spool_dir / "incoming" / r45_name).is_file())


if __name__ == "__main__":
    unittest.main()
