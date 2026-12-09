import json
import math
from collections import Counter
import sys
import tempfile
import shutil
import unittest
import zipfile
from copy import deepcopy
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from minimax_flow.distributed import (
    ActorSpool,
    SelfPlayActorWorker,
    audit_shards_for_task,
    ingest_shards_for_round,
    publish_actor_model,
)
import minimax_flow.shard_verification as shard_verification
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.pb_bvw import (
    _build_gumbel_model_and_eval,
    _compute_consistent_traj_wdl,
    _new_sp_slot,
    collect_gumbel_selfplay_batch,
    gumbel_search_batch,
    RootReplayBuffer,
)
from minimax_flow.shard_records import DTYPES, encode, limits, read_shard
from minimax_flow.shard_verification import forward, p_to_e, rank_p, verify_games
from minimax_flow.test_distributed_decoupled import _mini_cfg


class ShardChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(641)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spool = ActorSpool(Path(self.tmp.name))
        self.game = GAMES["othello4"]
        self.cfg = _mini_cfg(n_parallel_sp=1)
        self.device = torch.device("cpu")
        self.model = _build_gumbel_model_and_eval(self.game, self.cfg, self.device)[0].eval()

    def worker(self, game=None, cfg=None, round_idx=1, budget=200):
        game = game or self.game
        cfg = cfg or self.cfg
        model = _build_gumbel_model_and_eval(game, cfg, self.device)[0].eval()
        publish_actor_model(
            self.spool.root,
            model=model,
            round_idx=round_idx,
            cum_evals=0,
            game_name=game.name,
            arm_name="test",
            cfg=cfg,
        )
        return SelfPlayActorWorker(
            game,
            cfg,
            spool_dir=self.spool.root,
            device=self.device,
            seed=334,
            evals_per_shard=budget,
            max_pending_shards=32,
        )

    def ingest(self, game, cfg, recent=None, target=5000):
        buf = RootReplayBuffer(
            1024,
            game.n_cells,
            game.n_actions,
            store_intra=cfg.intra_tree_policy,
            store_opp_pi=cfg.opp_policy_weight > 0 and cfg.enable_aux_heads,
        )
        result = ingest_shards_for_round(
            self.spool.root,
            buf=buf,
            game_name=game.name,
            game=game,
            cfg=cfg,
            current_round=2,
            target_evals=target,
            max_model_lag_rounds=4,
            recent=recent,
            traj_counter_start=0,
        )
        return result["shard_verdicts"]

    def test_real_games_replay_and_different_precision(self):
        for game in (self.game, Go9Game(max_moves=16), XiangqiGame(max_moves=20), GAMES["gomoku15_multirule"]):
            with self.subTest(game=game.name):
                cfg = _mini_cfg(n_parallel_sp=1)
                cfg.use_proof_bounds = game.name != "go9"
                cfg.random_opening_max_plies = 2
                cfg.balanced_opening_prob = 1
                cfg.promote_voluntary_end_fast = True
                actor = self.worker(game, cfg, budget=512 if game.name != "gomoku15_multirule" else 1600)
                # CPU autocast supplies a real second inference precision on a machine without CUDA.
                actor.amp_dtype = torch.bfloat16
                p = actor.run_one_shard()
                with np.load(p, allow_pickle=False) as z:
                    self.assertGreater(len(z["games"]), 0)
                    self.assertIn(2, z["games"]["source"])
                    self.assertIn(1, z["steps"]["precision"])
                    submitted = len(z["games"])
                (v,) = self.ingest(game, cfg)
                self.assertEqual(v["outcome"], "ingested", v)
                self.assertGreater(v["evals_verified"], 0)
                print(f"[replay] {game.name} submitted={submitted} duplicates={submitted - v['games_verified']}")
                self.assertEqual(
                    sum(o[k] for o in v["outcomes"] for k in ("first_wins", "second_wins", "draws")),
                    v["games_verified"],
                )

    def _bf16_shard(self, game, cfg, budget):
        actor = self.worker(game, cfg, budget=budget)
        # CPU autocast gives real low-precision roots, so check_root needs a measured delta.
        actor.amp_dtype = torch.bfloat16
        path = actor.run_one_shard()
        _, arrays = read_shard(path, game, cfg, budget)
        path.unlink()
        return actor, arrays

    def _verify_counting_forward(self, arrays, game, cfg, model, tau, **kwargs):
        calls = []
        real_forward = shard_verification.forward

        def counting(*args, **kw):
            calls.append((kw.get("leaf", False), kw.get("measure_delta", True), args[4], len(args[3])))
            return real_forward(*args, **kw)

        with mock.patch.object(shard_verification, "forward", counting):
            out = verify_games(
                arrays, game, cfg, lambda _: model, {}, check_level="normal", tau_play=tau,
                rng=np.random.default_rng(7), **kwargs,
            )
        return (*out, calls)

    def assert_same_batches(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for a, b in zip(expected, actual, strict=True):
            self.assertEqual(a is None, b is None)
            if a is None:
                continue
            self.assertEqual(a.keys(), b.keys())
            for field in a:
                x, y = a[field], b[field]
                if isinstance(x, np.ndarray):
                    self.assertEqual(x.dtype, y.dtype, field)
                    np.testing.assert_array_equal(x, y, err_msg=field)
                else:
                    self.assertEqual(x, y, field)

    def test_deferred_audit_keeps_training_rows_bitwise_and_skips_neural_audit(self):
        for game in (self.game, XiangqiGame(max_moves=20), Go9Game(max_moves=16)):
            with self.subTest(game=game.name):
                cfg = _mini_cfg(n_parallel_sp=1)
                cfg.use_proof_bounds = game.name != "go9"
                cfg.promote_voluntary_end_fast = True
                actor, arrays = self._bf16_shard(game, cfg, 512)
                low = {"float32": 0, "bfloat16": 1, "float16": 2}
                self.assertIn(low["bfloat16"], arrays["steps"]["precision"])
                tau = actor.resolve_tau_play()
                b_full, d_full, v_full, s_full, c_full = self._verify_counting_forward(arrays, game, cfg, actor.model, tau)
                b_def, d_def, v_def, s_def, c_def = self._verify_counting_forward(
                    arrays, game, cfg, actor.model, tau, audit=False
                )
                self.assertIsNone(s_full["numeric_error"], s_full)
                self.assertIsNone(s_def["numeric_error"], s_def)
                self.assert_same_batches(b_full, b_def)
                self.assertGreater(len(b_def), 0)
                self.assertEqual(d_full, d_def)
                for key in ("evals_verified", "games_verified", "outcomes"):
                    self.assertEqual(v_full[key], v_def[key], key)
                for key in ("rows_submitted", "duplicates", "sp_steps", "sp_fast_steps", "root_evals", "leaf_evals",
                            "sp_lengths", "replay_games", "sp_end_pieces"):
                    self.assertEqual(s_full[key], s_def[key], key)
                # Only the evaluator's part is gone: no leaf trees, re-searches or spot checks.
                self.assertGreater(s_full["spotcheck_moves"], 0)
                self.assertGreater(sum(n for leaf, *_ , n in c_full if leaf), 0)
                self.assertEqual(sum(n for leaf, *_, n in c_def if leaf), 0)
                self.assertEqual((s_def["verify_tree_sec"], s_def["verify_research_sec"]), (0.0, 0.0))
                self.assertEqual((s_def["spotcheck_moves"], s_def["trees_recomputed"], s_def["verify_leaf_positions"]), (0, 0, 0))
                probed = Counter()
                for leaf, measure, precision, n in c_def:
                    if measure and not leaf:
                        probed[precision] += n
                self.assertTrue(probed, "a deferred audit must still measure the low-precision delta")
                self.assertLessEqual(max(probed.values()), shard_verification.DEFERRED_DELTA_PROBE_ROOTS)
                self.assertNotIn("float32", probed)
                if game.name == "xiangqi":
                    self.assertTrue(hasattr(game._core, "xiangqi_verify_trees_fast"))
                print(f"[deferred] {game.name} rows={s_def['rows_submitted']} probed={dict(probed)} "
                      f"forward_full={s_full['verify_forward_sec']:.3f}s forward_deferred={s_def['verify_forward_sec']:.3f}s "
                      f"tree_full={s_full['verify_tree_sec']:.3f}s")

    def test_deferred_audit_measures_delta_so_valid_low_precision_roots_pass(self):
        cfg = _mini_cfg(n_parallel_sp=1)
        actor, arrays = self._bf16_shard(self.game, cfg, 400)
        tau = actor.resolve_tau_play()
        real_forward = shard_verification.forward

        def device_noise(game, cfg_, model, states, precision, **kw):
            # CPU replays the actor's bfloat16 roots exactly; a GPU does not. Model that: low-precision root
            # outputs drift by 0.2 in value, and the measured float32 spread (delta) covers it.
            out = real_forward(game, cfg_, model, states, precision, **kw)
            if precision == "float32":
                return out
            if kw.get("measure_delta", True):
                return [(lp, raw, draw, 1.0) for lp, raw, draw, _ in out]
            if kw.get("leaf", False):
                return out
            return [(lp, raw + 0.2, draw, delta) for lp, raw, draw, delta in out]

        steps = arrays["steps"]
        low_roots = int(((steps["mode"] != 0) & (steps["precision"] != 0)).sum())
        self.assertGreater(low_roots, shard_verification.DEFERRED_DELTA_PROBE_ROOTS)
        with mock.patch.object(shard_verification, "forward", device_noise):
            reference, *_, ref_stats = verify_games(
                arrays, self.game, cfg, lambda _: actor.model, {}, check_level="normal", tau_play=tau,
                rng=np.random.default_rng(7),
            )
            self.assertIsNone(ref_stats["numeric_error"], ref_stats)
            measured = {}
            for probe in (shard_verification.DEFERRED_DELTA_PROBE_ROOTS, 0):
                with mock.patch.object(shard_verification, "DEFERRED_DELTA_PROBE_ROOTS", probe):
                    b, _, _, stats, calls = self._verify_counting_forward(
                        arrays, self.game, cfg, actor.model, tau, audit=False
                    )
                self.assertIsNone(stats["numeric_error"], (probe, stats))
                self.assert_same_batches(reference, b)
                measured[probe] = sum(n for leaf, m, precision, n in calls if m and not leaf and precision != "float32")
        # One small probe batch is enough; without it the first pass meets a zero delta, rejects the drift and
        # re-measures every low-precision root before accepting the shard.
        self.assertEqual(measured[shard_verification.DEFERRED_DELTA_PROBE_ROOTS], shard_verification.DEFERRED_DELTA_PROBE_ROOTS)
        self.assertEqual(measured[0], low_roots)

    def test_evaluator_audit_counts_without_rows(self):
        cfg = _mini_cfg(n_parallel_sp=1)
        actor, arrays = self._bf16_shard(self.game, cfg, 400)
        tau = actor.resolve_tau_play()
        b_full, d_full, v_full, s_full, c_full = self._verify_counting_forward(arrays, self.game, cfg, actor.model, tau)
        b_eval, d_eval, v_eval, s_eval, c_eval = self._verify_counting_forward(
            arrays, self.game, cfg, actor.model, tau, collect_outputs=False
        )
        self.assertEqual(b_eval, [])
        self.assertEqual(s_eval["replay_games"], [])
        self.assertEqual(d_full, d_eval)
        self.assertEqual(v_full, v_eval)
        self.assertIsNotNone(v_eval["log_e"])
        for key in ("rows_submitted", "duplicates", "numeric_error", "spotcheck_moves", "trees_recomputed",
                    "verify_leaf_positions", "sp_lengths", "root_evals"):
            self.assertEqual(s_full[key], s_eval[key], key)
        self.assertEqual([c[:3] for c in c_full], [c[:3] for c in c_eval])

    def test_deferred_ingest_and_sidecar_audit_share_shard_checks(self):
        actor = self.worker(budget=300)
        path = actor.run_one_shard()
        with np.load(path, allow_pickle=False) as z:
            payload = dict(z)
        meta = json.loads(payload["meta_json"].tobytes())
        lease = dict(
            shard_id="s1", model_round=1, model_rounds=[1], producer_epoch=meta["epoch"], target_evals=300,
            rows_count=meta["rows"], evals_spent=meta["evals"], check_level="normal", config_overrides={},
        )
        kept = Path(self.tmp.name) / "kept.npz"
        shutil.copy(path, kept)
        path.unlink()
        models = {int(p.stem.split("_")[1]): p for p in self.spool.models_dir.glob("round_*.*") if p.suffix != ".json"}
        self.assertIn(1, models)

        verdicts = {}
        for audit in (None, "deferred"):
            name = "shard_r00001_hub_0000.npz"
            shutil.copy(kept, self.spool.incoming_dir / name)
            buf = RootReplayBuffer(1024, self.game.n_cells, self.game.n_actions, store_intra=self.cfg.intra_tree_policy)
            result = ingest_shards_for_round(
                self.spool.root, buf=buf, game_name=self.game.name, game=self.game, cfg=self.cfg, current_round=2,
                target_evals=300, max_model_lag_rounds=4, traj_counter_start=0, verify_models=models,
                shard_inputs={name: {**lease, **({"audit": audit} if audit else {})}},
                verification_model=lambda _: actor.model,
            )
            (v,) = result["shard_verdicts"]
            self.assertEqual(v["outcome"], "ingested", v)
            verdicts[audit] = (v, result, buf.total_rows_added)
        (inline, inline_out, inline_rows), (deferred, deferred_out, deferred_rows) = verdicts[None], verdicts["deferred"]
        self.assertIsNotNone(inline["log_e"])
        self.assertIsNone(deferred["log_e"])
        self.assertEqual(inline_rows, deferred_rows)
        self.assertEqual(inline_out["n_trajs_added"], deferred_out["n_trajs_added"])
        self.assertEqual((deferred_out["verify_tree_sec"], deferred_out["trees_recomputed"]), (0.0, 0))
        self.assertGreater(inline_out["trees_recomputed"], 0)
        for key in ("evals_verified", "games_verified", "outcomes", "games_skipped"):
            self.assertEqual(inline[key], deferred[key], key)

        shard = {**lease, "path": str(kept)}
        audited = audit_shards_for_task(
            [shard], game=self.game, game_name=self.game.name, cfg_for_shard=lambda *_: self.cfg,
            verify_models=models, load_model=lambda _: actor.model,
        )
        (v,) = audited["shard_verdicts"]
        self.assertEqual((v["outcome"], v["reason_code"]), ("ingested", None), v)
        self.assertIsNotNone(v["log_e"])
        self.assertGreater(audited["verify_tree_sec"], 0.0)
        for key in ("evals_verified", "games_verified", "outcomes"):
            self.assertEqual(inline[key], v[key], key)
        # Side-effect free: the input stays, nothing is spooled or quarantined.
        self.assertTrue(kept.is_file())
        self.assertEqual(list(self.spool.incoming_dir.glob("*")), [])
        self.assertFalse(any(self.spool.root.glob("quarantine/**/*.npz")))

        tampered = Path(self.tmp.name) / "tampered.npz"
        games = payload["games"].copy()
        games["result"][0] = 5
        np.savez(tampered, **{**payload, "games": games})
        garbage = Path(self.tmp.name) / "garbage.npz"
        garbage.write_bytes(b"not a zip archive at all")
        late = audit_shards_for_task(
            [shard, {**shard, "shard_id": "s2", "path": str(tampered)}, {**shard, "shard_id": "s3", "path": str(garbage)}],
            game=self.game, game_name=self.game.name, cfg_for_shard=lambda *_: self.cfg,
            verify_models={}, load_model=lambda _: actor.model,
        )["shard_verdicts"]
        self.assertEqual([(x["shard_id"], x["outcome"], x["reason_code"]) for x in late],
                         [("s1", "rejected", "stale"), ("s2", "rejected", "stale"), ("s3", "rejected", "corrupt")])
        (bad,) = audit_shards_for_task(
            [{**shard, "path": str(tampered)}], game=self.game, game_name=self.game.name,
            cfg_for_shard=lambda *_: self.cfg, verify_models=models, load_model=lambda _: actor.model,
        )["shard_verdicts"]
        self.assertEqual((bad["outcome"], bad["reason_code"], bad["games_verified"]), ("rejected", "violation", 0))

    def test_numeric_rejection_keeps_the_verification_work_it_measured(self):
        actor = self.worker(budget=250)
        path = actor.run_one_shard()
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta_json"].tobytes())
        lease = dict(
            shard_id="s1", model_round=1, model_rounds=[1], producer_epoch=meta["epoch"], target_evals=250,
            rows_count=meta["rows"], evals_spent=meta["evals"], check_level="normal", config_overrides={},
        )
        models = {int(p.stem.split("_")[1]): p for p in self.spool.models_dir.glob("round_*.*") if p.suffix != ".json"}
        # Weights that differ from the producer's: the replay holds, the network outputs do not.
        other = _build_gumbel_model_and_eval(self.game, self.cfg, self.device)[0].eval()
        other.load_state_dict(actor.model.state_dict())
        with torch.no_grad():
            for p in other.parameters():
                p.add_(0.05 * torch.randn_like(p))
        kept = Path(self.tmp.name) / "numeric.npz"
        shutil.copy(path, kept)
        path.unlink()
        cost_keys = ("verify_forward_sec", "verify_tree_sec", "verify_research_sec", "spotcheck_moves")

        audited = audit_shards_for_task(
            [{**lease, "path": str(kept)}], game=self.game, game_name=self.game.name,
            cfg_for_shard=lambda *_: self.cfg, verify_models=models, load_model=lambda _: other,
            rng=np.random.default_rng(5),
        )
        (v,) = audited["shard_verdicts"]
        self.assertEqual((v["outcome"], v["reason_code"]), ("rejected", "numeric"), v)
        for key in cost_keys:
            self.assertGreater(audited[key], 0, (key, audited))
        self.assertNotIn("verify_forward_sec", v, "timings are not part of the verdict sent to the Hub")

        name = "shard_r00001_hub_0000.npz"
        shutil.copy(kept, self.spool.incoming_dir / name)
        buf = RootReplayBuffer(1024, self.game.n_cells, self.game.n_actions, store_intra=self.cfg.intra_tree_policy)
        ingested = ingest_shards_for_round(
            self.spool.root, buf=buf, game_name=self.game.name, game=self.game, cfg=self.cfg, current_round=2,
            target_evals=250, max_model_lag_rounds=4, traj_counter_start=0, verify_models=models,
            shard_inputs={name: lease}, verification_model=lambda _: other,
        )
        (v,) = ingested["shard_verdicts"]
        self.assertEqual((v["outcome"], v["reason_code"]), ("rejected", "numeric"), v)
        self.assertEqual((ingested["shards_consumed"], buf.total_rows_added), (0, 0))
        for key in cost_keys:
            self.assertGreater(ingested[key], 0, (key, ingested))

    def test_every_row_field(self):
        cfg, game = self.cfg, self.game
        cfg.train_fast_value_field = True
        cfg.enable_aux_heads = True
        cfg.opp_policy_weight = 0.1
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        emitted = []
        records = []
        collect_gumbel_selfplay_batch(
            game,
            cfg,
            self.model,
            self.device,
            None,
            [_new_sp_slot(game.initial_state(), 0)],
            target_evals=220,
            tau_play=cfg.tau_play_start,
            tau_m=1.0,
            rng=np.random.default_rng(44),
            model_round=1,
            out_records=records,
            emit_trajectory=emitted.append,
        )
        self.assertGreater(len(emitted), 1)
        arrays = encode({}, records)
        batches, _, _, _ = verify_games(
            arrays,
            game,
            cfg,
            lambda _: self.model,
            {},
            check_level="high",
            tau_play=cfg.tau_play_start,
            rng=np.random.default_rng(55),
        )
        for original, batch in zip(emitted, batches, strict=True):
            for field, expected in original["batch"].items():
                np.testing.assert_array_equal(batch[field], expected, err_msg=field)

    def test_selfplay_and_shard_wdl_targets(self):
        cfg, game = self.cfg, self.game
        cfg.value_bins = 3
        cfg.value_td_lambda = 0.375
        model = _build_gumbel_model_and_eval(game, cfg, self.device)[0].eval()
        with torch.no_grad():
            model.v_head.bias.copy_(torch.tensor([-1.0, 2.0, 1.0]))
        for mode in ("mix50", "vmix", "truncate_fast_boot", "td_lambda_full"):
            for keep_fast in (False, True):
                with self.subTest(mode=mode, keep_fast=keep_fast):
                    cfg.value_target_mode = mode
                    cfg.train_fast_value_field = keep_fast
                    emitted, records = [], []
                    collect_gumbel_selfplay_batch(
                        game, cfg, model, self.device, None, [_new_sp_slot(game.initial_state(), 0)],
                        target_evals=None, tau_play=cfg.tau_play_start, tau_m=1.0,
                        rng=np.random.default_rng(44), model_round=1,
                        out_records=records, emit_trajectory=emitted.append,
                    )
                    batches, _, _, stats = verify_games(
                        encode({}, records), game, cfg, lambda _: model, {}, check_level="normal",
                        tau_play=cfg.tau_play_start, rng=np.random.default_rng(55),
                    )
                    self.assertIsNone(stats["numeric_error"])
                    (local,), (replayed,) = emitted, batches
                    sl, term = local["slot"], float(local["terminal"])
                    full = np.asarray(sl["is_full"])
                    self.assertTrue(full.any() and not full.all())
                    draw_term = float(term == 0.0)
                    if mode == "mix50":
                        # Reference the original float64 row formulas independently of the helper.
                        signed = np.where(np.arange(len(full), 0, -1) % 2 == 0, term, -term)
                        vmix = np.asarray(sl["vmix"], dtype=np.float64)
                        cap = np.minimum(sl["draw_raw"], np.maximum(0.0, 1.0 - np.abs(vmix)))
                        vs = np.where(full, 0.5 * signed + 0.5 * vmix, signed)
                        ds = np.where(full, 0.5 * draw_term + 0.5 * cap, draw_term)
                    else:
                        vs, ds = _compute_consistent_traj_wdl(
                            term, draw_term, full, sl["vmix"], sl["vraw"], sl["draw_raw"],
                            mode=mode, td_lambda=cfg.value_td_lambda,
                        )
                    for key, target in (("vs", vs), ("draw_probs", ds)):
                        expected = np.float32(target if keep_fast else target[full])
                        for batch in (local["batch"], replayed):
                            np.testing.assert_array_equal(batch[key].view(np.uint32), expected.view(np.uint32))

    def test_inconsistent_records_never_enter_buffer(self):
        actor = self.worker()
        p = actor.run_one_shard()
        with np.load(p, allow_pickle=False) as z:
            payload = dict(z)
        p.unlink()
        meta = json.loads(payload["meta_json"].tobytes())

        def modify(label, field, edit, outcome="violation"):
            with self.subTest(label=label):
                copy = payload[field].copy()
                if field == "meta_json":
                    m = dict(meta)
                    edit(m)
                    copy = np.frombuffer(json.dumps(m).encode(), np.uint8)
                else:
                    edit(copy)
                path = self.spool.incoming_dir / "changes.npz"
                np.savez(path, **{**payload, field: copy})
                (v,) = self.ingest(self.game, self.cfg)
                self.assertEqual((v["outcome"], v["reason_code"]), ("rejected", outcome), v)
                self.assertEqual((v["games_verified"], v["evals_verified"]), (0, 0))

        modify("move", "moves", lambda a: a.__setitem__(0, 65535))
        for field, value in (("rule", 2), ("start", 4), ("result", 5)):
            modify(field, "games", lambda a: a[field].__setitem__(0, value))
        modify("round", "rounds", lambda a: a.__setitem__(-1, 9))
        modify("root Q range", "root_q", lambda q: q.__setitem__(0, 1.25))
        modify("root Q finite", "root_q", lambda q: q.__setitem__(0, np.nan))
        modify("policy", "policies", lambda p: p.__setitem__(0, -0.01))
        modify("illegal support", "steps", lambda s: s["pi_size"].__setitem__(0, self.game.n_actions))
        fi = np.flatnonzero(payload["steps"]["mode"])[0]
        modify("value", "steps", lambda s: s["value"].__setitem__(fi, 2.0))
        modify("nonfinite", "policies", lambda a: a.__setitem__(0, float("nan")))
        modify("excess spend", "meta_json", lambda m: m.update(evals=10**8))
        modify("tree visits", "edges", lambda a: a["visits"].__setitem__(0, 123))
        for bad in (payload["moves"].astype(float), payload["moves"].reshape(1, -1)):
            np.savez(self.spool.incoming_dir / "shape.npz", **{**payload, "moves": bad})
            self.assertEqual(self.ingest(self.game, self.cfg)[0]["reason_code"], "violation")
        with zipfile.ZipFile(self.spool.incoming_dir / "oversize.npz", "w", compression=zipfile.ZIP_DEFLATED) as z:
            for k in DTYPES:
                z.writestr(
                    k + ".npy", bytes(limits(self.game, self.cfg, 8)[1][k] + 1) if k == "meta_json" else b""
                )
        self.assertIn("exceeds", self.ingest(self.game, self.cfg, target=8)[0]["reason"])
        path = self.spool.incoming_dir / "repeat.npz"
        recent = {}
        np.savez(path, **payload)
        self.assertEqual(self.ingest(self.game, self.cfg, recent)[0]["outcome"], "ingested")
        np.savez(path, **payload)
        (replay,) = self.ingest(self.game, self.cfg, recent)
        self.assertIn("duplicate", replay["reason"])
        self.assertEqual(
            (replay["outcome"], replay["evals_verified"], replay["games_verified"], replay["log_e"]),
            ("ingested", 0, 0, None),
        )
        doubled = {**meta, "n_trajs_added": 2 * meta["n_trajs_added"], "rows": 2 * meta["rows"]}
        np.savez(
            path,
            **{
                k: np.concatenate((v, v))
                if k != "meta_json"
                else np.frombuffer(json.dumps(doubled).encode(), np.uint8)
                for k, v in payload.items()
            },
        )
        self.assertIn("duplicate", self.ingest(self.game, self.cfg)[0]["reason"])

    def test_exchangeable_ranks(self):
        rng = np.random.default_rng(31)
        p = [rank_p(rng.integers(5, size=16), rng, two_sided=True) for _ in range(1000)]
        hist = np.histogram(p, np.arange(11) / 10)[0]
        self.assertLess(np.sum((hist - 100) ** 2 / 100), 21.666)  # chi-squared(9), 99th percentile
        mean = np.mean([p_to_e(x) for x in p])
        # Finite random samples fluctuate around their expectation. The exact
        # mean under the exchangeable null is the integral of the calibrator.
        self.assertEqual(0.75 / (1 - 0.25), 1)
        self.assertLess(abs(mean - 1), 3 * math.sqrt((0.75**2 / 0.5 - 1) / len(p)))
        print(f"[verification] rank trials=1000 bins={hist.tolist()} mean_e={mean:.6f}")

    def test_short_shard_sampling_and_continued_games(self):
        cfg, g = self.cfg, self.game
        cfg.n_evals_full = 4
        cfg.n_parallel_sp = 2
        cfg.p_full_search = 0.5
        cfg.rgsc_prob = 1.0
        cfg.random_opening_prob = 1.0
        cfg.random_opening_max_plies = 2
        samples, by_stream, cusum_max = [], [], 0.0
        mixed = skips = empty = rgsc = 0
        for seed in range(12):
            recent = {}
            generator = np.random.default_rng(900 + seed)
            actor = self.worker(budget=4)
            actor.rng = np.random.default_rng(280 + seed)
            models = {1: actor.model}
            statistic = 0.0
            costs = []
            for seq in range(60):
                if seq == 30:
                    first = deepcopy(actor.model)
                    self.worker(round_idx=2, budget=4)
                    actor.maybe_reload_model()
                    models = {1: first, 2: actor.model}
                path = actor.run_one_shard()
                meta, arrays = read_shard(path, g, cfg, 4)
                path.unlink()
                if not len(arrays["games"]):
                    empty += 1
                    costs.append(1.0)
                    continue
                _, digests, verdict, stats = verify_games(
                    arrays,
                    g,
                    cfg,
                    models.__getitem__,
                    recent,
                    check_level="normal",
                    tau_play=actor.resolve_tau_play(),
                    rng=generator,
                )
                self.assertIsNone(stats["numeric_error"], stats)
                recent.update(dict.fromkeys(digests))
                mixed += int(len(meta["model_rounds"]) > 1)
                rgsc += int((arrays["games"]["source"] == 4).sum())
                skips += stats["duplicates"]
                e = math.exp(verdict["log_e"] or 0.0)
                costs.append(e)
                samples.append(e)
                statistic = max(0.0, statistic) + math.log(e)
                cusum_max = max(cusum_max, statistic)
            by_stream.append(np.mean(costs))
        mean = np.mean(by_stream)
        ci = 2.201 * np.std(by_stream, ddof=1) / math.sqrt(len(by_stream))
        print(
            f"[short shards] total=720 empty={empty} nonempty={len(samples)} cross_round={mixed} rgsc={rgsc} "
            f"duplicates={skips} mean_e={mean:.6f} cluster95=({mean - ci:.6f},{mean + ci:.6f}) "
            f"nonempty_mean={np.mean(samples):.6f} max_CUSUM={cusum_max:.5f}"
        )
        self.assertGreater(mixed, 0)
        self.assertGreater(rgsc, 0)
        self.assertGreater(empty, 360)
        self.assertLessEqual(mean - ci, 1.0)
        self.assertLess(cusum_max, math.log(1e6))

    def test_complete_tasks_preserve_game_length_distribution(self):
        cfg = self.cfg
        cfg.n_parallel_sp = 8
        cfg.rgsc_prob = 0
        actor = self.worker(budget=160)
        actor.maybe_reload_model()
        # Independent games with the same opening and search policy, all started at once.
        slots, _ = actor._open_games(256, complete=True)
        reference = []
        collect_gumbel_selfplay_batch(
            self.game, cfg, actor.eval_model, self.device, actor.amp_dtype, slots, target_evals=None,
            tau_play=actor.resolve_tau_play(), tau_m=1.0, rng=actor.rng, emit_trajectory=lambda t: reference.append(t["abs_len"]),
        )
        self.assertEqual((len(slots), len(reference)), (0, 256))
        lengths = []
        estimated = None
        while len(lengths) < len(reference):
            path, estimated = actor.run_complete_shard(estimated)
            meta, arrays = read_shard(path, self.game, cfg, 160, complete=True)
            self.assertEqual(meta["model_rounds"], [1])
            lengths.extend(arrays["games"]["length"].tolist())
            path.unlink()
        support = np.unique(reference + lengths)
        cdf = lambda x: np.searchsorted(np.sort(x), support, side="right") / len(x)
        distance = float(np.max(abs(cdf(reference) - cdf(lengths))))
        critical = math.sqrt(-math.log(0.01 / 2) / 2 * (1 / len(reference) + 1 / len(lengths)))
        self.assertGreater(len(support), 2)
        self.assertLess(distance, critical)
        print(f"[complete lengths] n={len(lengths)}/{len(reference)} means={np.mean(lengths):.3f}/{np.mean(reference):.3f} KS={distance:.4f} critical={critical:.4f}")

    def test_hub_root_limit_counts_actual_full_searches(self):
        actor = self.worker(budget=100)
        actor.maybe_reload_model()
        path, _ = actor.run_complete_shard(20)
        meta, data = read_shard(path,self.game,self.cfg,100,complete=True)
        full = data["steps"][data["steps"]["mode"] != 0][:1]
        self.assertEqual(len(full),1)
        data["steps"] = np.repeat(full,65537)
        meta["rows"] = 1
        np.savez(path, meta_json=np.frombuffer(json.dumps(meta).encode(),np.uint8), **data)
        with self.assertRaisesRegex(ValueError,"65536 full-search roots"):
            read_shard(path,self.game,self.cfg,100000,complete=True)

    def test_regret_restart_uses_previous_round_as_fixed_opening(self):
        cfg = self.cfg
        cfg.rgsc_prob = 1
        cfg.n_parallel_sp = 8
        actor = self.worker(budget=1500)
        actor.maybe_reload_model()
        _, cost = actor.run_complete_shard(None)
        self.assertGreaterEqual(actor.rgsc_pool.valid_count(), 32)
        self.worker(round_idx=18, budget=1500)
        actor.maybe_reload_model()
        path, _ = actor.run_complete_shard(cost)
        meta, arrays = read_shard(path, self.game, cfg, 1500, complete=True)
        self.assertEqual(meta["model_rounds"], [18])
        offset = 0
        for g in arrays["games"]:
            self.assertEqual(g["source"], 4)
            n, start = int(g["length"]), int(g["start"])
            rounds = arrays["rounds"][offset:offset + n]
            self.assertTrue((rounds[:start] == -1).all())
            self.assertTrue((rounds[start:] == 18).all())
            offset += n

    def test_numeric_and_statistical_evidence(self):
        rng = np.random.default_rng(300)
        p = rng.uniform(size=(500_000, 2))
        rank_e = p_to_e(p).mean(axis=1)
        bernoulli = np.where(rng.uniform(size=len(p)) < 0.01, 50.0, 0.5 / 0.99)
        evidence = (2 * rank_e + bernoulli) / 3
        c = high = stops = 0
        for log_e in np.log(evidence):
            c = log_e + max(0, c)
            high = max(c, high)
            if c >= math.log(1e6):
                stops += 1
                c = 0
        self.assertLess(abs(rank_e.mean() - 1), 0.004)
        self.assertLess(abs(evidence.mean() - 1), 0.008)
        print(
            f"[synthetic] n={len(p)} mean_rank_e={rank_e.mean():.6f} mean_combined={evidence.mean():.6f} "
            f"numeric_frequency={np.mean(bernoulli == 50):.6f} alerts={stops} max_CUSUM={high:.5f}"
        )
        actor = self.worker(budget=250)
        p = actor.run_one_shard()
        _, arrays = read_shard(p, self.game, self.cfg, 250)
        other = _build_gumbel_model_and_eval(self.game, self.cfg, self.device)[0].eval()
        other.load_state_dict(actor.model.state_dict())
        st = self.game.initial_state()
        tok = torch.tensor(self.game.encode_tokens(st))[None]
        mask = torch.tensor(self.game.legal_mask(st))[None]
        optimizer = torch.optim.AdamW(other.parameters(), lr=0.01)
        for _ in range(3):
            out = other(tok, mask, tau=1.0)
            loss = -out["log_pi"][0, self.game.legal_actions(st)[0]] + (out["v"] - 0.7).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        c = 0.0
        for n in range(1, 20):
            next_path = actor.run_one_shard()
            _, arrays = read_shard(next_path, self.game, self.cfg, 250)
            next_path.unlink()
            _, _, verdict, stats = verify_games(
                arrays, self.game, self.cfg, lambda _: other, {}, check_level="normal", tau_play=0.35, rng=rng
            )
            self.assertIsNotNone(stats["numeric_error"])
            c = max(0.0, c) + verdict["log_e"]
            if c >= math.log(1e6):
                break
        self.assertGreaterEqual(c, math.log(1e6))
        self.assertGreater(n, 1)
        print(f"[wrong weights] threshold crossed after {n} numeric rejections, CUSUM={c:.4f}")
        # Replace one real full-search policy and mixed value with its actual network prior and raw value.
        from minimax_flow.shard_verification import unpack_games

        game_records = unpack_games(arrays, self.game, self.cfg)
        offset = index = 0
        for steps, *_ in game_records:
            for _, st, _, _, mode, precision, edges, inode, pi, inner, _, _, _ in steps:
                if mode and len(edges) > 0 and len(pi) > 1:
                    lp, v, _, _ = forward(self.game, self.cfg, actor.model, [st], precision)[0]
                    changed = {k: arr.copy() for k, arr in arrays.items()}
                    changed["policies"][offset : offset + len(pi)] = np.exp(lp) / np.exp(lp).sum()
                    changed["steps"]["value"][index] = v
                    _, _, _, found = verify_games(
                        changed,
                        self.game,
                        self.cfg,
                        lambda _: actor.model,
                        {},
                        check_level="high",
                        tau_play=0.35,
                        rng=rng,
                    )
                    if found["numeric_error"]:
                        return
                offset += len(pi) + len(inner)
                index += 1
        self.fail("submitted prior was never distinguished from searched policy")

    def test_repeated_real_search_ranks(self):
        from minimax_flow.shard_verification import search_p

        rng = np.random.default_rng(591)
        initial = self.game.initial_state()
        roots = [initial, self.game.step(initial, self.game.legal_actions(initial)[0])]
        p_values = []
        evidence = 0.0
        detected = None
        from minimax_flow.shard_verification import fast_p

        for i in range(384):
            st = roots[i % 2]
            actions, pi, v, _ = gumbel_search_batch(
                self.game,
                [st],
                self.model,
                self.device,
                n_evals_per_root=self.cfg.n_evals_full,
                max_considered_actions=self.cfg.max_considered_actions,
                c_visit=self.cfg.c_visit,
                c_scale=self.cfg.c_scale,
                seed=int(rng.integers(1, 2**31)),
            )
            p = search_p(
                self.game,
                self.cfg,
                self.model,
                st,
                actions[0],
                pi[0],
                v[0],
                rng,
                "float32",
                delta=0.0,
                policy_factor=1.0,
            )
            p_values.append(p)
            # An intentionally biased statistical channel: on each draw submit the least likely
            # legal fast action instead of sampling from the specified categorical distribution.
            lp = np.log(np.array([0.9985, 0.0005, 0.0005, 0.0005]))
            bad = fast_p(
                self.game,
                self.cfg,
                initial,
                self.game.legal_actions(initial)[1],
                0,
                lp,
                1.0,
                rng,
                0,
            )
            evidence = max(0, evidence) + math.log((p_to_e(bad) + 0.5 / 0.99) / 2)
            if detected is None and evidence >= math.log(1e6):
                detected = i + 1
        p = np.sort(p_values)
        ks = max(
            np.max(np.arange(1, len(p) + 1) / len(p) - p),
            np.max(p - np.arange(len(p)) / len(p)),
        )
        self.assertLess(ks, 1.63 / math.sqrt(len(p)))
        self.assertIsNotNone(detected)
        print(
            f"[real search] trials={len(p)} KS={ks:.6f} mean_e={np.mean(p_to_e(p)):.6f} "
            f"biased_fast_detected={detected}"
        )

    def test_constant_value_search_ranks_numerical_ties_uniformly(self):
        from minimax_flow.shard_verification import search_p, tolerance

        rng = np.random.default_rng(4229)
        with torch.no_grad():
            for param in self.model.parameters():
                param.zero_()
        state = self.game.initial_state()
        legal = self.game.legal_actions(state)
        resolution = tolerance(0.0, self.cfg, torch.float32)
        pvals = []
        wrong = []
        for _ in range(320):
            actions, pi, values, _ = gumbel_search_batch(
                self.game,
                [state],
                self.model,
                self.device,
                n_evals_per_root=self.cfg.n_evals_full,
                max_considered_actions=self.cfg.max_considered_actions,
                c_visit=self.cfg.c_visit,
                c_scale=self.cfg.c_scale,
                seed=int(rng.integers(2**31 - 1)),
            )
            near = pi[0].copy()
            near[legal[0]] += resolution / 4
            near[legal[1]] -= resolution / 4
            pvals.append(
                search_p(
                    self.game,
                    self.cfg,
                    self.model,
                    state,
                    actions[0],
                    near,
                    values[0],
                    rng,
                    "float32",
                    delta=0.0,
                    policy_factor=1.0,
                )
            )
            changed = np.zeros_like(near)
            changed[legal[0]] = 1
            wrong.append(
                search_p(
                    self.game,
                    self.cfg,
                    self.model,
                    state,
                    actions[0],
                    changed,
                    values[0],
                    rng,
                    "float32",
                    delta=0.0,
                    policy_factor=1.0,
                )
            )
        ordered = np.sort(pvals)
        ks = max(
            np.max(np.arange(1, len(ordered) + 1) / len(ordered) - ordered),
            np.max(ordered - np.arange(len(ordered)) / len(ordered)),
        )
        self.assertLess(ks, 1.63 / np.sqrt(len(ordered)))
        self.assertLessEqual(max(wrong), 1 / 16)
        print(
            "[tied search]",
            np.histogram(pvals, bins=np.linspace(0, 1, 11))[0].tolist(),
            "KS",
            float(ks),
            "wrong <= 1/16",
            len(wrong),
        )

    def test_self_check_recalibrates_current_weights_and_keeps_five_failure_records(self):
        from minimax_flow.device_check import check_device, DeviceCheckFailed, tolerance
        g, model = self.game, self.model
        states = []
        state = g.initial_state()
        for _ in range(4):
            states.append(state)
            state = g.step(state,g.legal_actions(state)[0])
        tok = torch.tensor(np.stack([g.encode_tokens(s) for s in states]))
        masks = torch.tensor(np.stack([g.legal_mask(s) for s in states]))
        def predictions():
            with torch.no_grad():
                high = model(tok,masks,tau=0.25)
                with torch.autocast("cpu",dtype=torch.float16):
                    low = model(tok,masks,tau=0.25)
            delta = max((high["log_pi"][masks]-low["log_pi"][masks]).abs().max().item(),
                        (high["v"]-low["v"]).abs().max().item())
            rows = [(t.numpy(),m.numpy(),0.25,torch.float16,lp[m].float().numpy(),v.item())
                    for t,m,lp,v in zip(tok,masks,low["log_pi"],low["v"])]
            return rows, delta
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter is model.place_head.weight or parameter is model.v_head.weight:
                    parameter.zero_()
        first, delta0 = predictions()
        check_device(first,model,self.cfg)
        with torch.no_grad():
            model.place_head.weight.normal_(0,1.0)
            model.v_head.weight.normal_(0,0.15)
        second, delta1 = predictions()
        self.assertGreater(delta1,tolerance(delta0,self.cfg,torch.float16))
        check_device(second,model,self.cfg)
        corrupted = list(second)
        corrupted[0] = (*second[0][:-1], second[0][-1]+1)
        measured = {}
        with self.assertLogs("minimax_flow.device_check", level="WARNING"):
            check_device(corrupted, model, self.cfg, measure=measured.update)
        self.assertEqual(measured["self_check_outliers"], 1)
        corrupted[1] = (*second[1][:-1], second[1][-1]+1)
        with self.assertRaisesRegex(DeviceCheckFailed,"device_self_check_failed v") as caught:
            check_device(corrupted,model,self.cfg)
        path = Path(self.tmp.name)/"model.pt"
        torch.save(model.state_dict(),path)
        logs = path.parent/"logs"
        for _ in range(6):
            saved=caught.exception.save(logs,dict(kind="self_play_batch",model_round=2,run={"id":"test"}),path)
        self.assertEqual(len(list(logs.iterdir())),5)
        self.assertLessEqual(saved.stat().st_size,512*1024)
        with np.load(saved,allow_pickle=False) as record:
            m=json.loads(record["metadata"].tobytes())
            self.assertEqual(len(m["samples"]),4)
            self.assertEqual(len(m["model_raw_sha256"]),64)
            self.assertEqual(m["round"],2)
            self.assertIn("0_cpu_low_log_pi",record.files)
            np.testing.assert_array_equal(record["0_tokens"],tok[0].numpy())
            self.assertGreater(abs(record["0_gpu_value"]-record["0_cpu_value"]), 0.5)

    def test_self_check_failures_are_local(self):
        from minimax_flow.device_check import check_device, sample_roots, DeviceCheckFailed
        from minimax_flow.shard_verification import verifier_self_test, VerifierSelfTestFailed
        from minimax_flow.pb_bvw import GumbelSearchAgent
        from dataclasses import replace

        cfg = replace(self.cfg, d_model=36)
        model, _, _ = _build_gumbel_model_and_eval(self.game, cfg, self.device)
        model.eval()
        root = self.game.initial_state()
        with sample_roots() as samples:
            GumbelSearchAgent(self.game, model, self.device, budget_evals=2).select_action(root)
        self.assertEqual(len(samples), 1)
        check_device(samples, model, cfg)
        row = samples[0]
        with self.assertRaisesRegex(DeviceCheckFailed, "device_self_check_failed v"):
            check_device([(*row[:-1], float("nan"))], model, cfg)
        path = self.worker().run_one_shard()
        original = path.read_bytes()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(float("nan"))
        with self.assertRaisesRegex(VerifierSelfTestFailed, "verifier_self_test_failed"):
            verifier_self_test(self.game, cfg, model, self.device)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(self.spool.consumed_log.exists())
        self.assertFalse(self.spool.rejected_log.exists())

    def test_official_games_with_default_move_limits(self):
        for name in ("gomoku15_multirule", "xiangqi", "go9"):
            g = GAMES[name]
            cfg = _mini_cfg(n_parallel_sp=2)
            cfg.use_proof_bounds = name != "go9"
            cfg.promote_voluntary_end_fast = True
            actor = self.worker(g, cfg, budget=500)
            total = duplicate = 0
            recent = {}
            for _ in range(12):
                path = actor.run_one_shard()
                _, arrays = read_shard(path, g, cfg, 500)
                submitted = len(arrays["games"])
                (v,) = self.ingest(g, cfg, recent)
                self.assertEqual(v["outcome"], "ingested", v)
                total += submitted
                duplicate += v["games_skipped"]
                if total >= 4:
                    break
            self.assertGreaterEqual(total, 4)
            print(f"[official rules] {name} natural_duplicates={duplicate}/{total}")

    def test_random_record_damage_is_bounded(self):
        import resource
        from time import perf_counter

        actor = self.worker(budget=72)
        path = actor.run_one_shard()
        while True:
            with np.load(path, allow_pickle=False) as z:
                source = dict(z)
            if len(source["games"]):
                break
            path.unlink()
            path = actor.run_one_shard()
        original = path.read_bytes()
        buf = np.random.default_rng(1341)
        start = perf_counter()
        base_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        longest = 0.0
        counts = []
        for kind in ("file", "array"):
            rejected = accepted = 0
            for _ in range(2048):
                t = perf_counter()
                try:
                    if kind == "file":
                        changed = bytearray(original)
                        idx = int(buf.integers(len(changed)))
                        changed[idx] ^= int(buf.integers(1, 256))
                        path.write_bytes(changed)
                    else:
                        key = str(buf.choice(list(source)))
                        array = source[key].copy()
                        if not array.size:
                            continue
                        view = array.view(np.uint8)
                        idx = int(buf.integers(len(view)))
                        view[idx] ^= int(buf.integers(1, 256))
                        np.savez(path, **{**source, key: array})
                    _, arrays = read_shard(path, self.game, self.cfg, 72)
                    rounds = arrays["rounds"]
                    if np.any((rounds != -1) & (rounds != 1)):
                        raise ValueError("round absent from lease")
                    _, _, _, st = verify_games(
                        arrays,
                        self.game,
                        self.cfg,
                        lambda _: actor.model,
                        {},
                        check_level="normal",
                        tau_play=0.35,
                        rng=buf,
                    )
                    if st["numeric_error"]:
                        rejected += 1
                    else:
                        accepted += 1
                except (ValueError, zipfile.BadZipFile):
                    rejected += 1
                longest = max(longest, perf_counter() - t)
            self.assertGreater(rejected, 0)
            counts.append((kind, rejected, accepted))
        peak_delta = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base_mem
        unit = 1024 * 1024 if sys.platform == "darwin" else 1024
        print(
            f"[damage] {counts} elapsed={perf_counter() - start:.3f}s max_case={longest:.4f}s peak_RSS_change={peak_delta / unit:.2f}MiB"
        )
        for payload in (
            b"{}",
            b'{"schema_version":3,"tau_play":' + b"9" * 1500 + b"}",
            b"[" * 1500 + b"0" + b"]" * 1500,
        ):
            np.savez(path, **{**source, "meta_json": np.frombuffer(payload, np.uint8)})
            with self.assertRaises(ValueError):
                read_shard(path, self.game, self.cfg, 72)

    def test_partially_inconsistent_searches(self):
        from minimax_flow.shard_verification import unpack_games, SearchTree
        from small_exact.py_gumbel import _compute_v_mix_and_completed, _softmax_list

        rng = np.random.default_rng(821)
        cfg = self.cfg
        cfg.n_evals_full = 4
        cfg.p_full_search = 1.0
        actor = self.worker(budget=680)
        path = actor.run_one_shard()
        _, base = read_shard(path, self.game, cfg, 680)
        candidates = []
        index = offset = q_offset = full = 0
        seen = set()
        for steps, *_, digest in unpack_games(base, self.game, cfg):
            unique = digest not in seen
            seen.add(digest)
            for _, st, _, _, mode, precision, edges, _, pi, inner, value, _, supplied_q in steps:
                if mode and unique:
                    full += 1
                    tree = SearchTree(self.game, cfg, st, edges, cfg.n_evals_full)
                    root = tree.nodes[0]
                    if any(root.visits) and not all(root.visits):
                        lp, raw, _, _ = forward(self.game, cfg, actor.model, [st], precision)[0]
                        root.logits, root.pi_prior, root.v_raw = lp.tolist(), _softmax_list(lp.tolist()), raw
                        root.q_sum = [n * (0.45 if k % 2 else -0.45) for k, n in enumerate(root.visits)]
                        vm, predicted, _ = _compute_v_mix_and_completed(root, cfg.c_visit, cfg.c_scale, False)
                        if abs(vm - value) > 0.05:
                            changed_q = [root.q_sum[root.acts.index(a)]/n for p,a,_,n in edges.tolist() if p==0 and n]
                            candidates.append((index, offset, q_offset, np.array(predicted), vm, changed_q))
                index += 1
                offset += len(pi) + len(inner)
                q_offset += len(supplied_q)
        for rate in (0.05, 0.10):
            changed_n = math.ceil(rate * full)
            stats = []
            mixed = alarms = None
            c = 0.0
            for trial in range(64):
                arr = {**base, "steps": base["steps"].copy(), "policies": base["policies"].copy(), "root_q": base["root_q"].copy()}
                for n in rng.choice(len(candidates), changed_n, replace=False):
                    idx, pos, qpos, pi, v, q = candidates[n]
                    arr["root_q"][qpos:qpos+len(q)] = q
                    arr["steps"]["value"][idx] = v
                    arr["policies"][pos : pos + len(pi)] = pi
                _, _, verdict, s = verify_games(
                    arr, self.game, cfg, lambda _: actor.model, {}, check_level="normal", tau_play=0.35, rng=rng
                )
                self.assertEqual(s["trees_recomputed"],s["spotcheck_moves"])
                self.assertLessEqual(s["trees_recomputed"],64)
                stats.append(s["numeric_error"] is not None)
                c = max(c, 0.0) + verdict["log_e"]
                if c >= math.log(1e6) and alarms is None:
                    alarms = trial + 1
                    mixed = alarms - sum(stats)
            self.assertGreater(sum(stats), 0)
            self.assertIsNotNone(alarms)
            print(
                f"[partial] changed={changed_n}/{full} rate={rate:.0%} rejected={sum(stats)}/64 threshold={alarms} accepted_before_threshold={mixed}"
            )

    def test_local_topup_and_shards_share_restorable_fingerprints(self):
        from minimax_flow.pb_bvw import train_gumbel_az
        from minimax_flow.shard_records import game_fingerprint
        from shutil import copyfile

        g, cfg = self.game, self.cfg
        cfg.train_fast_value_field = True
        cfg.n_parallel_sp = 1
        rng = np.random.default_rng(145)
        openings = []
        while len(openings) < 2:
            st = g.initial_state()
            hist = []
            while g.terminal_value(st) is None:
                legal = g.legal_actions(st)
                a = int(rng.choice(legal))
                nxt = g.step(st, a)
                if len(legal) == 1 and g.terminal_value(nxt) is not None:
                    opens = (st, hist.copy())
                    if opens not in openings:
                        openings.append(opens)
                st = nxt
                hist.append(a)
        a, b = openings
        root = self.spool.root

        def learn(n, op, *, solo=False):
            return train_gumbel_az(
                g,
                cfg,
                seed=31,
                rounds=3,
                evals_per_round=32,
                train_steps_per_round=1,
                device=self.device,
                save_dir=root / ("solo" if solo else "learn"),
                arm_name="repeat",
                resume=n > 1,
                stop_after_round=n,
                actor_spool_dir=None if solo else root,
                external_restart_states=[op],
                external_restart_prob=1.0,
                eval_every=1,
                checkpoint_every=1,
            )

        solo = learn(1, a, solo=True)
        self.assertGreater(solo["history"][-1]["n_trajs"], 1)
        first = learn(1, a)
        self.assertEqual(first["history"][-1]["n_trajs"], 1)
        checkpoint = root / "learn" / "othello4_repeat_resume.pt"
        copyfile(checkpoint, root / "r1.pt")

        def fp(op):
            state, prefix = op
            return game_fingerprint(g, 0, len(prefix), [*prefix, g.legal_actions(state)[0]])

        self.assertEqual(torch.load(checkpoint, weights_only=False)["recent_games"], [fp(a)])

        def shard(op):
            worker = SelfPlayActorWorker(
                g,
                cfg,
                spool_dir=root,
                device=self.device,
                seed=5,
                evals_per_shard=20,
                external_restart_states=[op],
                external_restart_prob=1.0,
            )
            return worker.run_one_shard()

        shard(a)
        second = learn(2, b)
        (v,) = second["shard_verdicts"]
        self.assertEqual((v["outcome"], v["games_verified"], v["evals_verified"]), ("ingested", 0, 0))
        self.assertGreater(v["games_skipped"], 0)
        self.assertEqual(second["history"][-1]["n_trajs"], 2)
        self.assertEqual(torch.load(checkpoint, weights_only=False)["recent_games"], [fp(a), fp(b)])
        self.assertGreater(second["cum_nn_evals"], first["cum_nn_evals"])
        copyfile(root / "r1.pt", checkpoint)
        # Recreate the actor model of the surviving epoch and replay the later game.
        learner_state = torch.load(checkpoint, weights_only=False)
        self.model.load_state_dict(learner_state["model"])
        publish_actor_model(
            root,
            model=self.model,
            round_idx=1,
            cum_evals=first["cum_nn_evals"],
            game_name=g.name,
            arm_name="repeat",
            cfg=cfg,
        )
        shard(b)
        replay = learn(2, b)
        self.assertEqual(replay["shard_verdicts"][0]["games_verified"], 1)
        self.assertEqual(replay["history"][-1]["n_trajs"], 2)
        self.assertEqual(torch.load(checkpoint, weights_only=False)["recent_games"], [fp(a), fp(b)])

    def test_fast_1ply_admissibility_go9_promotion_and_underflow_and_xiangqi_parity(self):
        from minimax_flow.go9 import Go9Game, _PASS_ACTION
        from minimax_flow.pb_bvw import GumbelSearchAgent, PBBVWConfig, _sample_fast_moves_from_out
        from minimax_flow.shard_records import encode
        from minimax_flow.shard_verification import fast_p, unpack_games, _numeric
        from minimax_flow.xiangqi import XiangqiGame

        # 1) Go9 greedy PASS promotion counterexample: PASS=0, cell0=-2, others=-3.
        # Greedy proposal picks PASS -> mode 2; a mode 0 record claiming cell0 must fail greedy check!
        go9 = Go9Game(komi=7.5, max_moves=162)
        cfg_go = PBBVWConfig(
            use_proof_bounds=True,
            promote_voluntary_end_fast=True,
            fast_move_temp_early=0.0,
            fast_move_temp_end=0.0,
            d_model=64,
            depth=2,
            n_heads=2,
        )
        st_init = go9.initial_state()
        lp_go = np.full(go9.n_actions, -3.0, dtype=np.float64)
        lp_go[0] = -2.0
        lp_go[_PASS_ACTION] = 0.0
        rng = np.random.default_rng(7)
        err_box = {"max_ratio": 0.0, "reason": None, "precision": torch.float32}
        tok = _numeric.set(err_box)
        try:
            fast_p(go9, cfg_go, st_init, 0, 0, lp_go, 0.0, rng, 0.0)
            self.assertIsNotNone(err_box["reason"])
            self.assertIn("greedy fast move", err_box["reason"])
        finally:
            _numeric.reset(tok)

        # 2) Go9 [0, 80, 1, PASS]: Black's 2nd PASS loses immediately -> D excludes PASS -> D ∩ V = ∅.
        st_loss_pass = st_init
        for a in (0, 80, 1, _PASS_ACTION):
            st_loss_pass = go9.step(st_loss_pass, a)
        leg_lp = go9.legal_mask(st_loss_pass)
        d_lp = go9.admissible_fast_masks([st_loss_pass], leg_lp[None, :])[0]
        self.assertEqual(d_lp.dtype, np.bool_)
        self.assertFalse(bool(d_lp[_PASS_ACTION]))
        from minimax_flow.shard_records import DTYPES, encode
        # A shard claiming mode=2 promotion on st_loss_pass must be rejected by unpack_games.
        fake_rec = {
            "games": np.asarray([(0, 3, 4, 5, 1)], dtype=DTYPES["games"]),
            "moves": np.asarray([0, 80, 1, _PASS_ACTION, 2], dtype=DTYPES["moves"]),
            "rounds": np.asarray([-1, -1, -1, -1, 0], dtype=DTYPES["rounds"]),
            "steps": np.asarray([(2, 0, 0, 0, 0, 0, 0.0, 0.0)], dtype=DTYPES["steps"]),
            "edges": np.empty(0, dtype=DTYPES["edges"]),
            "root_q": np.empty(0, dtype=DTYPES["root_q"]),
            "policies": np.empty(0, dtype=DTYPES["policies"]),
        }
        enc = encode(dict(schema_version=3, model_round=0, evals=1, actor_id="t", game_name="go9", arch="u_dw_ray", tau_play=1.0, model_rounds=[0], rows=1, n_trajs_added=1), [fake_rec])
        with self.assertRaisesRegex(ValueError, "no move eligible for promotion"):
            list(unpack_games(enc, go9, cfg_go))

        # Opposite Go9 case: empty board after Black PASS -> White 2nd PASS immediately wins -> D = {PASS},
        # but A still has 81 board moves so PASS is voluntary end (D ∩ V = {PASS}) and any mode 0 board move is rejected!
        st_win_pass = go9.step(st_init, _PASS_ACTION)
        leg_wp = go9.legal_mask(st_win_pass)
        d_wp = go9.admissible_fast_masks([st_win_pass], leg_wp[None, :])[0]
        self.assertEqual(int(d_wp.sum()), 1)
        self.assertTrue(bool(d_wp[_PASS_ACTION]))
        self.assertTrue(go9.is_voluntary_end_step(st_win_pass, _PASS_ACTION, leg_wp))
        with self.assertRaisesRegex(ValueError, "disproven fast move"):
            fast_p(go9, cfg_go, st_win_pass, 0, 1, lp_go, 0.25, rng, 0.0)

        # 3) Xiangqi avoidable 1-ply self-forfeit: underflow stability (-1e-6 forfeit, -120 safe A, -124 safe B)
        # + parity across _sample_fast_moves_from_out, fast_p, and GumbelSearchAgent(budget_evals=1).
        xq = XiangqiGame(max_moves=400)
        st_xq = xq.from_fen("5k3/9/9/9/2p6/2r6/C8/N2NB4/9/C3K4 b - - 0 1")
        for uci in ("c4a4", "a3d3", "a4c4", "d3a3", "c4a4", "a3d3", "a4c4"):
            st_xq = xq.step(st_xq, xq.uci_to_action(st_xq, uci))
        forfeit = xq.uci_to_action(st_xq, "d3a3")
        leg_xq = xq.legal_mask(st_xq)
        acts_xq = np.flatnonzero(leg_xq)
        safe_acts = [int(a) for a in acts_xq if int(a) != forfeit]
        a_hi, a_lo = safe_acts[0], safe_acts[1]

        lp_vec = torch.full((1, xq.n_actions), -200.0, dtype=torch.float32)
        lp_vec[0, forfeit] = -1e-6
        lp_vec[0, a_hi] = -120.0
        lp_vec[0, a_lo] = -124.0
        out_stub = {
            "log_pi": lp_vec,
            "u": lp_vec * 0.25,
            "pi": torch.softmax(lp_vec, dim=-1),
            "v": torch.zeros(1, dtype=torch.float32),
        }
        msk_t = torch.from_numpy(leg_xq[None, :])
        torch.manual_seed(42)
        draws = 800
        sampled_counts = {a_hi: 0, a_lo: 0}
        out_batch = {k: v.repeat(draws, *([1] * (v.ndim - 1))) for k, v in out_stub.items()}
        acts_out, _, _ = _sample_fast_moves_from_out(
            out_batch,
            msk_t.repeat(draws, 1),
            [{"start_ply": 0, "tokens": []}] * draws,
            xq,
            use_fast_temp=False,
            temp_early=0.0,
            temp_end=0.0,
            temp_halflife=1.0,
            track_draw_raw=False,
            states=[st_xq] * draws,
            legal_masks_np=np.repeat(leg_xq[None, :], draws, axis=0),
            tau_play=0.25,
            use_proof_bounds=True,
        )
        for chosen in acts_out:
            self.assertNotEqual(chosen, forfeit)
            self.assertIn(chosen, sampled_counts)
            sampled_counts[chosen] += 1
        frac_hi = sampled_counts[a_hi] / draws
        self.assertGreater(frac_hi, 0.95)
        self.assertLess(frac_hi, 0.998)

        cfg_xq = PBBVWConfig(use_proof_bounds=True, d_model=64, depth=2, n_heads=2)
        lp_legal_tau1 = (lp_vec[0, acts_xq].numpy() * 0.25).astype(np.float64)
        with self.assertRaisesRegex(ValueError, "disproven fast move"):
            fast_p(xq, cfg_xq, st_xq, forfeit, 7, lp_legal_tau1, 0.25, rng, 0.0)
        p_ok = fast_p(xq, cfg_xq, st_xq, a_hi, 7, lp_legal_tau1, 0.25, rng, 0.0)
        self.assertIsNotNone(p_ok)
        self.assertGreaterEqual(p_ok, 0.0)
        self.assertLessEqual(p_ok, 1.0)

        # GumbelSearchAgent(budget_evals=1) parity: avoids forfeit and selects a_hi in both single & batch paths.
        class _FixedModel(torch.nn.Module):
            def __init__(self, log_pi_row):
                super().__init__()
                self.register_buffer("lp", log_pi_row)

            def forward(self, tok, msk, tau=1.0, n_iters=None):
                b = tok.shape[0]
                lp = self.lp.expand(b, -1)
                return {
                    "log_pi": lp,
                    "u": lp,
                    "pi": torch.softmax(lp, dim=-1),
                    "v": torch.zeros(b, dtype=torch.float32, device=tok.device),
                }

        fixed_model = _FixedModel(lp_vec)
        agent = GumbelSearchAgent(xq, fixed_model, torch.device("cpu"), budget_evals=1, use_proof_bounds=True)
        self.assertEqual(agent.select_action(st_xq), a_hi)
        agent._cache.clear()
        self.assertEqual(agent.select_actions_batch([st_xq]), [a_hi])

    def test_fast_1ply_zero_temp_device_check_and_train_pbbvw_parity(self):
        from minimax_flow.device_check import check_device, sample_roots
        from minimax_flow.games import GAMES
        from minimax_flow.go9 import Go9Game, _PASS_ACTION
        from minimax_flow.model import BoardTransformer
        from minimax_flow.pb_bvw import (
            PBBVWConfig,
            _new_sp_slot,
            collect_gumbel_selfplay_batch,
            train_pbbvw,
        )
        from minimax_flow.shard_records import encode
        from minimax_flow.shard_verification import verify_games

        # P1 regression: scalar tau_play=0.0 with use_fast_temp=False must forward/observe at finite
        # tau=1.0 (passing check_device without NaN) while selecting greedy moves on D(s) and passing fast_p.
        oth4 = GAMES["othello4"]
        cfg_z = PBBVWConfig(
            use_proof_bounds=True,
            p_full_search=0.0,
            n_evals_fast=1,
            n_evals_full=4,
            fast_move_temp_early=0.0,
            fast_move_temp_end=0.0,
            tau_play_start=0.0,
            tau_play_end=0.0,
            d_model=32,
            depth=2,
            n_heads=2,
            arch="u_dw_ray",
            value_bins=3,
        )
        torch.manual_seed(7)
        model_z = BoardTransformer(oth4, d_model=32, n_heads=2, depth=2, arch="u_dw_ray", value_bins=3).eval()
        slots = [_new_sp_slot(oth4.initial_state(), 0)]
        records = []
        rng = np.random.default_rng(7)
        with sample_roots() as samples:
            while not records:
                collect_gumbel_selfplay_batch(
                    oth4,
                    cfg_z,
                    model_z,
                    torch.device("cpu"),
                    None,
                    slots,
                    target_evals=32,
                    tau_play=0.0,
                    tau_m=1.0,
                    model_round=0,
                    rng=rng,
                    out_records=records,
                    emit_trajectory=lambda _: None,
                )
        self.assertGreater(len(samples), 0)
        check_device(samples, model_z, cfg_z)
        enc_z = encode(
            dict(
                schema_version=3,
                model_round=0,
                evals=len(records[0]["steps"]),
                actor_id="zero-temp-test",
                game_name=oth4.name,
                arch=cfg_z.arch,
                tau_play=0.0,
                model_rounds=[0],
                rows=0,
                n_trajs_added=1,
            ),
            records[:1],
        )
        _, _, verdict_z, stats_z = verify_games(
            enc_z,
            oth4,
            cfg_z,
            lambda _: model_z,
            {},
            check_level="high",
            tau_play=0.0,
            rng=np.random.default_rng(13),
        )
        self.assertIsNone(stats_z["numeric_error"])
        self.assertEqual(verdict_z["games_verified"], 1)

        # P2 regression: train_pbbvw with explicit use_proof_bounds=True must apply D(s) on fast moves
        # while still recording the full original legal mask A in the trajectory buffer.
        class _StartAfterBlackPassGo9(Go9Game):
            def __init__(self):
                super().__init__(komi=7.5, max_moves=162)
                self._start = super().step(super().initial_state(), _PASS_ACTION)
                self._probing = False
                self.played_first_actions = []

            def initial_state(self):
                return self._start

            def admissible_fast_masks(self, states, legal_masks):
                self._probing = True
                try:
                    return super().admissible_fast_masks(states, legal_masks)
                finally:
                    self._probing = False

            def step(self, state, action):
                if not self._probing and state == self._start:
                    self.played_first_actions.append(int(action))
                return super().step(state, action)

        go9_pb = _StartAfterBlackPassGo9()
        cfg_pb = PBBVWConfig(
            use_proof_bounds=True,
            p_full_search=0.0,
            n_evals_fast=1,
            n_evals_full=4,
            n_parallel_sp=1,
            d_model=32,
            depth=1,
            n_heads=2,
            arch="u_dw_ray",
            tau_play_start=0.0,
            tau_play_end=0.0,
            use_d4=False,
        )
        train_pbbvw(
            go9_pb,
            cfg_pb,
            seed=42,
            rounds=1,
            evals_per_round=2,
            train_steps_per_round=1,
            device=torch.device("cpu"),
        )
        self.assertGreater(len(go9_pb.played_first_actions), 0)
        self.assertTrue(
            all(a == _PASS_ACTION for a in go9_pb.played_first_actions),
            f"expected winning 2nd PASS ({_PASS_ACTION}) under use_proof_bounds=True, got {go9_pb.played_first_actions}",
        )

    def test_fast_micro_search_and_root_width_verify_across_xiangqi_and_gomoku(self):
        from minimax_flow.games import GAMES
        from minimax_flow.pb_bvw import PBBVWConfig, _build_gumbel_model_and_eval, _new_sp_slot, collect_gumbel_selfplay_batch
        from minimax_flow.shard_records import encode, read_shard
        from minimax_flow.shard_verification import verifier_self_test, verify_games

        cpu = torch.device("cpu")
        for game_name in ("xiangqi", "gomoku15_multirule"):
            game = GAMES[game_name]
            cfg = PBBVWConfig(
                arch="u_dw_ray",
                d_model=32,
                n_heads=2,
                depth=2,
                d_inner_override=32,
                n_outer_override=1,
                ffn_hidden_override=64,
                cond_mode="sc_ada",
                cond_start_layer=1,
                n_evals_full=8,
                n_evals_fast=4,
                max_considered_actions=8,
                p_full_search=0.25,
                tau_play_start=0.25,
                tau_play_end=0.25,
                fast_move_temp_early=0.0,
                fast_move_temp_end=0.0,
                use_proof_bounds=True,
                use_dag=False,
                value_bins=3,
                allow_fp16=False,
                compile_eval=False,
                compile_train=False,
            )
            torch.manual_seed(11)
            model = _build_gumbel_model_and_eval(game, cfg, cpu)[0].eval()
            verifier_self_test(game, cfg, model, cpu)

            # Confirm high-level verification audits sampled fast micro-search trees & catches corrupted fast root_q.
            rng = np.random.default_rng(77)
            initial = game.sample_initial_state(rng)
            states, history = [initial], []
            while game.terminal_value(states[-1]) is None:
                a = int(rng.choice(game.legal_actions(states[-1])))
                history.append(a)
                states.append(game.step(states[-1], a))
            start = max(0, len(history) - 10)
            slots = [_new_sp_slot(states[start], start, source="book", opening=history[:start], opening_rounds=[-1] * start)]
            records = []
            budget = 256
            while not records:
                collect_gumbel_selfplay_batch(
                    game,
                    cfg,
                    model,
                    cpu,
                    None,
                    slots,
                    target_evals=budget,
                    tau_play=0.25,
                    tau_m=1.0,
                    model_round=1,
                    rng=rng,
                    out_records=records,
                    emit_trajectory=lambda _: None,
                )
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / f"{game_name}_fast.npz"
                data = encode(
                    dict(
                        schema_version=3,
                        model_round=1,
                        evals=0,
                        actor_id="fast-test",
                        game_name=game.name,
                        arch=cfg.arch,
                        tau_play=0.25,
                        model_rounds=[1],
                        rows=len(records[0]["steps"]),
                        n_trajs_added=1,
                    ),
                    records[:1],
                )
                np.savez(p, **data)
                _, arrays = read_shard(p, game, cfg, budget)
                _, _, credit, stats = verify_games(
                    arrays,
                    game,
                    cfg,
                    lambda _: model,
                    {},
                    check_level="high",
                    tau_play=0.25,
                    rng=np.random.default_rng(123),
                )
                self.assertIsNone(stats["numeric_error"])
                self.assertIsNotNone(credit["log_e"])
                fast_steps_cnt = int((arrays["steps"]["mode"] == 0).sum())
                if fast_steps_cnt > 0:
                    self.assertGreater(stats["trees_recomputed"], stats["spotcheck_moves"])
                    # Corrupt unproven fast-step root_q values (strictly inside proof bounds) and confirm audited fast tree catches it.
                    from minimax_flow.shard_verification import SearchTree, unpack_games
                    bad_data = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in data.items()}
                    q_cur = 0
                    mutated = False
                    for steps_u, *_ in unpack_games(arrays, game, cfg):
                        for step_u in steps_u:
                            _, st_u, _, _, mode_u, _, edges_u, *_, rq_u = step_u
                            nq = len(rq_u)
                            if mode_u == 0 and nq > 0:
                                tree_u = SearchTree(game, cfg, st_u, edges_u, cfg.n_evals_fast)
                                nd0 = tree_u.nodes[0]
                                keys_u = [nd0.acts.index(a) for p, a, _, n in edges_u.tolist() if p == 0 and n]
                                for offset_k, k_edge in enumerate(keys_u):
                                    lo, hi = nd0.l_child[k_edge], nd0.u_child[k_edge]
                                    if hi - lo > 0.5:
                                        mid = 0.5 * (lo + hi)
                                        cur_q = float(bad_data["root_q"][q_cur + offset_k])
                                        bad_data["root_q"][q_cur + offset_k] = np.float32(
                                            lo + 0.1 * (hi - lo) if cur_q >= mid else hi - 0.1 * (hi - lo)
                                        )
                                        mutated = True
                            q_cur += nq
                    if mutated:
                        p_bad = Path(td) / f"{game_name}_fast_bad_q.npz"
                        np.savez(p_bad, **bad_data)
                        _, bad_arrays = read_shard(p_bad, game, cfg, budget)
                        _, _, _, bad_stats = verify_games(
                            bad_arrays,
                            game,
                            cfg,
                            lambda _: model,
                            {},
                            check_level="high",
                            tau_play=0.25,
                            rng=np.random.default_rng(123),
                        )
                        self.assertIsNotNone(bad_stats["numeric_error"])
                        self.assertIn("audited root Q", bad_stats["numeric_error"])

