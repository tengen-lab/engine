"""Regression & equivalence tests for single-GPU verification and training throughput optimizations."""
from __future__ import annotations

from copy import deepcopy
import contextlib
import inspect
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from minimax_flow.distributed import ActorSpool, SelfPlayActorWorker, publish_actor_model
from minimax_flow.games import GAMES
from minimax_flow.model import BoardTransformer
import minimax_flow.muon as muon_mod
from minimax_flow.muon import (
    HybridMuonAdamW,
    build_hybrid_muon_adamw,
    mark_adamw,
    mark_muon_trunk,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.pb_bvw import (
    FlopLedger,
    InterfaceGradTracker,
    PBBVWConfig,
    RootReplayBuffer,
    _GumbelStepRunner,
    _build_gumbel_model_and_eval,
    _iter_prefetched_train_batches,
    _make_interface_grad_hook,
    _safe_unit_dir,
    _stage_train_batch,
    _unilateral_proj_upper_bound,
    compute_root_losses,
)
import minimax_flow.pb_bvw as pb_bvw_mod
from minimax_flow.shard_records import read_shard
import minimax_flow.shard_verification as sv
from minimax_flow.symmetry import maybe_d4_symmetry
from minimax_flow.test_distributed_decoupled import _mini_cfg


class ShardVerificationSinglePassTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(701)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spool = ActorSpool(Path(self.tmp.name))
        self.game = GAMES["othello4"]
        self.cfg = _mini_cfg(n_parallel_sp=1)
        self.cfg.n_evals_full = 4
        self.cfg.p_full_search = 1.0
        self.cfg.train_fast_value_field = True
        self.device = torch.device("cpu")

    def _make_bf16_shard(self, budget: int = 360):
        model = _build_gumbel_model_and_eval(self.game, self.cfg, self.device)[0].eval()
        publish_actor_model(
            self.spool.root,
            model=model,
            round_idx=1,
            cum_evals=0,
            game_name=self.game.name,
            arm_name="bf16_test",
            cfg=self.cfg,
        )
        actor = SelfPlayActorWorker(
            self.game,
            self.cfg,
            spool_dir=self.spool.root,
            device=self.device,
            seed=412,
            evals_per_shard=budget,
            max_pending_shards=16,
        )
        actor.amp_dtype = torch.bfloat16
        path = actor.run_one_shard()
        _, arrays = read_shard(path, self.game, self.cfg, budget)
        return actor.model, arrays

    def test_single_pass_matches_full_dual_pass_batches_and_skips_fp32(self) -> None:
        model, arrays = self._make_bf16_shard(budget=360)
        full_count = int((arrays["steps"]["mode"] != 0).sum())
        self.assertGreater(full_count, 20)

        real_forward = sv.forward
        single_counts = {"root_measured": 0, "root_unmeasured": 0, "leaf_measured": 0}

        def _spy_single(*args, **kwargs):
            leaf = bool(kwargs.get("leaf", False))
            md = bool(kwargs.get("measure_delta", True))
            n_states = len(args[3])
            if leaf:
                single_counts["leaf_measured"] += n_states
            elif md:
                single_counts["root_measured"] += n_states
            else:
                single_counts["root_unmeasured"] += n_states
            return real_forward(*args, **kwargs)

        def _force_full(*args, **kwargs):
            kwargs = dict(kwargs)
            kwargs["measure_delta"] = True
            return real_forward(*args, **kwargs)

        with mock.patch.object(sv, "forward", side_effect=_spy_single):
            batches_single, digests_single, verdict_single, stats_single = sv.verify_games(
                arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(1234),
            )
        with mock.patch.object(sv, "forward", side_effect=_force_full):
            batches_full, digests_full, verdict_full, stats_full = sv.verify_games(
                arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(1234),
            )

        self.assertIsNone(stats_single["numeric_error"], stats_single)
        self.assertIsNone(stats_full["numeric_error"], stats_full)
        self.assertGreater(single_counts["root_unmeasured"], 0)
        self.assertLess(single_counts["root_measured"], full_count)
        self.assertEqual(digests_single, digests_full)
        self.assertEqual(verdict_single["evals_verified"], verdict_full["evals_verified"])
        self.assertEqual(verdict_single["games_verified"], verdict_full["games_verified"])
        self.assertEqual(verdict_single["outcomes"], verdict_full["outcomes"])
        self.assertEqual(len(batches_single), len(batches_full))
        for b_s, b_f in zip(batches_single, batches_full, strict=True):
            self.assertEqual(set(b_s.keys()), set(b_f.keys()))
            for k in b_s:
                if b_s[k] is None or b_f[k] is None:
                    self.assertIsNone(b_s[k])
                    self.assertIsNone(b_f[k])
                else:
                    np.testing.assert_array_equal(b_s[k], b_f[k], err_msg=k)

    def test_lazy_fp32_fallback_honest_boundary_and_tampered_root(self) -> None:
        model, arrays = self._make_bf16_shard(budget=400)
        real_forward = sv.forward

        # Identify states that are NOT in audited | fast_sample for seed=777.
        unmeasured_states: set = set()
        measured_states: set = set()

        def _probe(*args, **kwargs):
            if not kwargs.get("leaf", False):
                if kwargs.get("measure_delta", True):
                    measured_states.update(args[3])
                else:
                    unmeasured_states.update(args[3])
            return real_forward(*args, **kwargs)

        with mock.patch.object(sv, "forward", side_effect=_probe):
            sv.verify_games(
                arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(777),
            )

        exclusively_unmeasured = unmeasured_states - measured_states
        self.assertTrue(exclusively_unmeasured, "Expected at least one non-sampled root state")

        target_idx = None
        target_state = None
        idx = 0
        for steps, *_ in sv.unpack_games(arrays, self.game, self.cfg):
            for step in steps:
                st = step[1]
                mode = step[4]
                if mode != 0 and st in exclusively_unmeasured:
                    target_idx = idx
                    target_state = st
                    break
                idx += 1
            if target_idx is not None:
                break
        self.assertIsNotNone(target_idx)
        assert target_idx is not None and target_state is not None

        def _make_synthetic_forward(*, force_measure: bool, call_log: list[tuple[bool, int]]):
            def _wrapped(
                game,
                cfg,
                mdl,
                states,
                precision,
                *,
                leaf=False,
                fixed_batch=False,
                measure_delta=True,
                token_cache=None,
                mask_cache=None,
            ):
                eff_md = True if force_measure else bool(measure_delta)
                if not leaf:
                    call_log.append((eff_md, len(states)))
                base = real_forward(
                    game,
                    cfg,
                    mdl,
                    states,
                    precision,
                    leaf=leaf,
                    fixed_batch=fixed_batch,
                    measure_delta=False,
                    token_cache=token_cache,
                    mask_cache=mask_cache,
                )
                out = []
                for st, (lp, raw, draw, _) in zip(states, base):
                    if not eff_md:
                        d = 0.0
                    elif (not leaf) and st == target_state:
                        d = 0.05
                    else:
                        d = 1e-6
                    out.append((lp, raw, draw, d))
                return out
            return _wrapped

        # Case 1: Honest boundary perturbation (exceeds sampled delta=1e-6 tolerance ~0.0039,
        # but lies strictly within exact full-shard delta=0.05 tolerance ~0.100).
        boundary_arrays = {k: v.copy() for k, v in arrays.items()}
        orig_v = float(boundary_arrays["steps"]["value"][target_idx])
        shift_ok = 0.04 if orig_v <= 0.5 else -0.04
        boundary_arrays["steps"]["value"][target_idx] = np.float32(orig_v + shift_ok)

        stage_calls = 0

        def _stage(batch):
            nonlocal stage_calls
            stage_calls += 1
            return batch

        single_log: list[tuple[bool, int]] = []
        full_log: list[tuple[bool, int]] = []
        with mock.patch.object(sv, "forward", side_effect=_make_synthetic_forward(force_measure=False, call_log=single_log)):
            b_single, _, v_single, s_single = sv.verify_games(
                boundary_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(777),
                stage_batch=_stage,
            )
        with mock.patch.object(sv, "forward", side_effect=_make_synthetic_forward(force_measure=True, call_log=full_log)):
            b_full, _, v_full, s_full = sv.verify_games(
                boundary_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(777),
            )

        # Fallback must have fired (at least two measure_delta=True root calls: initial + fallback).
        self.assertGreaterEqual(sum(1 for md, _ in single_log if md), 2)
        self.assertGreater(sum(1 for md, _ in single_log if not md), 0)
        # Honest boundary passes with zero false rejection and matches full dual-pass exactly.
        self.assertIsNone(s_single["numeric_error"], s_single)
        self.assertIsNone(s_full["numeric_error"], s_full)
        self.assertEqual(v_single["log_e"], v_full["log_e"])
        self.assertEqual(s_single["max_numeric_ratio"], s_full["max_numeric_ratio"])
        self.assertEqual(s_single["trees_recomputed"], s_full["trees_recomputed"])
        # stage_batch must not be duplicated by the lazy fallback re-check.
        self.assertEqual(stage_calls, len(b_single))
        self.assertEqual(len(b_single), len(b_full))

        # Case 2: Genuine root value tampering (exceeds even full-shard tolerance ~0.100).
        tampered_arrays = {k: v.copy() for k, v in arrays.items()}
        shift_bad = 0.50 if orig_v <= 0.0 else -0.50
        tampered_arrays["steps"]["value"][target_idx] = np.float32(orig_v + shift_bad)

        single_log_bad: list[tuple[bool, int]] = []
        full_log_bad: list[tuple[bool, int]] = []
        with mock.patch.object(sv, "forward", side_effect=_make_synthetic_forward(force_measure=False, call_log=single_log_bad)):
            _, _, vb_single, sb_single = sv.verify_games(
                tampered_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(777),
            )
        with mock.patch.object(sv, "forward", side_effect=_make_synthetic_forward(force_measure=True, call_log=full_log_bad)):
            _, _, vb_full, sb_full = sv.verify_games(
                tampered_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(777),
            )

        self.assertGreaterEqual(sum(1 for md, _ in single_log_bad if md), 2)
        self.assertIsNotNone(sb_single["numeric_error"])
        self.assertEqual(sb_single["numeric_error"], sb_full["numeric_error"])
        self.assertEqual(vb_single["log_e"], vb_full["log_e"])
        self.assertEqual(sb_single["max_numeric_ratio"], sb_full["max_numeric_ratio"])
        self.assertEqual(sb_single["trees_recomputed"], sb_full["trees_recomputed"])

    def test_leaf_delta_does_not_leak_into_root_shard_delta(self) -> None:
        # Use p_full_search=0.5 so shard contains audited trees (with leaves), non-audited full roots, AND fast steps.
        self.cfg.p_full_search = 0.5
        self.cfg.n_evals_full = 4
        model, arrays = self._make_bf16_shard(budget=420)
        real_forward = sv.forward

        # Probe which states are measured (audited|fast_sample) vs unmeasured roots for seed=888.
        measured_states: set = set()
        unmeasured_states: set = set()

        def _probe(*args, **kwargs):
            if not kwargs.get("leaf", False):
                if kwargs.get("measure_delta", True):
                    measured_states.update(args[3])
                else:
                    unmeasured_states.update(args[3])
            return real_forward(*args, **kwargs)

        with mock.patch.object(sv, "forward", side_effect=_probe):
            sv.verify_games(
                arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(888),
            )

        exclusively_unmeasured = unmeasured_states - measured_states
        self.assertTrue(exclusively_unmeasured)

        unpacked = list(sv.unpack_games(arrays, self.game, self.cfg))
        all_full_states = {step[1] for steps, *_ in unpacked for step in steps if step[4] != 0}
        step_list = [step for steps, *_ in unpacked for step in steps]

        non_audited_idx = None
        for idx, step in enumerate(step_list):
            if step[4] != 0 and step[1] in exclusively_unmeasured:
                non_audited_idx = idx
                break
        self.assertIsNotNone(non_audited_idx)
        assert non_audited_idx is not None

        # Pick a seed whose fast_sample state has >=2 legal moves and never appears as a full-search root
        # (e.g. ply-0 initial_state can appear as fast in one game and full in another).
        new_steps = np.zeros(len(arrays["steps"]), dtype=bool)
        seen_digests: set = set()
        step_off = 0
        for steps, _, _, _, _, digest in unpacked:
            n_s = len(steps)
            if digest not in seen_digests:
                new_steps[step_off : step_off + n_s] = True
                seen_digests.add(digest)
            step_off += n_s
        fast_indices = np.flatnonzero(new_steps & (arrays["steps"]["mode"] == 0))
        full_indices = np.flatnonzero(new_steps & (arrays["steps"]["mode"] != 0))
        fast_seed = None
        fast_sampled_state = None
        fast_sampled_act = None
        for cand_seed in range(1, 512):
            cand_rng = np.random.default_rng(cand_seed)
            _ = cand_rng.choice(full_indices, min(1, len(full_indices)), replace=False)
            picked = cand_rng.choice(fast_indices, min(1, len(fast_indices)), replace=False)
            if len(picked) == 0:
                continue
            f_step = step_list[int(picked[0])]
            f_st, f_act = f_step[1], f_step[2]
            if f_st not in all_full_states and len(self.game.legal_actions(f_st)) >= 2:
                fast_seed = cand_seed
                fast_sampled_state = f_st
                fast_sampled_act = f_act
                break
        self.assertIsNotNone(fast_seed, "Expected at least one fast step disjoint from full-search states")
        assert fast_seed is not None and fast_sampled_state is not None and fast_sampled_act is not None

        def _make_leaf_vs_root_forward(*, leaf_delta: float, leaf_v_bias: float = 0.0, fast_gap_state=None, fast_gap_act=None):
            def _wrapped(
                game,
                cfg,
                mdl,
                states,
                precision,
                *,
                leaf=False,
                fixed_batch=False,
                measure_delta=True,
                token_cache=None,
                mask_cache=None,
            ):
                base = real_forward(
                    game,
                    cfg,
                    mdl,
                    states,
                    precision,
                    leaf=leaf,
                    fixed_batch=fixed_batch,
                    measure_delta=False,
                    token_cache=token_cache,
                    mask_cache=mask_cache,
                )
                out = []
                for st, (lp, raw, draw, _) in zip(states, base):
                    if leaf:
                        v_eff = float(np.clip(raw + leaf_v_bias, -1.0, 1.0))
                        out.append((lp, v_eff, draw, leaf_delta if measure_delta else 0.0))
                    else:
                        lp_eff = lp
                        if fast_gap_state is not None and st == fast_gap_state and len(lp) >= 2:
                            acts = np.flatnonzero(game.legal_mask(st))
                            k_played = int(np.searchsorted(acts, fast_gap_act))
                            lp_eff = lp.copy()
                            # Make another legal action exceed played action by 0.02 (> tol(1e-4) ~0.0039, < tol(0.25) ~0.50).
                            other = 0 if k_played != 0 else 1
                            lp_eff[:] = lp_eff[k_played] - 1.0
                            lp_eff[k_played] = 0.0
                            lp_eff[other] = 0.02
                        out.append((lp_eff, raw, draw, 1e-4 if measure_delta else 0.0))
                return out
            return _wrapped

        # 1. Leaf delta=0.25 affects audited tree.backup ONLY (tolerates leaf_v_bias=0.05),
        #    while non-audited root max_numeric_ratio uses root delta=1e-4 (identical to leaf_delta=1e-4).
        small_shift_arrays = {k: v.copy() for k, v in arrays.items()}
        orig_v = float(small_shift_arrays["steps"]["value"][non_audited_idx])
        shift_small = 0.002 if orig_v <= 0.5 else -0.002
        small_shift_arrays["steps"]["value"][non_audited_idx] = np.float32(orig_v + shift_small)

        with mock.patch.object(sv, "forward", side_effect=_make_leaf_vs_root_forward(leaf_delta=0.25, leaf_v_bias=0.05)):
            _, _, _, st_big_leaf = sv.verify_games(
                small_shift_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(888),
            )
        with mock.patch.object(sv, "forward", side_effect=_make_leaf_vs_root_forward(leaf_delta=1e-4, leaf_v_bias=0.0)):
            _, _, _, st_small_leaf = sv.verify_games(
                small_shift_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(888),
            )

        self.assertIsNone(st_big_leaf["numeric_error"], st_big_leaf)
        self.assertIsNone(st_small_leaf["numeric_error"], st_small_leaf)
        self.assertGreater(st_big_leaf["trees_recomputed"], 0)
        # Non-audited root shift=0.002 drives max_numeric_ratio (~0.51), proving leaf delta=0.25 did not dilute it.
        self.assertGreater(st_big_leaf["max_numeric_ratio"], 0.4)
        self.assertEqual(st_big_leaf["max_numeric_ratio"], st_small_leaf["max_numeric_ratio"])

        # 2. Non-audited root shift=0.02 (> tol(1e-4) ~0.0039, < tol(0.25) ~0.50) MUST be rejected with measured=0.0001.
        med_shift_arrays = {k: v.copy() for k, v in arrays.items()}
        shift_med = 0.02 if orig_v <= 0.5 else -0.02
        med_shift_arrays["steps"]["value"][non_audited_idx] = np.float32(orig_v + shift_med)
        with mock.patch.object(sv, "forward", side_effect=_make_leaf_vs_root_forward(leaf_delta=0.25)):
            _, _, _, st_med = sv.verify_games(
                med_shift_arrays,
                self.game,
                self.cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(888),
            )
        self.assertIsNotNone(st_med["numeric_error"])
        self.assertIn("measured=0.0001", st_med["numeric_error"])

        # 3. Greedy fast_p check (tau=0.0) MUST use root delta=1e-4, NOT leaked leaf delta=0.25.
        fast_cfg = deepcopy(self.cfg)
        fast_cfg.fast_move_temp_early = 0.0
        fast_cfg.fast_move_temp_end = 0.0
        with mock.patch.object(
            sv,
            "forward",
            side_effect=_make_leaf_vs_root_forward(
                leaf_delta=0.25,
                fast_gap_state=fast_sampled_state,
                fast_gap_act=fast_sampled_act,
            ),
        ):
            _, _, _, st_fast = sv.verify_games(
                arrays,
                self.game,
                fast_cfg,
                lambda _: model,
                {},
                check_level="normal",
                tau_play=0.0,
                rng=np.random.default_rng(fast_seed),
            )
        self.assertIsNotNone(st_fast["numeric_error"])
        self.assertIn("greedy fast move", st_fast["numeric_error"])
        self.assertIn("measured=0.0001", st_fast["numeric_error"])

    def test_forward_forces_allow_tf32_false_on_cuda_and_restores_state(self) -> None:
        orig_m = torch.backends.cuda.matmul.allow_tf32
        orig_c = torch.backends.cudnn.allow_tf32

        def _restore() -> None:
            torch.backends.cuda.matmul.allow_tf32 = orig_m
            torch.backends.cudnn.allow_tf32 = orig_c

        self.addCleanup(_restore)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        class _FakeCudaDevice:
            type = "cuda"

        fake_cuda_dev = _FakeCudaDevice()

        class _FakeCudaModel:
            def parameters(self):
                return iter([SimpleNamespace(device=fake_cuda_dev)])

        observed_flags: list[tuple[bool, bool]] = []
        st = self.game.initial_state()
        n_act = self.game.n_actions

        def _spy_fwd(model, tok, mask, *, tau, amp_dtype, n_iters):
            observed_flags.append(
                (
                    bool(torch.backends.cuda.matmul.allow_tf32),
                    bool(torch.backends.cudnn.allow_tf32),
                )
            )
            bsz = int(tok.shape[0])
            return {
                "log_pi": torch.full((bsz, n_act), -math.log(n_act), dtype=torch.float32),
                "v": torch.zeros((bsz,), dtype=torch.float32),
                "v_logits": torch.zeros((bsz, 3), dtype=torch.float32),
            }

        orig_to = torch.Tensor.to

        def _fake_to(self_t, *args, **kwargs):
            if args and getattr(args[0], "type", None) == "cuda":
                return self_t
            return orig_to(self_t, *args, **kwargs)

        # Normal exit: both TF32 flags forced False during _forward_model, restored to True after.
        with (
            mock.patch.object(torch.Tensor, "to", _fake_to),
            mock.patch.object(torch, "autocast", return_value=contextlib.nullcontext()),
            mock.patch.object(sv, "_forward_model", side_effect=_spy_fwd),
        ):
            res = sv.forward(self.game, self.cfg, _FakeCudaModel(), [st], "bfloat16", measure_delta=True)
        self.assertEqual(len(res), 1)
        self.assertEqual(observed_flags, [(False, False), (False, False)])
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(torch.backends.cudnn.allow_tf32)

        # Exception exit: TF32 flags still restored in finally.
        def _boom(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            raise RuntimeError("boom")

        with (
            mock.patch.object(torch.Tensor, "to", _fake_to),
            mock.patch.object(torch, "autocast", return_value=contextlib.nullcontext()),
            mock.patch.object(sv, "_forward_model", side_effect=_boom),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                sv.forward(self.game, self.cfg, _FakeCudaModel(), [st], "bfloat16", measure_delta=False)
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(torch.backends.cudnn.allow_tf32)

    def test_cpu_replay_deduplication_unpack_once_xiangqi_batch_once_and_cache_hits(self) -> None:
        # 1. Multi-game Xiangqi BF16 shard: unpack_games once, xiangqi_verify_trees once,
        #    deduplicated encode_tokens/legal_mask, and 0-ULP identical outputs vs uncached run.
        xq_game = XiangqiGame(max_moves=20)
        xq_cfg = _mini_cfg(n_parallel_sp=1)
        xq_cfg.use_proof_bounds = True
        xq_cfg.n_evals_full = 4
        xq_cfg.p_full_search = 0.8
        xq_cfg.train_fast_value_field = True
        xq_cfg.random_opening_max_plies = 2
        xq_cfg.balanced_opening_prob = 1.0

        xq_model = _build_gumbel_model_and_eval(xq_game, xq_cfg, self.device)[0].eval()
        publish_actor_model(
            self.spool.root,
            model=xq_model,
            round_idx=1,
            cum_evals=0,
            game_name=xq_game.name,
            arm_name="xq_dedup",
            cfg=xq_cfg,
        )
        actor = SelfPlayActorWorker(
            xq_game,
            xq_cfg,
            spool_dir=self.spool.root,
            device=self.device,
            seed=911,
            evals_per_shard=512,
            max_pending_shards=16,
        )
        actor.amp_dtype = torch.bfloat16
        path = actor.run_one_shard()
        _, xq_arrays = read_shard(path, xq_game, xq_cfg, 512)
        self.assertGreaterEqual(len(xq_arrays["games"]), 2)

        orig_unpack = sv.unpack_games
        orig_encode = xq_game.encode_tokens
        orig_mask = xq_game.legal_mask
        orig_core = xq_game._core

        unpack_calls = 0
        xq_tree_calls = 0
        tok_calls_cached = 0
        mask_calls_cached = 0
        seen_tok_states: set = set()

        def _spy_unpack(*args, **kwargs):
            nonlocal unpack_calls
            unpack_calls += 1
            return orig_unpack(*args, **kwargs)

        class _CoreSpy:
            def __getattr__(self, name):
                return getattr(orig_core, name)

            def xiangqi_verify_trees(self, *args, **kwargs):
                nonlocal xq_tree_calls
                xq_tree_calls += 1
                return orig_core.xiangqi_verify_trees(*args, **kwargs)

            def xiangqi_verify_trees_fast(self, *args, **kwargs):
                nonlocal xq_tree_calls
                xq_tree_calls += 1
                return orig_core.xiangqi_verify_trees_fast(*args, **kwargs)

        def _spy_encode(st):
            nonlocal tok_calls_cached
            tok_calls_cached += 1
            seen_tok_states.add(st)
            return orig_encode(st)

        def _spy_mask(st):
            nonlocal mask_calls_cached
            mask_calls_cached += 1
            return orig_mask(st)

        with (
            mock.patch.object(sv, "unpack_games", side_effect=_spy_unpack),
            mock.patch.object(XiangqiGame, "_core", new_callable=mock.PropertyMock, return_value=_CoreSpy()),
            mock.patch.object(xq_game, "encode_tokens", side_effect=_spy_encode),
            mock.patch.object(xq_game, "legal_mask", side_effect=_spy_mask),
        ):
            b_cached, d_cached, v_cached, s_cached = sv.verify_games(
                xq_arrays,
                xq_game,
                xq_cfg,
                lambda _: actor.model,
                {},
                check_level="normal",
                tau_play=xq_cfg.tau_play_start,
                rng=np.random.default_rng(606),
            )

        self.assertIsNone(s_cached["numeric_error"], s_cached)
        self.assertEqual(unpack_calls, 1)
        self.assertEqual(xq_tree_calls, 1)

        # Compare against uncached execution (disabling _cached_array) for exact 0-ULP parity and call reduction.
        tok_calls_uncached = 0
        mask_calls_uncached = 0

        def _spy_encode_uncached(st):
            nonlocal tok_calls_uncached
            tok_calls_uncached += 1
            return orig_encode(st)

        def _spy_mask_uncached(st):
            nonlocal mask_calls_uncached
            mask_calls_uncached += 1
            return orig_mask(st)

        with (
            mock.patch.object(sv, "_cached_array", side_effect=lambda _c, s, fn: fn(s)),
            mock.patch.object(xq_game, "encode_tokens", side_effect=_spy_encode_uncached),
            mock.patch.object(xq_game, "legal_mask", side_effect=_spy_mask_uncached),
        ):
            b_uncached, d_uncached, v_uncached, s_uncached = sv.verify_games(
                xq_arrays,
                xq_game,
                xq_cfg,
                lambda _: actor.model,
                {},
                check_level="normal",
                tau_play=xq_cfg.tau_play_start,
                rng=np.random.default_rng(606),
            )

        n_selected_roots = int(s_cached["verify_root_positions"])
        self.assertGreater(n_selected_roots, 0)
        self.assertGreaterEqual(tok_calls_uncached - tok_calls_cached, n_selected_roots)
        self.assertGreaterEqual(mask_calls_uncached - mask_calls_cached, n_selected_roots)
        self.assertEqual(d_cached, d_uncached)
        self.assertEqual(v_cached, v_uncached)
        for k in (
            "spotcheck_moves",
            "trees_recomputed",
            "verify_root_positions",
            "verify_leaf_positions",
            "root_evals",
            "leaf_evals",
            "sp_steps",
            "sp_fast_steps",
            "rows_submitted",
            "duplicates",
            "numeric_error",
            "max_numeric_ratio",
            "sp_lengths",
            "sp_end_pieces",
            "sp_lt60",
        ):
            self.assertEqual(s_cached[k], s_uncached[k], msg=k)
        self.assertEqual(len(b_cached), len(b_uncached))
        for bc, bu in zip(b_cached, b_uncached, strict=True):
            self.assertEqual(set(bc.keys()), set(bu.keys()))
            for k in bc:
                if bc[k] is None or bu[k] is None:
                    self.assertIsNone(bc[k])
                    self.assertIsNone(bu[k])
                else:
                    np.testing.assert_array_equal(bc[k], bu[k], err_msg=k)

        # 2. Even when lazy FP32 fallback fires, unpack_games must still be invoked strictly once.
        ot_model, ot_arrays = self._make_bf16_shard(budget=360)
        tampered = {k: v.copy() for k, v in ot_arrays.items()}
        full_idxs = np.flatnonzero(tampered["steps"]["mode"] != 0)
        v0 = float(tampered["steps"]["value"][full_idxs[-1]])
        tampered["steps"]["value"][full_idxs[-1]] = np.float32(v0 - 0.5 if v0 >= 0.0 else v0 + 0.5)

        fb_unpack_calls = 0

        def _spy_unpack_fb(*args, **kwargs):
            nonlocal fb_unpack_calls
            fb_unpack_calls += 1
            return orig_unpack(*args, **kwargs)

        with mock.patch.object(sv, "unpack_games", side_effect=_spy_unpack_fb):
            _, _, _, st_fb = sv.verify_games(
                tampered,
                self.game,
                self.cfg,
                lambda _: ot_model,
                {},
                check_level="normal",
                tau_play=self.cfg.tau_play_start,
                rng=np.random.default_rng(707),
            )
        self.assertIsNotNone(st_fb["numeric_error"])
        self.assertEqual(fb_unpack_calls, 1)


class RootReplayBufferSamplingTests(unittest.TestCase):
    def _fill_rows(self, buf: RootReplayBuffer, n: int, *, base_tid: int = 1, sw: np.ndarray | None = None) -> None:
        n_cells = buf.tokens.shape[1]
        n_actions = buf.masks.shape[1]
        tokens = np.arange(n, dtype=np.int64)[:, None] % 200
        tokens = np.broadcast_to(tokens, (n, n_cells)).astype(np.uint8).copy()
        masks = np.ones((n, n_actions), dtype=bool)
        pis = np.full((n, n_actions), 1.0 / n_actions, dtype=np.float32)
        vs = np.zeros((n,), dtype=np.float32)
        fields = np.zeros((n, n_cells), dtype=np.uint8)
        tids = np.arange(base_tid, base_tid + n, dtype=np.int64)
        buf.add_batch(tokens, masks, pis, vs, fields, surprise_ws=sw, traj_id=tids)

    def test_frozen_window_cdf_cache_and_clipped_ring_distribution(self) -> None:
        # maxlen=100, push 130 rows -> cursor=30, active window wraps [90..99, 0..29] (size=40).
        buf = RootReplayBuffer(
            100, 4, 4,
            window_enabled=False,
            window_c=1.0,
            window_beta=0.5,
            window_min=40,
        )
        # Active rows will be chronological rows 90..129 (40 rows).
        # Give raw weights that exercise both clip bounds (<0.05 and >5.0) and mid values.
        raw_sw = np.ones(130, dtype=np.float32)
        raw_sw[90:100] = 0.001   # clipped to 0.05 (physical slots 90..99)
        raw_sw[100:120] = 1.0    # stays 1.0 (physical slots 0..19)
        raw_sw[120:130] = 50.0   # clipped to 5.0 (physical slots 20..29)
        self._fill_rows(buf, 80, base_tid=1, sw=raw_sw[:80])
        self._fill_rows(buf, 50, base_tid=81, sw=raw_sw[80:])

        self.assertEqual(buf.cursor, 30)
        self.assertEqual(buf.active_window_size(), 40)

        rng = np.random.default_rng(2026)
        build_calls = 0
        orig_build = buf._build_window_cdf

        def _counting_build(start: int, n_pool: int) -> np.ndarray:
            nonlocal build_calls
            build_calls += 1
            return orig_build(start, n_pool)

        counts = np.zeros(100, dtype=np.int64)
        n_steps = 25
        bsz = 512
        with mock.patch.object(buf, "_build_window_cdf", side_effect=_counting_build):
            with buf.frozen_sampling_window():
                for _ in range(n_steps):
                    idxs = buf._draw_from_indices(rng, bsz, surprise_frac=1.0)
                    np.add.at(counts, idxs, 1)

        # Frozen sampling window must compute CDF once across all 25 draws, then drop cache on exit.
        self.assertEqual(build_calls, 1)
        self.assertIsNone(buf._sampling_cdf_cache)

        # Inactive slots 30..89 must never be drawn.
        self.assertEqual(int(counts[30:90].sum()), 0)

        # Compare empirical group shares against exact clipped weights.
        total_draws = n_steps * bsz
        w_lo, w_mid, w_hi = 10 * 0.05, 20 * 1.0, 10 * 5.0
        w_tot = w_lo + w_mid + w_hi
        self.assertAlmostEqual(counts[90:100].sum() / total_draws, w_lo / w_tot, delta=0.01)
        self.assertAlmostEqual(counts[0:20].sum() / total_draws, w_mid / w_tot, delta=0.015)
        self.assertAlmostEqual(counts[20:30].sum() / total_draws, w_hi / w_tot, delta=0.015)

    def test_direct_surprise_w_mutation_and_add_batch_refresh(self) -> None:
        buf = RootReplayBuffer(32, 4, 4)
        self._fill_rows(buf, 20, base_tid=1)
        rng = np.random.default_rng(99)

        # Non-frozen mode: direct in-place mutation of surprise_w must take effect immediately.
        buf.surprise_w[:20] = 0.05
        buf.surprise_w[2] = 5.0
        draws_a = buf._draw_from_indices(rng, 2000, surprise_frac=1.0)
        frac_2_a = float((draws_a == 2).mean())
        self.assertGreater(frac_2_a, 0.75)

        buf.surprise_w[2] = 0.05
        buf.surprise_w[17] = 5.0
        draws_b = buf._draw_from_indices(rng, 2000, surprise_frac=1.0)
        frac_17_b = float((draws_b == 17).mean())
        frac_2_b = float((draws_b == 2).mean())
        self.assertGreater(frac_17_b, 0.75)
        self.assertLess(frac_2_b, 0.05)

        # Frozen mode: add_batch invalidates cached CDF so new rows are sampled immediately.
        with buf.frozen_sampling_window():
            _ = buf._draw_from_indices(rng, 64, surprise_frac=1.0)
            self.assertIsNotNone(buf._sampling_cdf_cache)
            buf.surprise_w[:20] = 0.05
            self._fill_rows(buf, 2, base_tid=100, sw=np.array([5.0, 5.0], dtype=np.float32))
            self.assertIsNone(buf._sampling_cdf_cache)
            draws_c = buf._draw_from_indices(rng, 2000, surprise_frac=1.0)
            frac_new = float(np.isin(draws_c, [20, 21]).mean())
            self.assertGreater(frac_new, 0.80)

        # load_state_dict must also invalidate cache.
        sd = buf.state_dict()
        with buf.frozen_sampling_window():
            _ = buf._draw_from_indices(rng, 32, surprise_frac=1.0)
            self.assertIsNotNone(buf._sampling_cdf_cache)
            buf.load_state_dict(sd)
            self.assertIsNone(buf._sampling_cdf_cache)

    def test_prefetched_train_batches_deterministic_and_matches_sync(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg(n_parallel_sp=1)
        cfg.intra_tree_policy = True
        d4 = maybe_d4_symmetry(g)
        buf = RootReplayBuffer(64, g.n_cells, g.n_actions, store_intra=True)
        n = 32
        rng_init = np.random.default_rng(7)
        st = g.initial_state()
        tok = np.repeat(g.encode_tokens(st)[None, :], n, axis=0)
        msk = np.repeat(g.legal_mask(st)[None, :], n, axis=0)
        pi = np.zeros((n, g.n_actions), dtype=np.float32)
        legal = np.flatnonzero(msk[0])
        pi[:, legal] = 1.0 / len(legal)
        iw = np.where(np.arange(n) % 2 == 0, 0.5, 0.0).astype(np.float32)
        buf.add_batch(
            tok, msk, pi,
            np.zeros((n,), dtype=np.float32),
            np.zeros((n, g.n_cells), dtype=np.uint8),
            surprise_ws=rng_init.uniform(0.1, 4.0, size=n).astype(np.float32),
            intra_tokens=tok,
            intra_masks=msk,
            intra_pis=pi,
            intra_ws=iw,
            traj_id=np.arange(1, n + 1, dtype=np.int64),
        )

        rng1 = np.random.default_rng(101)
        rng2 = np.random.default_rng(101)
        with buf.frozen_sampling_window():
            with contextlib.closing(
                _iter_prefetched_train_batches(
                    buf,
                    batch_size=16,
                    rng=rng1,
                    n_steps=4,
                    d4=d4,
                    cfg=cfg,
                    use_field=False,
                    use_two_fold=False,
                    exact_size=False,
                    pin_memory=False,
                    queue_depth=2,
                )
            ) as prefetched_iter:
                prefetched = list(prefetched_iter)
            direct = [
                _stage_train_batch(
                    buf.sample(16, rng2, d4=d4, surprise_frac=cfg.policy_surprise_weight),
                    cfg=cfg,
                    use_field=False,
                    pin_memory=False,
                )
                for _ in range(4)
            ]

        self.assertEqual(len(prefetched), len(direct))
        self.assertEqual(rng1.bit_generator.state, rng2.bit_generator.state)
        for p_b, d_b in zip(prefetched, direct, strict=True):
            self.assertEqual(set(p_b.keys()), set(d_b.keys()))
            for k in p_b:
                vp, vd = p_b[k], d_b[k]
                if isinstance(vp, torch.Tensor):
                    self.assertTrue(torch.equal(vp, vd), msg=k)
                elif isinstance(vp, np.ndarray):
                    np.testing.assert_array_equal(vp, vd, err_msg=k)
                else:
                    self.assertEqual(vp, vd, msg=k)

    def test_empty_buffer_d4_exact_size_returns_empty_and_preserves_rng(self) -> None:
        g = GAMES["othello4"]
        d4 = maybe_d4_symmetry(g)
        self.assertIsNotNone(d4)
        for valid_intra_only in (False, True):
            buf = RootReplayBuffer(16, g.n_cells, g.n_actions, store_intra=True)
            rng = np.random.default_rng(0)
            state_before = rng.bit_generator.state
            batch = buf.sample(
                4,
                rng,
                d4=d4,
                exact_size=True,
                _valid_intra_only=valid_intra_only,
            )
            self.assertEqual(rng.bit_generator.state, state_before)
            self.assertEqual(batch["tokens"].shape, (0, g.n_cells))
            self.assertEqual(batch["masks"].shape, (0, g.n_actions))
            self.assertEqual(batch["pi_tgt"].shape, (0, g.n_actions))
            if valid_intra_only:
                self.assertEqual(len(batch["valid_intra_idx"]), 0)
            else:
                self.assertEqual(batch["intra_tokens"].shape, (0, g.n_cells))


class IntraBucketPaddingAndZeroSyncTests(unittest.TestCase):
    def _make_runner(
        self,
        model: BoardTransformer,
        cfg: PBBVWConfig,
        *,
        is_iface_mode: bool = False,
        use_field: bool = False,
    ) -> _GumbelStepRunner:
        device = torch.device("cpu")
        opt = build_hybrid_muon_adamw(model, muon_lr=1e-3, adamw_lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        trunk_params = [p for p in model.parameters() if p.requires_grad]
        field_ids = {id(p) for p in model.field_head.parameters()}
        non_field_params = [p for p in model.parameters() if p.requires_grad and id(p) not in field_ids]
        field_head_params = [p for p in model.field_head.parameters() if p.requires_grad]
        return _GumbelStepRunner(
            model=model,
            optimizer=opt,
            scaler=scaler,
            cfg=cfg,
            device=device,
            amp_dtype=None,
            use_scaler=False,
            is_iface_mode=is_iface_mode,
            use_field=use_field,
            trunk_params=trunk_params,
            non_field_params=non_field_params,
            field_head_params=field_head_params,
            iface_tracker=InterfaceGradTracker(model.d_model),
            flop_ledger=FlopLedger.for_model(model, GAMES["othello4"], cfg),
        )

    def test_backward_intra_bucket_padding_gradient_equivalence_and_no_nan(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg(n_parallel_sp=1)
        cfg.arch = "u_dw_ray"
        cfg.d_model = 32
        cfg.depth = 2
        cfg.intra_tree_policy = True

        # Generate diverse real legal states on othello4.
        rng = np.random.default_rng(515)
        states = []
        st = g.initial_state()
        for _ in range(160):
            if g.terminal_value(st) is not None:
                st = g.initial_state()
            states.append(st)
            acts = g.legal_actions(st)
            st = g.step(st, int(acts[int(rng.integers(0, len(acts)))]))

        root_bsz = 128
        for k_valid, expected_bucket in ((1, 64), (37, 64), (73, 128)):
            with self.subTest(k_valid=k_valid, expected_bucket=expected_bucket):
                torch.manual_seed(909 + k_valid)
                m_ref = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].train()
                m_pad = deepcopy(m_ref).train()

                # Simulate compiled outer stack on CPU so bucket padding activates & record seen shapes.
                seen_batches: list[int] = []
                blocks = m_pad.outer_blocks

                def _fake_compiled_outer(x: torch.Tensor) -> torch.Tensor:
                    seen_batches.append(int(x.shape[0]))
                    for blk in blocks:
                        x = blk(x)
                    return x

                m_ref._compiled_train_outer = None
                m_pad._compiled_train_outer = _fake_compiled_outer

                # Build batch where invalid intra rows intentionally carry all-False masks
                # to prove padding clones valid row 0 and never triggers NaN.
                itok = np.zeros((root_bsz, g.n_cells), dtype=np.int64)
                imsk = np.zeros((root_bsz, g.n_actions), dtype=bool)
                ipi = np.zeros((root_bsz, g.n_actions), dtype=np.float32)
                iw = np.zeros((root_bsz,), dtype=np.float32)

                valid_positions = rng.choice(root_bsz, size=k_valid, replace=False)
                for j, pos in enumerate(valid_positions):
                    s = states[j]
                    itok[pos] = g.encode_tokens(s).astype(np.int64)
                    lm = g.legal_mask(s)
                    imsk[pos] = lm
                    legal_idx = np.flatnonzero(lm)
                    w_pi = rng.dirichlet(np.ones(len(legal_idx))).astype(np.float32)
                    ipi[pos, legal_idx] = w_pi
                    iw[pos] = float(rng.uniform(0.2, 2.5))

                raw_batch = {
                    "tokens": itok,
                    "masks": np.ones((root_bsz, g.n_actions), dtype=bool),
                    "pi_tgt": np.full((root_bsz, g.n_actions), 1.0 / g.n_actions, dtype=np.float32),
                    "v_tgt": np.zeros((root_bsz,), dtype=np.float32),
                    "has_pi": np.ones((root_bsz,), dtype=bool),
                    "draw_prob": np.zeros((root_bsz,), dtype=np.float32),
                    "intra_tokens": itok,
                    "intra_masks": imsk,
                    "intra_pi_tgt": ipi,
                    "intra_w": iw,
                }
                staged_batch = _stage_train_batch(raw_batch, cfg=cfg, use_field=False, pin_memory=False)

                r_ref = self._make_runner(m_ref, cfg)
                r_pad = self._make_runner(m_pad, cfg)

                m_ref.zero_grad(set_to_none=True)
                m_pad.zero_grad(set_to_none=True)

                loss_ref, rows_ref = r_ref._backward_intra(raw_batch, None, 1.0, root_bsz)
                loss_pad, rows_pad = r_pad._backward_intra(staged_batch, None, 1.0, root_bsz)

                self.assertEqual(seen_batches, [expected_bucket])
                self.assertEqual(rows_ref, k_valid)
                self.assertEqual(rows_pad, k_valid)
                self.assertIsNotNone(loss_ref)
                self.assertIsNotNone(loss_pad)
                assert loss_ref is not None and loss_pad is not None
                self.assertTrue(torch.isfinite(loss_pad).item())
                self.assertTrue(torch.allclose(loss_pad, loss_ref, atol=1e-6), msg=(loss_pad, loss_ref))

                compared = 0
                for (name, p_ref), (_, p_pad) in zip(
                    m_ref.named_parameters(), m_pad.named_parameters(), strict=True
                ):
                    if p_ref.grad is None:
                        self.assertIsNone(p_pad.grad, msg=name)
                        continue
                    self.assertIsNotNone(p_pad.grad, msg=name)
                    assert p_pad.grad is not None
                    self.assertTrue(torch.isfinite(p_pad.grad).all().item(), msg=f"NaN/Inf grad in {name}")
                    self.assertTrue(
                        torch.allclose(p_pad.grad, p_ref.grad, atol=1e-6),
                        msg=f"Grad mismatch in {name}: max_diff={(p_pad.grad - p_ref.grad).abs().max().item()}",
                    )
                    compared += 1
                self.assertGreater(compared, 0)

    def test_compute_root_losses_partial_and_empty_has_pi_matches_mask_indexing(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_cfg(n_parallel_sp=1)
        torch.manual_seed(33)
        model = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].train()
        st = g.initial_state()
        bsz = 8
        tok = np.repeat(g.encode_tokens(st)[None, :], bsz, axis=0).astype(np.int64)
        msk = np.repeat(g.legal_mask(st)[None, :], bsz, axis=0)
        pi = np.zeros((bsz, g.n_actions), dtype=np.float32)
        legal = np.flatnonzero(msk[0])
        pi[:, legal] = 1.0 / len(legal)
        out = model(torch.from_numpy(tok), torch.from_numpy(msk), tau=1.0)

        for has_pi in (
            np.ones((bsz,), dtype=bool),
            np.array([True, False, True, False, False, True, False, False], dtype=bool),
            np.zeros((bsz,), dtype=bool),
        ):
            raw = {
                "tokens": tok,
                "masks": msk,
                "pi_tgt": pi,
                "v_tgt": np.linspace(-0.5, 0.5, bsz, dtype=np.float32),
                "has_pi": has_pi,
                "draw_prob": np.full((bsz,), 0.2, dtype=np.float32),
            }
            staged = _stage_train_batch(raw, cfg=cfg, use_field=False, pin_memory=False)
            main_s, v_s, pi_s, any_s = compute_root_losses(out, staged, cfg, torch.device("cpu"))
            self.assertEqual(any_s, bool(has_pi.any()))
            if has_pi.any():
                ce_ref = -(torch.from_numpy(pi) * out["log_pi"].masked_fill(~torch.from_numpy(msk), 0.0)).sum(dim=-1)
                pi_ref = ce_ref[torch.from_numpy(has_pi)].mean()
            else:
                pi_ref = v_s.new_zeros(())
            self.assertTrue(torch.allclose(pi_s, pi_ref, atol=1e-6))
            self.assertTrue(torch.allclose(main_s, cfg.value_loss_weight * v_s + pi_ref, atol=1e-6))

    def test_interface_grad_hook_zero_sync_and_exact_parity(self) -> None:
        g = GAMES["othello4"]
        rng_data = np.random.default_rng(2027)
        states = []
        st = g.initial_state()
        for _ in range(96):
            if g.terminal_value(st) is not None:
                st = g.initial_state()
            states.append(st)
            acts = g.legal_actions(st)
            st = g.step(st, int(acts[int(rng_data.integers(0, len(acts)))]))

        def _make_raw_batch(seed_idx: int, bsz: int = 16) -> dict:
            brng = np.random.default_rng(5000 + seed_idx)
            tok = np.zeros((bsz, g.n_cells), dtype=np.int64)
            msk = np.zeros((bsz, g.n_actions), dtype=bool)
            pi = np.zeros((bsz, g.n_actions), dtype=np.float32)
            fld = brng.integers(0, 3, size=(bsz, g.n_cells), dtype=np.int64)
            itok = np.zeros((bsz, g.n_cells), dtype=np.int64)
            imsk = np.zeros((bsz, g.n_actions), dtype=bool)
            ipi = np.zeros((bsz, g.n_actions), dtype=np.float32)
            iw = np.zeros((bsz,), dtype=np.float32)
            for i in range(bsz):
                s = states[(seed_idx * 17 + i) % len(states)]
                tok[i] = g.encode_tokens(s).astype(np.int64)
                lm = g.legal_mask(s)
                msk[i] = lm
                legal_idx = np.flatnonzero(lm)
                pi[i, legal_idx] = brng.dirichlet(np.ones(len(legal_idx))).astype(np.float32)
                if i % 2 == 0:
                    s_in = states[(seed_idx * 17 + i + 5) % len(states)]
                    itok[i] = g.encode_tokens(s_in).astype(np.int64)
                    ilm = g.legal_mask(s_in)
                    imsk[i] = ilm
                    il = np.flatnonzero(ilm)
                    ipi[i, il] = brng.dirichlet(np.ones(len(il))).astype(np.float32)
                    iw[i] = float(brng.uniform(0.3, 1.5))
            sub_half = np.zeros((bsz,), dtype=bool)
            sub_half[:4] = True
            sub_half[8:12] = True
            return {
                "tokens": tok,
                "masks": msk,
                "pi_tgt": pi,
                "v_tgt": brng.uniform(-0.8, 0.8, size=(bsz,)).astype(np.float32),
                "field_tgt": fld,
                "has_pi": np.ones((bsz,), dtype=bool),
                "draw_prob": brng.uniform(0.0, 0.3, size=(bsz,)).astype(np.float32),
                "fold_split": 8,
                "folds_disjoint": True,
                "persistent_ok": False,
                "sub_half": sub_half,
                "intra_tokens": itok,
                "intra_masks": imsk,
                "intra_pi_tgt": ipi,
                "intra_w": iw,
            }

        def _make_legacy_scalar_hook(
            *,
            f_cells: torch.Tensor,
            h_z_det: torch.Tensor | None,
            fold_split: int,
            folds_disjoint: bool,
            balance_mode: str,
            fixed_rho: float,
            metrics_out: dict[str, float],
            sub_half: np.ndarray | torch.Tensor | None = None,
            sub_half_w: torch.Tensor | None = None,
            ema_state: dict[str, float] | None = None,
            ema_beta: float = 0.90,
            persistent_ok: bool = False,
            pending_ema_out: dict[str, float] | None = None,
            prev_fold_dirs: dict[str, torch.Tensor] | None = None,
            pending_fold_dirs_out: dict[str, torch.Tensor] | None = None,
            deferred_out=None,
        ):
            def _hook(r_grad: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    r_fp32 = r_grad.detach().float()
                    r_norm_val = float(torch.linalg.vector_norm(r_fp32).item())
                    if not math.isfinite(r_norm_val):
                        metrics_out["finite"] = 0.0
                        metrics_out["cross_cos_valid"] = 0.0
                        metrics_out["rho_null_valid"] = 0.0
                        metrics_out["rho_null_halfdiff_valid"] = 0.0
                        return r_grad
                    bsz_h = r_fp32.shape[0]
                    cross_cos_val = 0.0
                    cross_cos_valid = False
                    null_cos_val = 0.0
                    rho_null_val = 0.0
                    rho_null_valid = False
                    null_cos_hd_val = 0.0
                    rho_null_hd_val = 0.0
                    rho_null_hd_valid = False
                    if folds_disjoint and h_z_det is not None and 0 < fold_split < bsz_h:
                        g1 = (h_z_det[:fold_split] * r_fp32[:fold_split]).sum(dim=(0, 1))
                        g2 = (h_z_det[fold_split:] * r_fp32[fold_split:]).sum(dim=(0, 1))
                        a1 = (h_z_det[:fold_split, 1:, :] * f_cells[:fold_split]).sum(dim=(0, 1))
                        a2 = (h_z_det[fold_split:, 1:, :] * f_cells[fold_split:]).sum(dim=(0, 1))
                        u_g1 = _safe_unit_dir(g1)
                        u_g2 = _safe_unit_dir(g2)
                        u_a1 = _safe_unit_dir(a1)
                        u_a2 = _safe_unit_dir(a2)
                        cross_cos_cand = float((0.5 * ((u_g1 * u_a2).sum() + (u_g2 * u_a1).sum())).item())
                        if math.isfinite(cross_cos_cand):
                            cross_cos_val = cross_cos_cand
                            cross_cos_valid = True
                            if pending_fold_dirs_out is not None:
                                pending_fold_dirs_out["u_a1"] = u_a1.detach().clone()
                                pending_fold_dirs_out["u_a2"] = u_a2.detach().clone()
                            if prev_fold_dirs is not None and "u_a1" in prev_fold_dirs and "u_a2" in prev_fold_dirs:
                                pa1 = prev_fold_dirs["u_a1"].to(device=u_g1.device, dtype=torch.float32)
                                pa2 = prev_fold_dirs["u_a2"].to(device=u_g1.device, dtype=torch.float32)
                                cb_cand = float((0.5 * ((u_g1 * pa2).sum() + (u_g2 * pa1).sum())).item())
                                if math.isfinite(cb_cand):
                                    null_cos_val = cb_cand
                                    rho_null_val = max(0.0, cb_cand)
                                    rho_null_valid = True
                        if sub_half is not None:
                            sh_t = torch.as_tensor(sub_half, device=r_fp32.device, dtype=torch.bool)
                            m1a, m1b = sh_t[:fold_split], ~sh_t[:fold_split]
                            m2a, m2b = sh_t[fold_split:], ~sh_t[fold_split:]
                            if bool(m1a.any().item()) and bool(m1b.any().item()) and bool(m2a.any().item()) and bool(m2b.any().item()):
                                g_per = (h_z_det * r_fp32).sum(dim=1)
                                a_per = (h_z_det[:, 1:, :] * f_cells).sum(dim=1)
                                dg1 = g_per[:fold_split][m1a].mean(dim=0) - g_per[:fold_split][m1b].mean(dim=0)
                                dg2 = g_per[fold_split:][m2a].mean(dim=0) - g_per[fold_split:][m2b].mean(dim=0)
                                da1 = a_per[:fold_split][m1a].mean(dim=0) - a_per[:fold_split][m1b].mean(dim=0)
                                da2 = a_per[fold_split:][m2a].mean(dim=0) - a_per[fold_split:][m2b].mean(dim=0)
                                nc_cand = float((0.5 * ((_safe_unit_dir(dg1) * _safe_unit_dir(da2)).sum() + (_safe_unit_dir(dg2) * _safe_unit_dir(da1)).sum())).item())
                                if math.isfinite(nc_cand):
                                    null_cos_hd_val = nc_cand
                                    rho_null_hd_val = max(0.0, nc_cand)
                                    rho_null_hd_valid = True
                    if balance_mode == "rmsnorm_cos":
                        rho_val = max(0.0, cross_cos_val) if cross_cos_valid else 0.0
                    elif balance_mode == "rmsnorm_cos_ema":
                        beta = min(0.999, max(0.0, float(ema_beta)))
                        prev_cos = float((ema_state or {}).get("cos", 0.0))
                        if cross_cos_valid:
                            next_cos = beta * prev_cos + (1.0 - beta) * cross_cos_val
                            cross_cos_val = next_cos
                            rho_val = max(0.0, next_cos)
                            if pending_ema_out is not None:
                                pending_ema_out["cos"] = next_cos
                        elif ema_state is not None and "cos" in ema_state:
                            cross_cos_val = prev_cos
                            rho_val = max(0.0, prev_cos)
                        else:
                            cross_cos_val = 0.0
                            rho_val = 0.0
                        prev_null = float((ema_state or {}).get("null_cos", 0.0))
                        if rho_null_valid:
                            next_null = beta * prev_null + (1.0 - beta) * null_cos_val
                            null_cos_val = next_null
                            rho_null_val = max(0.0, next_null)
                            if pending_ema_out is not None:
                                pending_ema_out["null_cos"] = next_null
                        elif ema_state is not None and "null_cos" in ema_state:
                            null_cos_val = prev_null
                            rho_null_val = max(0.0, prev_null)
                        prev_null_hd = float((ema_state or {}).get("null_cos_hd", 0.0))
                        if rho_null_hd_valid:
                            next_null_hd = beta * prev_null_hd + (1.0 - beta) * null_cos_hd_val
                            null_cos_hd_val = next_null_hd
                            rho_null_hd_val = max(0.0, next_null_hd)
                            if pending_ema_out is not None:
                                pending_ema_out["null_cos_hd"] = next_null_hd
                        elif ema_state is not None and "null_cos_hd" in ema_state:
                            null_cos_hd_val = prev_null_hd
                            rho_null_hd_val = max(0.0, prev_null_hd)
                    else:
                        rho_val = max(0.0, float(fixed_rho))
                    e_cells, cos_pf_t, ratio_t = _unilateral_proj_upper_bound(r_fp32[:, 1:, :], f_cells, r_fp32, rho_val)
                    cos_pf_val = float(cos_pf_t.item())
                    ratio_val = float(ratio_t.item())
                    if not (math.isfinite(rho_val) and math.isfinite(cos_pf_val) and math.isfinite(ratio_val) and bool(torch.isfinite(e_cells).all().item())):
                        metrics_out["finite"] = 0.0
                        metrics_out["cross_cos_valid"] = 0.0
                        metrics_out["rho_null_valid"] = 0.0
                        metrics_out["rho_null_halfdiff_valid"] = 0.0
                        return r_grad
                    metrics_out["finite"] = 1.0
                    metrics_out["cross_cos_valid"] = 1.0 if cross_cos_valid else 0.0
                    metrics_out["rho"] = float(rho_val)
                    metrics_out["cross_cos"] = float(cross_cos_val)
                    metrics_out["rho_null"] = float(rho_null_val)
                    metrics_out["null_cos"] = float(null_cos_val)
                    metrics_out["rho_null_valid"] = 1.0 if rho_null_valid else 0.0
                    metrics_out["rho_null_halfdiff"] = float(rho_null_hd_val)
                    metrics_out["null_cos_halfdiff"] = float(null_cos_hd_val)
                    metrics_out["rho_null_halfdiff_valid"] = 1.0 if rho_null_hd_valid else 0.0
                    metrics_out["cos_pf"] = float(cos_pf_val)
                    metrics_out["ratio"] = float(ratio_val)
                    out_grad = r_grad.clone()
                    out_grad[:, 1:, :] = out_grad[:, 1:, :] + e_cells.to(r_grad.dtype)
                    return out_grad
            return _hook

        for mode in ("interface_fixed", "rmsnorm_cos", "rmsnorm_cos_ema"):
            with self.subTest(balance_mode=mode):
                cfg = _mini_cfg(n_parallel_sp=1)
                cfg.arch = "u_dw_ray"
                cfg.d_model = 32
                cfg.depth = 2
                cfg.field_balance_mode = mode
                cfg.field_grad_target = 0.25
                cfg.field_balance_ema = 0.80
                cfg.intra_tree_policy = True
                cfg.use_ews_flow = False

                torch.manual_seed(3030)
                m_opt = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].train()
                m_ref = deepcopy(m_opt).train()
                r_opt = self._make_runner(m_opt, cfg, is_iface_mode=True, use_field=True)
                r_ref = self._make_runner(m_ref, cfg, is_iface_mode=True, use_field=True)

                raw_batches = [_make_raw_batch(s) for s in range(3)]
                staged_batches = [
                    _stage_train_batch(rb, cfg=cfg, use_field=True, pin_memory=False)
                    for rb in raw_batches
                ]

                # Run optimized path with strict guard: ZERO Tensor.item() calls and <=1 Tensor.tolist() call per step.
                orig_tolist = torch.Tensor.tolist
                for step_i, sb in enumerate(staged_batches):
                    tolist_calls = 0

                    def _forbid_item(self_t):
                        raise AssertionError("Unexpected mid-step Tensor.item() sync")

                    def _count_tolist(self_t):
                        nonlocal tolist_calls
                        tolist_calls += 1
                        return orig_tolist(self_t)

                    with (
                        mock.patch.object(torch.Tensor, "item", _forbid_item),
                        mock.patch.object(torch.Tensor, "tolist", _count_tolist),
                    ):
                        loss_o, rows_o, ok_o = r_opt.train_step(sb, np.random.default_rng(step_i), 1.0)
                    self.assertTrue(ok_o)
                    self.assertEqual(tolist_calls, 1, msg=f"mode={mode} step={step_i} tolist_calls={tolist_calls}")
                    self.assertGreater(rows_o, 16)
                    self.assertTrue(math.isfinite(loss_o))

                # Run legacy scalar reference hook on identical raw batches (passing sub_half directly).
                def _legacy_wrapper(**kw):
                    kw["sub_half"] = cur_sub_half
                    kw["deferred_out"] = None
                    return _make_legacy_scalar_hook(**kw)

                with mock.patch.object(pb_bvw_mod, "_make_interface_grad_hook", side_effect=_legacy_wrapper):
                    for step_i, rb in enumerate(raw_batches):
                        cur_sub_half = rb["sub_half"]
                        loss_r, rows_r, ok_r = r_ref.train_step(rb, np.random.default_rng(step_i), 1.0)
                        self.assertTrue(ok_r)

                # Compare model parameters, tracker summary, ema_state, and prev_fold_dirs.
                for (nm, po), (_, pr) in zip(m_opt.named_parameters(), m_ref.named_parameters(), strict=True):
                    self.assertTrue(
                        torch.allclose(po, pr, atol=1e-6),
                        msg=f"mode={mode} param={nm} max_diff={(po - pr).abs().max().item()}",
                    )
                sum_o = r_opt.iface_tracker.summary()
                sum_r = r_ref.iface_tracker.summary()
                self.assertEqual(set(sum_o.keys()), set(sum_r.keys()))
                self.assertEqual(sum_o["iface_steps"], 3)
                self.assertEqual(sum_o["iface_rho_null_steps"], 2)
                self.assertEqual(sum_o["iface_rho_null_hd_steps"], 3)
                for k in sum_o:
                    if isinstance(sum_o[k], int):
                        self.assertEqual(sum_o[k], sum_r[k], msg=f"{mode}.{k}")
                    else:
                        self.assertAlmostEqual(sum_o[k], sum_r[k], delta=1e-6, msg=f"{mode}.{k}")
                self.assertEqual(set(r_opt.iface_tracker.ema_state.keys()), set(r_ref.iface_tracker.ema_state.keys()))
                for k in r_opt.iface_tracker.ema_state:
                    self.assertAlmostEqual(
                        r_opt.iface_tracker.ema_state[k],
                        r_ref.iface_tracker.ema_state[k],
                        delta=1e-6,
                        msg=f"{mode}.ema.{k}",
                    )
                self.assertEqual(
                    set(r_opt.iface_tracker.prev_fold_dirs.keys()),
                    set(r_ref.iface_tracker.prev_fold_dirs.keys()),
                )
                for k in r_opt.iface_tracker.prev_fold_dirs:
                    self.assertTrue(
                        torch.allclose(
                            r_opt.iface_tracker.prev_fold_dirs[k],
                            r_ref.iface_tracker.prev_fold_dirs[k],
                            atol=1e-6,
                        ),
                        msg=f"{mode}.prev_fold_dirs.{k}",
                    )


class _ScalarReferenceHybridMuonAdamW(torch.optim.Optimizer):
    """Exact pre-optimization scalar loop reference implementation for regression equivalence."""

    def __init__(self, params, **defaults) -> None:
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    if g.ndim != 2:
                        continue
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(g, dtype=torch.float32)
                        state["momentum_buffer"] = buf
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps, use_bf16=False)
                    scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    step_t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1 ** step_t)
                    bc2 = 1.0 - (beta2 ** step_t)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)
        return loss


class HybridMuonAdamWTests(unittest.TestCase):
    def _build_mixed_model(self) -> nn.Module:
        class _MixedNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = mark_muon_trunk(
                    nn.ModuleList([
                        nn.Linear(32, 32, bias=False),
                        nn.Linear(32, 32, bias=False),
                        nn.Linear(32, 64, bias=False),
                        nn.Linear(32, 64, bias=False),
                        nn.Linear(64, 32, bias=True),
                        nn.Linear(64, 32, bias=True),
                    ])
                )
                self.head = mark_adamw(
                    nn.ModuleDict({
                        "proj": nn.Linear(32, 16, bias=True),
                        "conv": nn.Conv2d(4, 4, kernel_size=3, padding=1),
                    })
                )
                self.gate = nn.Parameter(torch.tensor(0.25))

        return _MixedNet()

    def test_batched_newton_schulz_matches_2d_reference(self) -> None:
        torch.manual_seed(17)
        for shp in ((16, 16), (16, 48), (48, 16)):
            g_batch = torch.randn(4, *shp, dtype=torch.float32)
            out_b = zeropower_via_newtonschulz5_batched(g_batch, steps=5, use_bf16=False)
            ref = torch.stack([zeropower_via_newtonschulz5(g_batch[i], steps=5, use_bf16=False) for i in range(4)])
            self.assertEqual(out_b.shape, g_batch.shape)
            self.assertEqual(out_b.dtype, g_batch.dtype)
            self.assertTrue(
                torch.allclose(out_b, ref, atol=1e-6),
                msg=f"shape={shp} max_diff={(out_b - ref).abs().max().item()}",
            )
        empty = torch.empty((0, 16, 16), dtype=torch.float32)
        self.assertEqual(zeropower_via_newtonschulz5_batched(empty, use_bf16=False).shape, (0, 16, 16))

        # Strict FP32 Newton-Schulz must ignore an outer BF16 autocast scope.
        g2d = torch.randn(16, 32, dtype=torch.float32)
        g3d = torch.randn(3, 16, 32, dtype=torch.float32)
        ref_2d = zeropower_via_newtonschulz5(g2d, steps=5, use_bf16=False)
        ref_3d = zeropower_via_newtonschulz5_batched(g3d, steps=5, use_bf16=False)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            ac_2d = zeropower_via_newtonschulz5(g2d, steps=5, use_bf16=False)
            ac_3d = zeropower_via_newtonschulz5_batched(g3d, steps=5, use_bf16=False)
        self.assertTrue(torch.equal(ac_2d, ref_2d))
        self.assertTrue(torch.equal(ac_3d, ref_3d))

    def test_default_strict_fp32_even_on_cuda_and_explicit_ns_bf16_opt_in(self) -> None:
        # Default signature must be strict IEEE FP32 (use_bf16=False).
        sig = inspect.signature(zeropower_via_newtonschulz5_batched)
        self.assertIs(sig.parameters["use_bf16"].default, False)

        m = self._build_mixed_model()
        opt = build_hybrid_muon_adamw(m, muon_lr=0.003, adamw_lr=0.001)
        for p in m.parameters():
            p.grad = torch.randn_like(p)

        seen_use_bf16: list[bool] = []
        orig_batched = muon_mod.zeropower_via_newtonschulz5_batched

        def _spy_batched(g_batch, steps=5, *, use_bf16=False):
            seen_use_bf16.append(bool(use_bf16))
            return orig_batched(g_batch, steps=steps, use_bf16=use_bf16)

        # Default HybridMuonAdamW.step() passes use_bf16=False.
        with mock.patch.object(muon_mod, "zeropower_via_newtonschulz5_batched", side_effect=_spy_batched):
            opt.step()
        self.assertTrue(seen_use_bf16)
        self.assertTrue(all(v is False for v in seen_use_bf16))

        # Even when param device reports type == "cuda", default _step_muon_group must pass use_bf16=False.
        seen_cuda_default: list[bool] = []
        seen_cuda_opt_in: list[bool] = []
        class _FakeCudaDevice:
            type = "cuda"

        fake_cuda_dev = _FakeCudaDevice()

        class _FakeCudaParam:
            def __init__(self, t: torch.Tensor) -> None:
                self._t = t
                self.device = fake_cuda_dev
                self.dtype = t.dtype
                self.shape = t.shape
                self.grad = torch.randn_like(t)

        fp_param = _FakeCudaParam(torch.randn(16, 16, dtype=torch.float32))
        buf_t = torch.zeros(16, 16, dtype=torch.float32)
        opt_dummy = HybridMuonAdamW([{"params": [torch.nn.Parameter(torch.zeros(2))], "use_muon": False}])
        opt_dummy.state[fp_param] = {"momentum_buffer": buf_t}

        def _spy_cuda(log_list):
            def _fn(g_batch, steps=5, *, use_bf16=False):
                log_list.append(bool(use_bf16))
                return orig_batched(g_batch, steps=steps, use_bf16=False)
            return _fn

        orig_fmul = torch._foreach_mul_
        orig_fadd_ = torch._foreach_add_

        def _unwrap(lst):
            return [x._t if isinstance(x, _FakeCudaParam) else x for x in lst]

        orig_to = torch.Tensor.to

        def _fake_to(self_t, *args, **kwargs):
            dev_arg = kwargs.get("device", args[0] if args else None)
            if dev_arg is fake_cuda_dev:
                return self_t
            return orig_to(self_t, *args, **kwargs)

        group_default = {"params": [fp_param], "momentum": 0.95, "nesterov": True, "ns_steps": 5, "use_muon": True}
        group_bf16 = {**group_default, "ns_bf16": True}
        with (
            mock.patch.object(torch.Tensor, "to", _fake_to),
            mock.patch.object(muon_mod, "zeropower_via_newtonschulz5_batched", side_effect=_spy_cuda(seen_cuda_default)),
            mock.patch.object(torch, "_foreach_mul_", side_effect=lambda lst, s: orig_fmul(_unwrap(lst), s)),
            mock.patch.object(torch, "_foreach_add_", side_effect=lambda a, b, **kw: orig_fadd_(_unwrap(a), _unwrap(b), **kw)),
        ):
            opt_dummy._step_muon_group(group_default, lr=0.002, wd=0.01)
        self.assertEqual(seen_cuda_default, [False])

        with (
            mock.patch.object(torch.Tensor, "to", _fake_to),
            mock.patch.object(muon_mod, "zeropower_via_newtonschulz5_batched", side_effect=_spy_cuda(seen_cuda_opt_in)),
            mock.patch.object(torch, "_foreach_mul_", side_effect=lambda lst, s: orig_fmul(_unwrap(lst), s)),
            mock.patch.object(torch, "_foreach_add_", side_effect=lambda a, b, **kw: orig_fadd_(_unwrap(a), _unwrap(b), **kw)),
        ):
            opt_dummy._step_muon_group(group_bf16, lr=0.002, wd=0.01)
        self.assertEqual(seen_cuda_opt_in, [True])

    def test_step_matches_scalar_reference_single_and_multi_step(self) -> None:
        for nesterov in (True, False):
            with self.subTest(nesterov=nesterov):
                torch.manual_seed(101 if nesterov else 202)
                m_opt = self._build_mixed_model()
                m_ref = deepcopy(m_opt)

                opt = build_hybrid_muon_adamw(
                    m_opt,
                    muon_lr=0.005,
                    adamw_lr=0.002,
                    weight_decay=0.01,
                    muon_weight_decay=0.02,
                    momentum=0.95,
                    nesterov=nesterov,
                    ns_steps=5,
                )
                ref_groups = []
                for g_opt, p_ref_list in zip(
                    opt.param_groups,
                    [
                        [dict(m_ref.named_parameters())[n] for n in [
                            nm for nm, pm in m_opt.named_parameters() if any(pm is gp for gp in g_opt["params"])
                        ]]
                        for g_opt in opt.param_groups
                    ],
                    strict=True,
                ):
                    g_copy = {k: v for k, v in g_opt.items() if k != "params"}
                    g_copy["params"] = p_ref_list
                    ref_groups.append(g_copy)
                ref_opt = _ScalarReferenceHybridMuonAdamW(ref_groups, lr=0.002, weight_decay=0.01)

                params_opt = list(m_opt.parameters())
                params_ref = list(m_ref.parameters())
                for step_idx in range(5):
                    for idx, (po, pr) in enumerate(zip(params_opt, params_ref, strict=True)):
                        # Exercise heterogeneous AdamW step_t buckets by skipping one param on step 0.
                        if step_idx == 0 and idx == len(params_opt) - 1:
                            po.grad = None
                            pr.grad = None
                            continue
                        g_val = torch.randn_like(po)
                        po.grad = g_val.clone()
                        pr.grad = g_val.clone()
                    opt.step()
                    ref_opt.step()

                    if step_idx in (0, 4):
                        for (nm, po), (_, pr) in zip(m_opt.named_parameters(), m_ref.named_parameters(), strict=True):
                            self.assertTrue(
                                torch.allclose(po, pr, atol=1e-6),
                                msg=f"step={step_idx} param={nm} max_diff={(po - pr).abs().max().item()}",
                            )
                            st_o = opt.state[po]
                            st_r = ref_opt.state[pr]
                            self.assertEqual(set(st_o.keys()), set(st_r.keys()), msg=nm)
                            for sk in st_o:
                                if isinstance(st_r[sk], torch.Tensor):
                                    self.assertEqual(st_o[sk].dtype, torch.float32)
                                    self.assertEqual(st_o[sk].shape, st_r[sk].shape)
                                    self.assertTrue(
                                        torch.allclose(st_o[sk], st_r[sk], atol=1e-6),
                                        msg=f"step={step_idx} state={nm}.{sk}",
                                    )
                                else:
                                    self.assertIs(type(st_o[sk]), int)
                                    self.assertEqual(st_o[sk], st_r[sk])

    def test_state_dict_bidirectional_compatibility(self) -> None:
        torch.manual_seed(404)
        m_ref = self._build_mixed_model()
        m_new = deepcopy(m_ref)
        m_rt = deepcopy(m_ref)

        opt_new = build_hybrid_muon_adamw(m_new, muon_lr=0.004, adamw_lr=0.002)
        opt_rt = build_hybrid_muon_adamw(m_rt, muon_lr=0.004, adamw_lr=0.002)

        # Build matching scalar reference optimizer.
        name_by_id = {id(p): n for n, p in m_new.named_parameters()}
        ref_named = dict(m_ref.named_parameters())
        ref_groups = []
        for g_opt in opt_new.param_groups:
            g_copy = {k: v for k, v in g_opt.items() if k != "params"}
            g_copy["params"] = [ref_named[name_by_id[id(p)]] for p in g_opt["params"]]
            ref_groups.append(g_copy)
        opt_ref = _ScalarReferenceHybridMuonAdamW(ref_groups, lr=0.002, weight_decay=1e-4)

        grads_all = [[torch.randn_like(p) for p in m_ref.parameters()] for _ in range(5)]

        # Run 3 steps on legacy scalar reference, then transfer state_dict -> HybridMuonAdamW.
        for s in range(3):
            for p, gv in zip(m_ref.parameters(), grads_all[s], strict=True):
                p.grad = gv.clone()
            opt_ref.step()

        m_new.load_state_dict(m_ref.state_dict())
        opt_new.load_state_dict(deepcopy(opt_ref.state_dict()))

        # Continue 2 more steps on both legacy scalar reference and HybridMuonAdamW.
        for s in range(3, 5):
            for p, gv in zip(m_ref.parameters(), grads_all[s], strict=True):
                p.grad = gv.clone()
            for p, gv in zip(m_new.parameters(), grads_all[s], strict=True):
                p.grad = gv.clone()
            opt_ref.step()
            opt_new.step()

        for (nm, pn), (_, pr) in zip(m_new.named_parameters(), m_ref.named_parameters(), strict=True):
            self.assertTrue(
                torch.allclose(pn, pr, atol=1e-6),
                msg=f"legacy->new mismatch on {nm}: {(pn - pr).abs().max().item()}",
            )

        # Reverse direction: HybridMuonAdamW state_dict -> fresh legacy scalar reference & fresh HybridMuonAdamW.
        new_sd = deepcopy(opt_new.state_dict())
        m_rt.load_state_dict(m_new.state_dict())
        opt_rt.load_state_dict(new_sd)

        m_ref2 = deepcopy(m_new)
        ref2_named = dict(m_ref2.named_parameters())
        ref2_groups = []
        for g_opt in opt_new.param_groups:
            g_copy = {k: v for k, v in g_opt.items() if k != "params"}
            g_copy["params"] = [ref2_named[name_by_id[id(p)]] for p in g_opt["params"]]
            ref2_groups.append(g_copy)
        opt_ref2 = _ScalarReferenceHybridMuonAdamW(ref2_groups, lr=0.002, weight_decay=1e-4)
        opt_ref2.load_state_dict(deepcopy(new_sd))

        extra_grads = [torch.randn_like(p) for p in m_rt.parameters()]
        for p, gv in zip(m_rt.parameters(), extra_grads, strict=True):
            p.grad = gv.clone()
        for p, gv in zip(m_ref2.parameters(), extra_grads, strict=True):
            p.grad = gv.clone()
        opt_rt.step()
        opt_ref2.step()

        for (nm, p1), (_, p2) in zip(m_rt.named_parameters(), m_ref2.named_parameters(), strict=True):
            self.assertTrue(
                torch.allclose(p1, p2, atol=1e-6),
                msg=f"new->legacy mismatch on {nm}: {(p1 - p2).abs().max().item()}",
            )


class BackboneFusedKernelParityTests(unittest.TestCase):
    def test_train_trunk_and_heads_match_full_forward_and_flops(self) -> None:
        from minimax_flow.pb_bvw import estimate_fwd_flops_per_state

        for game_name, d_model, n_heads in (
            ("xiangqi", 64, 4),
            ("gomoku15_multirule", 64, 4),
            ("go9", 64, 4),
        ):
            with self.subTest(game=game_name):
                torch.manual_seed(313)
                g = GAMES[game_name]
                pass_mode = "cls" if g.action_mode == "place_pass" else "legacy"
                m_full = BoardTransformer(
                    g,
                    d_model=d_model,
                    n_heads=n_heads,
                    depth=6,
                    arch="u_dw_ray",
                    value_bins=3,
                    pass_token_mode=pass_mode,
                    pos_mode="edge_dist",
                    d_outer_override=d_model,
                    d_inner_override=d_model // 2,
                    n_heads_override=n_heads,
                    ffn_hidden_override=d_model,
                    cond_mode="sc_ada",
                ).train()
                for p in m_full.parameters():
                    if p.numel() > 1 and float(p.abs().max().item()) == 0.0:
                        p.data.normal_(0.0, 0.02)
                m_fast = deepcopy(m_full).train()
                m_pol = deepcopy(m_full).train()

                st = g.initial_state()
                tok = torch.from_numpy(np.repeat(g.encode_tokens(st).astype(np.int64)[None], 4, axis=0))
                msk = torch.from_numpy(np.repeat(g.legal_mask(st)[None], 4, axis=0))

                out_full = m_full(tok, msk, tau=0.8, return_interface=True)
                loss_full = out_full["log_pi"].masked_fill(~msk, 0.0).sum() + out_full["v_logits"].sum() + out_full["field_logits"].sum()
                loss_full.backward()

                h_fast, hz_fast = m_fast.forward_v2_trunk(tok, return_interface=True)
                out_fast = m_fast.forward_train_heads(
                    h_fast, msk, tau=torch.tensor(0.8), policy_only=False, need_field_logits=True,
                )
                self.assertNotIn("A", out_fast)
                self.assertNotIn("sigma", out_fast)
                self.assertTrue(torch.allclose(h_fast, out_full["h"], atol=1e-5))
                assert hz_fast is not None
                self.assertTrue(torch.allclose(hz_fast, out_full["h_z"], atol=1e-5))
                self.assertTrue(torch.allclose(out_fast["log_pi"], out_full["log_pi"], atol=1e-5))
                self.assertTrue(torch.allclose(out_fast["v_logits"], out_full["v_logits"], atol=1e-5))
                self.assertTrue(torch.allclose(out_fast["field_logits"], out_full["field_logits"], atol=1e-5))
                loss_fast = out_fast["log_pi"].masked_fill(~msk, 0.0).sum() + out_fast["v_logits"].sum() + out_fast["field_logits"].sum()
                loss_fast.backward()

                for (nm, pf), (_, pq) in zip(m_full.named_parameters(), m_fast.named_parameters(), strict=True):
                    if pf.grad is None:
                        self.assertIsNone(pq.grad, msg=nm)
                    else:
                        assert pq.grad is not None
                        self.assertTrue(torch.allclose(pf.grad, pq.grad, atol=1e-5), msg=nm)

                # policy_only=True must leave value/field heads untouched while matching log_pi exactly.
                h_pol, _ = m_pol.forward_v2_trunk(tok, return_interface=False)
                out_pol = m_pol.forward_train_heads(h_pol, msk, tau=0.8, policy_only=True)
                self.assertEqual(set(out_pol.keys()), {"log_pi"})
                self.assertTrue(torch.allclose(out_pol["log_pi"], out_full["log_pi"], atol=1e-5))
                out_pol["log_pi"].masked_fill(~msk, 0.0).sum().backward()
                self.assertIsNone(m_pol.v_head.weight.grad)
                self.assertIsNone(m_pol.field_head.weight.grad)

                flops = estimate_fwd_flops_per_state(m_full, g)
                self.assertGreater(flops, 0.0)

    def test_cuda_triton_swiglu_dwconv_and_pascal_fallback(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        import torch.nn.functional as F
        import minimax_flow.ray_scan_triton as rst
        from minimax_flow.backbone_triton import (
            fused_dwconv3x3_nlc_add,
            fused_swiglu_gate,
            triton_backbone_available,
        )
        from minimax_flow.los_attn_triton import triton_los_attn_available

        dev = torch.device("cuda")
        if torch.cuda.get_device_capability(dev)[0] >= 7 and rst.HAS_TRITON:
            torch.manual_seed(42)
            # 1. Fused SwiGLU FP32 & BF16/FP16 + B=0
            z = torch.randn(8, 19, 128, device=dev, dtype=torch.float32, requires_grad=True)
            dy = torch.randn(8, 19, 64, device=dev, dtype=torch.float32)
            u_r, v_r = z.chunk(2, dim=-1)
            y_r = F.silu(u_r) * v_r
            y_r.backward(dy)
            g_r = z.grad.clone()
            z.grad = None
            y_t = fused_swiglu_gate(z)
            y_t.backward(dy)
            self.assertLess(float((y_r - y_t).abs().max().item()), 1e-5)
            self.assertLess(float((g_r - z.grad).abs().max().item()), 1e-5)
            self.assertEqual(fused_swiglu_gate(torch.empty((0, 9, 64), device=dev)).shape, (0, 9, 32))

            # 2. Fused NLC 3x3 depthwise conv + residual (including autocast FP32 weight + FP16/BF16 activations)
            v = torch.randn(6, 23, 64, device=dev, dtype=torch.float32, requires_grad=True)
            out0 = torch.randn(6, 23, 64, device=dev, dtype=torch.float32, requires_grad=True)
            conv = nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False, device=dev, dtype=torch.float32)
            dy_c = torch.randn_like(out0)

            vc = v[:, 1:21, :].transpose(1, 2).contiguous().view(6, 64, 4, 5)
            y_ref = out0 + F.pad(conv(vc).flatten(2).transpose(1, 2), (0, 0, 1, 2))
            y_ref.backward(dy_c)
            dv_ref, dw_ref, dout_ref = v.grad.clone(), conv.weight.grad.clone(), out0.grad.clone()

            v.grad = conv.weight.grad = out0.grad = None
            y_tri = fused_dwconv3x3_nlc_add(v, conv.weight, out0, rows=4, cols=5, cell_start=1)
            y_tri.backward(dy_c)
            self.assertLess(float((y_ref - y_tri).abs().max().item()), 2e-5)
            self.assertLess(float((dv_ref - v.grad).abs().max().item()), 5e-5)
            self.assertLess(float((dw_ref - conv.weight.grad).abs().max().item()), 5e-5)
            self.assertTrue(torch.equal(dout_ref, out0.grad))

            # Frozen weight branch (needs_w=False)
            conv.weight.requires_grad_(False)
            v.grad = conv.weight.grad = out0.grad = None
            fused_dwconv3x3_nlc_add(v, conv.weight, out0, rows=4, cols=5, cell_start=1).sum().backward()
            self.assertIsNotNone(v.grad)
            self.assertIsNone(conv.weight.grad)

        # 3. Compiled u_ray2 and u_los forward+backward (verifying custom_op register_fake contiguity metadata)
        major_cc, _ = torch.cuda.get_device_capability(dev)
        if major_cc >= 7 and hasattr(torch, "compile"):
            import warnings
            g4_c = GAMES["othello4"]
            tok4_c = torch.zeros((2, g4_c.n_cells), dtype=torch.long, device=dev)
            msk4_c = torch.ones((2, g4_c.n_actions), dtype=torch.bool, device=dev)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*TensorFloat32.*", category=UserWarning)
                warnings.filterwarnings("ignore", message=".*Not enough SMs.*", category=UserWarning)
                for arch_c in ("u_ray2", "u_los"):
                    m_c = BoardTransformer(
                        g4_c, d_model=32, n_heads=2, depth=2, arch=arch_c, value_bins=3,
                        d_outer_override=32, d_inner_override=32, n_heads_override=2, ffn_hidden_override=64,
                    ).to(dev)
                    fn_c = torch.compile(lambda t: m_c.forward_v2_trunk(t, return_interface=False, use_outer_compile=False)[0], mode="default")
                    h_c = fn_c(tok4_c)
                    out_c = m_c.forward_train_heads(h_c, msk4_c, tau=1.0, policy_only=False)
                    (out_c["v"].sum() + out_c["log_pi"].sum()).backward()

        # 4. Pascal SM 6.1 simulation must disable Triton ops & Inductor wrappers and cleanly execute PyTorch/cuDNN fallbacks
        saved_cache = dict(rst._SM_OK_CACHE)
        try:
            rst._SM_OK_CACHE.clear()
            with mock.patch("torch.cuda.get_device_capability", return_value=(6, 1)):
                probe = torch.zeros((2, 16, 32), device=dev, dtype=torch.float32)
                self.assertFalse(rst.triton_ray_scan_available(probe, 16))
                self.assertFalse(triton_backbone_available(probe))
                self.assertFalse(triton_los_attn_available(probe, 16, 16))
                g4 = GAMES["othello4"]
                cfg_pas = _mini_cfg(n_parallel_sp=1)
                cfg_pas.arch = "u_dw_ray"
                cfg_pas.d_model = 32
                cfg_pas.n_heads = 2
                cfg_pas.d_inner_override = 32
                cfg_pas.n_outer_override = 1
                cfg_pas.ffn_hidden_override = 64
                cfg_pas.compile_train = True
                cfg_pas.compile_eval = True
                m_pas, eval_pas, pas_compiled = _build_gumbel_model_and_eval(g4, cfg_pas, dev)
                self.assertFalse(pas_compiled)
                self.assertIs(eval_pas, m_pas)
                tok4 = torch.zeros((2, g4.n_cells), dtype=torch.long, device=dev)
                msk4 = torch.ones((2, g4.n_actions), dtype=torch.bool, device=dev)
                out_p = m_pas(tok4, msk4, tau=1.0)
                (out_p["v"].sum() + out_p["log_pi"].sum()).backward()
        finally:
            rst._SM_OK_CACHE.clear()
            rst._SM_OK_CACHE.update(saved_cache)


class AdaptiveGPUTierAndCUDAGraphTests(unittest.TestCase):
    def test_interface_hook_static_bufs_match_dict_across_steps(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for mode in ("interface_fixed", "rmsnorm_cos", "rmsnorm_cos_ema"):
            with self.subTest(mode=mode):
                torch.manual_seed(808)
                d = 16
                bsz = 8
                tr_dict = InterfaceGradTracker(d)
                tr_buf = InterfaceGradTracker(d)
                s_ua1 = torch.zeros((d,), dtype=torch.float32, device=dev)
                s_ua2 = torch.zeros((d,), dtype=torch.float32, device=dev)
                s_has_p = torch.zeros((), dtype=torch.bool, device=dev)
                s_row_idx = torch.arange(bsz, dtype=torch.long, device=dev).unsqueeze(1)
                s_m1 = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
                s_folds_ok = torch.zeros((), dtype=torch.bool, device=dev)
                s_shw_ok = torch.zeros((), dtype=torch.bool, device=dev)
                s_shw_buf = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                s_ema = {
                    k: (torch.zeros((), dtype=torch.float32, device=dev), torch.zeros((), dtype=torch.bool, device=dev))
                    for k in ("cos", "null_cos", "null_cos_hd")
                }

                for step_i, fsplit in enumerate((3, 5, 2, 6)):
                    r_g = torch.randn(bsz, 17, d, device=dev, dtype=torch.float32)
                    f_c = torch.randn(bsz, 16, d, device=dev, dtype=torch.float32)
                    h_z = torch.randn(bsz, 17, d, device=dev, dtype=torch.float32)
                    sh_np = np.array([(i % 2 == 0) for i in range(bsz)], dtype=bool)
                    w_np = pb_bvw_mod._build_sub_half_weights_np(sh_np, fsplit)
                    shw = torch.from_numpy(w_np).to(device=dev) if w_np is not None else None

                    if "u_a1" in tr_buf.prev_fold_dirs:
                        s_ua1.copy_(tr_buf.prev_fold_dirs["u_a1"])
                        s_ua2.copy_(tr_buf.prev_fold_dirs["u_a2"])
                        s_has_p.fill_(True)
                    else:
                        s_ua1.zero_(); s_ua2.zero_(); s_has_p.fill_(False)
                    for ek, (vb, hb) in s_ema.items():
                        if ek in tr_buf.ema_state:
                            vb.fill_(float(tr_buf.ema_state[ek])); hb.fill_(True)
                        else:
                            vb.zero_(); hb.fill_(False)
                    torch.lt(s_row_idx, fsplit, out=s_m1)
                    s_folds_ok.fill_(True)
                    if shw is not None:
                        s_shw_buf.copy_(shw)
                        s_shw_ok.fill_(True)
                    else:
                        s_shw_buf.zero_()
                        s_shw_ok.fill_(False)

                    hm_d, pe_d, pfd_d = {}, {}, {}
                    hk_d = _make_interface_grad_hook(
                        f_cells=f_c, h_z_det=h_z, fold_split=fsplit, folds_disjoint=True,
                        balance_mode=mode, fixed_rho=0.25, metrics_out=hm_d, sub_half_w=shw,
                        ema_state=tr_dict.ema_state, ema_beta=0.9, persistent_ok=True,
                        pending_ema_out=pe_d, prev_fold_dirs=tr_dict.prev_fold_dirs, pending_fold_dirs_out=pfd_d,
                    )
                    out_d = hk_d(r_g)
                    tr_dict.record_step(hm_d, 0.5, pe_d, pfd_d, True)

                    hm_b, pe_b, pfd_b, dh_b = {}, {}, {}, {}
                    hk_b = _make_interface_grad_hook(
                        f_cells=f_c, h_z_det=h_z, fold_split=0, folds_disjoint=True,
                        balance_mode=mode, fixed_rho=0.25, metrics_out=hm_b, sub_half_w=s_shw_buf,
                        ema_beta=0.9, deferred_out=dh_b,
                        prev_fold_dirs_bufs=(s_ua1, s_ua2, s_has_p), ema_state_bufs=s_ema,
                        fold_mask_bufs=(s_m1, s_folds_ok, s_shw_ok),
                    )
                    out_b = hk_b(r_g)
                    pb_bvw_mod._unpack_interface_hook_state(
                        dh_b["packed_hook"].cpu().tolist(),
                        balance_mode=mode, metrics_out=hm_b, pending_ema_out=pe_b, pending_fold_dirs_out=pfd_b,
                        cand_u_a1=dh_b["cand_u_a1"], cand_u_a2=dh_b["cand_u_a2"],
                    )
                    tr_buf.record_step(hm_b, 0.5, pe_b, pfd_b, True)

                    self.assertTrue(torch.allclose(out_d, out_b, atol=1e-6), msg=f"{mode} step={step_i}")
                for mk in tr_dict.summary():
                    self.assertAlmostEqual(float(tr_dict.summary()[mk]), float(tr_buf.summary()[mk]), places=5)

    def test_cuda_fused_adamw_resume_and_full_step_cudagraph_tiers(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        import io
        import warnings
        from minimax_flow.pb_bvw import _build_adamw_optimizer, select_amp_dtype

        dev = torch.device("cuda")
        g = GAMES["othello4"]
        cfg = _mini_cfg(n_parallel_sp=1)
        cfg.arch = "u_dw_ray"
        cfg.d_model = 32
        cfg.n_heads = 2
        cfg.depth = 3
        cfg.d_inner_override = 32
        cfg.n_outer_override = 1
        cfg.ffn_hidden_override = 64
        cfg.node_batch_size = 8
        cfg.td_batch_size = 8
        cfg.intra_tree_policy = True
        cfg.field_balance_mode = "rmsnorm_cos_ema"
        cfg.compile_train = True
        cfg.compile_train_mode = "default"
        cfg.use_grad_checkpoint = False

        # 1. _build_adamw_optimizer preserves fused=True after loading unfused ckpt AND fused=False on CPU after loading fused ckpt
        m_cuda = _build_gumbel_model_and_eval(g, cfg, dev)[0].train()
        opt_fused = _build_adamw_optimizer(m_cuda, lr=1e-3, weight_decay=1e-2, decouple_wd_groups=True)
        self.assertTrue(bool(opt_fused.defaults.get("fused", False)))
        self.assertTrue(all(bool(pg.get("fused", False)) for pg in opt_fused.param_groups))

        m_unfused = deepcopy(m_cuda)
        opt_unfused = torch.optim.AdamW(
            [{"params": [dict(m_unfused.named_parameters())[n] for n, p in m_cuda.named_parameters() if any(p is gp for gp in pg["params"])],
              "lr": pg["lr"], "weight_decay": pg["weight_decay"], "betas": pg["betas"]}
             for pg in opt_fused.param_groups],
            fused=False,
        )
        for _ in range(2):
            for p in m_unfused.parameters():
                p.grad = torch.randn_like(p)
            opt_unfused.step()
        raw_buf = io.BytesIO()
        torch.save({"m": m_unfused.state_dict(), "o": opt_unfused.state_dict()}, raw_buf)
        raw_buf.seek(0)
        ck_cpu = torch.load(raw_buf, map_location="cpu", weights_only=False)
        m_cuda.load_state_dict(ck_cpu["m"])
        opt_fused.load_state_dict(ck_cpu["o"])
        pb_bvw_mod._sync_adamw_fused_after_load(opt_fused)
        self.assertTrue(all(bool(pg.get("fused", False)) for pg in opt_fused.param_groups))
        self.assertTrue(bool(getattr(opt_fused, "_step_supports_amp_scaling", False)))
        sc_resume = torch.amp.GradScaler("cuda", enabled=True, init_scale=1.0)
        sc_resume.scale(next(m_cuda.parameters()).sum() * 0.0).backward()
        for p1, p2 in zip(m_unfused.parameters(), m_cuda.parameters(), strict=True):
            g_step = torch.randn_like(p1)
            p1.grad = g_step.clone()
            p2.grad = g_step.clone()
        opt_unfused.step()
        sc_resume.step(opt_fused)
        sc_resume.update()
        for p1, p2 in zip(m_unfused.parameters(), m_cuda.parameters(), strict=True):
            self.assertTrue(torch.allclose(p1, p2, atol=1e-6))

        # Fused CUDA checkpoint -> CPU AdamW(fused=False) roundtrip
        fused_buf = io.BytesIO()
        torch.save({"m": m_cuda.state_dict(), "o": opt_fused.state_dict()}, fused_buf)
        fused_buf.seek(0)
        ck_from_fused = torch.load(fused_buf, map_location="cpu", weights_only=False)
        m_cpu = deepcopy(m_cuda).cpu().train()
        opt_cpu = _build_adamw_optimizer(m_cpu, lr=1e-3, weight_decay=1e-2, decouple_wd_groups=True)
        m_cpu.load_state_dict(ck_from_fused["m"])
        opt_cpu.load_state_dict(ck_from_fused["o"])
        pb_bvw_mod._sync_adamw_fused_after_load(opt_cpu)
        self.assertFalse(any(bool(pg.get("fused", False)) for pg in opt_cpu.param_groups))
        for p in m_cpu.parameters():
            p.grad = torch.randn_like(p)
        opt_cpu.step()

        # 2. Tier 3 Full-Step CUDAGraph vs Eager parity across varying fold_split + unused sigma_head grad=None + TF32 restore
        major, minor = torch.cuda.get_device_capability(dev)
        if major >= 8:
            orig_tf32_m = torch.backends.cuda.matmul.allow_tf32
            orig_tf32_c = torch.backends.cudnn.allow_tf32
            orig_prec = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            try:
                torch.manual_seed(606)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*Not enough SMs.*", category=UserWarning)
                    m_cg = _build_gumbel_model_and_eval(g, cfg, dev)[0].train()
                    for nm, p in m_cg.named_parameters():
                        if not nm.startswith("sigma_head.") and p.numel() > 1 and float(p.abs().max().item()) == 0.0:
                            p.data.normal_(0.0, 0.02)
                    sigma_bias_init = float(m_cg.sigma_head.bias.item())
                    m_eg = deepcopy(m_cg).train()
                    m_eg._compiled_train_outer = None

                    def _mk_runner(mdl: BoardTransformer, allow_compile: bool) -> _GumbelStepRunner:
                        c_use = deepcopy(cfg)
                        c_use.compile_train = allow_compile
                        amp_dt, use_sc = select_amp_dtype(dev, allow_fp16=True)
                        # Use decouple_wd_groups=False + weight_decay=0.1 to verify unused sigma_head.bias gets NO weight decay!
                        opt = _build_adamw_optimizer(mdl, lr=1e-3, weight_decay=0.1, decouple_wd_groups=False)
                        sc = torch.amp.GradScaler("cuda", enabled=use_sc)
                        fids = {id(p) for p in mdl.field_head.parameters()}
                        tp = [p for p in mdl.parameters() if p.requires_grad]
                        nf = [p for p in tp if id(p) not in fids]
                        fh = [p for p in mdl.field_head.parameters() if p.requires_grad]
                        with mock.patch("torch.cuda.get_device_properties") as m_props:
                            # Simulate 16GB consumer Ada card (~15.99 GiB after VBIOS carveout) hitting >= 15 GiB tier.
                            m_props.return_value = SimpleNamespace(
                                major=major, minor=minor, total_memory=int(15.9 * (1024 ** 3)),
                            )
                            return _GumbelStepRunner(
                                model=mdl, optimizer=opt, scaler=sc, cfg=c_use, device=dev,
                                amp_dtype=amp_dt, use_scaler=use_sc, is_iface_mode=True, use_field=True,
                                trunk_params=tp, non_field_params=nf, field_head_params=fh,
                                iface_tracker=InterfaceGradTracker(mdl.d_model),
                                flop_ledger=FlopLedger.for_model(mdl, g, c_use),
                                auto_grad_checkpoint=True,
                            )

                    r_cg = _mk_runner(m_cg, True)
                    r_eg = _mk_runner(m_eg, False)
                    self.assertTrue(r_cg._can_cudagraph)
                    self.assertIsNone(r_cg._cg_runner)  # lazily constructed on first train_step
                    self.assertFalse(r_eg._can_cudagraph)

                    st0 = g.initial_state()
                    tok0 = g.encode_tokens(st0).astype(np.int64)
                    msk0 = g.legal_mask(st0)
                    pi0 = msk0.astype(np.float32); pi0 /= pi0.sum()
                    rng = np.random.default_rng(77)

                    # Exercise varying fold_split AND intra buckets: (0, 5), (6, 8), (15, 11), (6, 4)
                    for step_i, (k_i, fsplit_i) in enumerate(((0, 5), (6, 8), (15, 11), (6, 4))):
                        bsz = 16
                        iw = np.zeros((bsz,), dtype=np.float32)
                        iw[:k_i] = 1.0
                        raw_b = {
                            "tokens": np.repeat(tok0[None], bsz, axis=0),
                            "masks": np.repeat(msk0[None], bsz, axis=0),
                            "pi_tgt": np.repeat(pi0[None], bsz, axis=0),
                            "has_pi": np.ones((bsz,), dtype=bool),
                            "v_tgt": rng.uniform(-1.0, 1.0, size=bsz).astype(np.float32),
                            "draw_prob": np.zeros((bsz,), dtype=np.float32),
                            "field_tgt": rng.integers(0, 3, size=(bsz, g.n_cells), dtype=np.int64),
                            "fold_split": fsplit_i,
                            "folds_disjoint": True,
                            "persistent_ok": True,
                            "sub_half": np.array([True, False] * 8, dtype=bool),
                            "intra_tokens": np.repeat(tok0[None], bsz, axis=0),
                            "intra_masks": np.repeat(msk0[None], bsz, axis=0),
                            "intra_pi_tgt": np.repeat(pi0[None], bsz, axis=0),
                            "intra_w": iw,
                        }
                        staged = _stage_train_batch(raw_b, cfg=cfg, use_field=True, pin_memory=False)
                        l_cg, rows_cg, ok_cg = r_cg.train_step(staged, np.random.default_rng(step_i), 0.9)
                        l_eg, rows_eg, ok_eg = r_eg.train_step(staged, np.random.default_rng(step_i), 0.9)
                        self.assertEqual((rows_cg, ok_cg), (bsz + k_i, True))
                        self.assertEqual((rows_eg, ok_eg), (bsz + k_i, True))
                        self.assertAlmostEqual(l_cg, l_eg, delta=2e-2)

                    # Verify varying fold_split & intra counts did NOT spawn extra graphs: only {0, 16}!
                    assert r_cg._cg_runner is not None
                    self.assertEqual(set(r_cg._cg_runner._graphs.keys()), {0, 16})

                    # Verify unused sigma_head kept grad=None and zero weight-decay drift!
                    self.assertIsNone(m_cg.sigma_head.bias.grad)
                    self.assertEqual(float(m_cg.sigma_head.bias.item()), sigma_bias_init)

                    # Verify TF32 & matmul precision caller state was restored after train_step!
                    self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                    self.assertFalse(torch.backends.cudnn.allow_tf32)
                    self.assertEqual(torch.get_float32_matmul_precision(), "highest")

                    for (nm, pc), (_, pe) in zip(m_cg.named_parameters(), m_eg.named_parameters(), strict=True):
                        self.assertTrue(
                            torch.allclose(pc, pe, atol=1e-2),
                            msg=f"{nm} max_diff={(pc - pe).abs().max().item()}",
                        )
                    self.assertEqual(r_cg.iface_tracker.steps, 4)
                    self.assertEqual(r_cg.iface_tracker.rho_null_steps, 3)

                    # Verify eval_grad_ratios does not invalidate CUDAGraph grad buffers on subsequent replay!
                    buf = RootReplayBuffer(64, g.n_cells, g.n_actions, store_intra=True)
                    buf.add_batch(
                        tokens=raw_b["tokens"], masks=raw_b["masks"], pis=raw_b["pi_tgt"],
                        vs=raw_b["v_tgt"], fields=raw_b["field_tgt"], has_pi=raw_b["has_pi"],
                        draw_probs=raw_b["draw_prob"], intra_tokens=raw_b["intra_tokens"],
                        intra_masks=raw_b["intra_masks"], intra_pis=raw_b["intra_pi_tgt"], intra_ws=raw_b["intra_w"],
                    )
                    _ = r_cg.eval_grad_ratios(buf, np.random.default_rng(9), 16, None, True, 0.9)
                    staged_after = _stage_train_batch(raw_b, cfg=cfg, use_field=True, pin_memory=False)
                    _, _, ok_after = r_cg.train_step(staged_after, np.random.default_rng(99), 0.9)
                    self.assertTrue(ok_after)
                    self.assertIsNone(m_cg.sigma_head.bias.grad)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = orig_tf32_m
                torch.backends.cudnn.allow_tf32 = orig_tf32_c
                torch.set_float32_matmul_precision(orig_prec)

        # 3. Turing FP16 + GradScaler Tier 2 execution (also validates <=24 GiB mixed-node Tier 2 path)
        m_turing = deepcopy(m_cuda).train()
        m_turing._compiled_train_outer = None
        opt_tur = _build_adamw_optimizer(m_turing, lr=1e-3, weight_decay=1e-2)
        sc_tur = torch.amp.GradScaler("cuda", enabled=True)
        fids_t = {id(p) for p in m_turing.field_head.parameters()}
        tp_t = [p for p in m_turing.parameters() if p.requires_grad]
        r_tur = _GumbelStepRunner(
            model=m_turing, optimizer=opt_tur, scaler=sc_tur, cfg=cfg, device=dev,
            amp_dtype=torch.float16, use_scaler=True, is_iface_mode=True, use_field=True,
            trunk_params=tp_t, non_field_params=[p for p in tp_t if id(p) not in fids_t],
            field_head_params=[p for p in m_turing.field_head.parameters() if p.requires_grad],
            iface_tracker=InterfaceGradTracker(m_turing.d_model),
            flop_ledger=FlopLedger.for_model(m_turing, g, cfg),
        )
        self.assertFalse(r_tur._can_cudagraph)
        if major >= 7 and hasattr(torch, "compile"):
            self.assertIsNotNone(r_tur._compiled_suite)
        st0 = g.initial_state()
        tok0 = g.encode_tokens(st0).astype(np.int64)
        msk0 = g.legal_mask(st0)
        pi0 = msk0.astype(np.float32); pi0 /= pi0.sum()
        b_tur = _stage_train_batch({
            "tokens": np.repeat(tok0[None], 16, axis=0),
            "masks": np.repeat(msk0[None], 16, axis=0),
            "pi_tgt": np.repeat(pi0[None], 16, axis=0),
            "has_pi": np.ones((16,), dtype=bool),
            "v_tgt": np.zeros((16,), dtype=np.float32),
            "draw_prob": np.zeros((16,), dtype=np.float32),
            "field_tgt": np.zeros((16, g.n_cells), dtype=np.int64),
            "fold_split": 8, "folds_disjoint": True, "persistent_ok": True,
            "intra_tokens": np.repeat(tok0[None], 16, axis=0),
            "intra_masks": np.repeat(msk0[None], 16, axis=0),
            "intra_pi_tgt": np.repeat(pi0[None], 16, axis=0),
            "intra_w": np.ones((16,), dtype=np.float32),
        }, cfg=cfg, use_field=True, pin_memory=False)
        for s_idx in range(2):
            _, _, ok_t = r_tur.train_step(b_tur, np.random.default_rng(s_idx), 1.0)
            self.assertTrue(ok_t)
        self.assertIsNone(m_turing.sigma_head.bias.grad)

    def test_compiled_trunk_cls_pool_sc_ada_trained_scale_no_nan(self) -> None:
        """Regression for Inductor `amax` backward `0/0` NaN when `sc_ada` outer block epilogue fuses into `GlobalPoolToCLS`."""
        import warnings
        from minimax_flow.backbone_v2 import GlobalPoolToCLS
        from minimax_flow.pb_bvw import _build_adamw_optimizer, select_amp_dtype

        # 1. CPU unmasked + masked (including empty-mask row) backward sanity with trained-scale weights
        torch.manual_seed(912)
        pool_cpu = GlobalPoolToCLS(32)
        pool_cpu.up.weight.data.normal_(0.0, 0.25)
        h_cpu = torch.randn(4, 17, 32, requires_grad=True)
        y_cpu = pool_cpu(h_cpu)
        y_cpu.square().mean().backward()
        assert h_cpu.grad is not None
        self.assertTrue(torch.isfinite(h_cpu.grad).all().item())

        h_msk = torch.randn(3, 17, 32, requires_grad=True)
        vmask = torch.ones(3, 16, dtype=torch.bool)
        vmask[1, 8:] = False
        vmask[2, :] = False  # degenerate all-False row must not produce NaN
        y_msk = pool_cpu(h_msk, valid_cell_mask=vmask)
        y_msk.square().mean().backward()
        assert h_msk.grad is not None
        self.assertTrue(torch.isfinite(h_msk.grad).all().item())

        if not torch.cuda.is_available():
            return
        dev = torch.device("cuda")
        major, minor = torch.cuda.get_device_capability(dev)
        if major < 7 or not hasattr(torch, "compile"):
            return

        g = GAMES["xiangqi"]
        cfg = _mini_cfg(n_parallel_sp=1)
        cfg.arch = "u_dw_ray"
        cfg.pos_mode = "edge_dist"
        cfg.edge_dist_k = 9
        cfg.stem_mode = "none"
        cfg.d_model = 128
        cfg.n_heads = 4
        cfg.depth = 6
        cfg.d_inner_override = 64
        cfg.n_outer_override = 2
        cfg.ffn_hidden_override = 128
        cfg.cond_mode = "sc_ada"
        cfg.cond_start_layer = 1
        cfg.cond_norm = False
        cfg.value_bins = 3
        cfg.node_batch_size = 16
        cfg.td_batch_size = 16
        cfg.intra_tree_policy = True
        cfg.field_balance_mode = "interface_fixed"
        cfg.compile_train = True
        cfg.compile_train_mode = "default"
        cfg.use_grad_checkpoint = False

        torch.manual_seed(9120)
        warnings.filterwarnings(
            "ignore", message="Implicitly cleaning up <TemporaryDirectory.*", category=ResourceWarning,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Not enough SMs.*", category=UserWarning)
            m_cmp = _build_gumbel_model_and_eval(g, cfg, dev)[0].train()
            # Perturb all zero-init projections/gates to trained-checkpoint scale so BF16 epilogue rounding is active
            for nm, p in m_cmp.named_parameters():
                if not nm.startswith("sigma_head.") and float(p.abs().max().item()) == 0.0:
                    p.data.normal_(0.0, 0.25)
            m_eag = deepcopy(m_cmp).train()
            m_eag._compiled_train_outer = None

            amp_dt, use_sc = select_amp_dtype(dev, allow_fp16=True)

            def _make(mdl: BoardTransformer, compiled: bool) -> _GumbelStepRunner:
                c = deepcopy(cfg)
                c.compile_train = compiled
                opt = _build_adamw_optimizer(mdl, lr=3e-4, weight_decay=1e-2, decouple_wd_groups=True)
                sc = torch.amp.GradScaler("cuda", enabled=use_sc)
                fids = {id(p) for p in mdl.field_head.parameters()}
                tp = [p for p in mdl.outer_blocks[-1].parameters() if p.requires_grad]
                all_p = [p for p in mdl.parameters() if p.requires_grad]
                with mock.patch("torch.cuda.get_device_properties") as m_props:
                    m_props.return_value = SimpleNamespace(
                        major=major, minor=minor, total_memory=int(24 * (1024 ** 3)),
                    )
                    return _GumbelStepRunner(
                        model=mdl, optimizer=opt, scaler=sc, cfg=c, device=dev,
                        amp_dtype=amp_dt, use_scaler=use_sc, is_iface_mode=True, use_field=True,
                        trunk_params=tp, non_field_params=[p for p in all_p if id(p) not in fids],
                        field_head_params=[p for p in mdl.field_head.parameters() if p.requires_grad],
                        iface_tracker=InterfaceGradTracker(mdl.d_model),
                        flop_ledger=FlopLedger.for_model(mdl, g, c),
                    )

            r_cmp = _make(m_cmp, True)
            r_eag = _make(m_eag, False)
            self.assertIsNotNone(r_cmp._compiled_suite)

            rng = np.random.default_rng(912)
            bsz = 32
            toks = np.zeros((bsz, g.n_cells), dtype=np.int64)
            msks = np.zeros((bsz, g.n_actions), dtype=bool)
            pis = np.zeros((bsz, g.n_actions), dtype=np.float32)
            st = g.initial_state()
            for i in range(bsz):
                if g.terminal_value(st) is not None:
                    st = g.initial_state()
                toks[i] = g.encode_tokens(st).astype(np.int64)
                lm = g.legal_mask(st)
                msks[i] = lm
                lidx = np.flatnonzero(lm)
                pis[i, lidx] = rng.dirichlet(np.ones(len(lidx))).astype(np.float32)
                st = g.step(st, int(lidx[int(rng.integers(0, len(lidx)))]))

            raw_b = {
                "tokens": toks,
                "masks": msks,
                "pi_tgt": pis,
                "has_pi": np.ones((bsz,), dtype=bool),
                "v_tgt": rng.uniform(-1.0, 1.0, size=bsz).astype(np.float32),
                "draw_prob": rng.uniform(0.0, 0.3, size=bsz).astype(np.float32),
                "field_tgt": rng.integers(0, 3, size=(bsz, g.n_cells), dtype=np.int64),
                "fold_split": 16,
                "folds_disjoint": True,
                "persistent_ok": True,
                "sub_half": np.array([True, False] * (bsz // 2), dtype=bool),
                "intra_tokens": toks,
                "intra_masks": msks,
                "intra_pi_tgt": pis,
                "intra_w": np.ones((bsz,), dtype=np.float32),
            }
            staged = _stage_train_batch(raw_b, cfg=cfg, use_field=True, pin_memory=False)
            for s_i in range(2):
                l_c, _, ok_c = r_cmp.train_step(staged, np.random.default_rng(s_i), 1.0)
                l_e, _, ok_e = r_eag.train_step(staged, np.random.default_rng(s_i), 1.0)
                self.assertTrue(ok_c)
                self.assertTrue(ok_e)
                assert r_cmp.last_grad_norm is not None and r_eag.last_grad_norm is not None
                self.assertTrue(math.isfinite(r_cmp.last_grad_norm))
                self.assertAlmostEqual(l_c, l_e, delta=3e-2)
                self.assertAlmostEqual(r_cmp.last_grad_norm, r_eag.last_grad_norm, delta=0.15)

    def test_cudagraph_single_intra_bucket_headroom_guard_and_checkpoint_diag(self) -> None:
        self.assertEqual(pb_bvw_mod._FullStepCUDAGraphRunner._select_intra_bucket(512, 0), 0)
        for k_val in (1, 64, 384, 512):
            self.assertEqual(pb_bvw_mod._FullStepCUDAGraphRunner._select_intra_bucket(512, k_val), 512)

        # Headroom guard clears private pool & triggers fallback when capture leaves < max(2GiB, 1/8) free VRAM.
        runner_stub = object.__new__(pb_bvw_mod._FullStepCUDAGraphRunner)
        runner_stub.device = torch.device("cpu")
        runner_stub.model = mock.Mock()
        runner_stub._cap_stream = mock.Mock()
        runner_stub._pool = "pool_initial"
        runner_stub._pool_reserved_bytes = 0
        runner_stub._graphs = {}
        runner_stub._active_pairs = [("p", "g")]
        runner_stub._grad_buffers = ["g"]
        events: list[str] = []
        runner_stub.ensure_grad_buffers = lambda: events.append("ensure")
        runner_stub._run_body = lambda *args, **kwargs: events.append("capture" if "inside_graph" in events else "warmup")
        fake_stream = mock.Mock()

        @contextlib.contextmanager
        def _fake_graph_ctx(*_args, **_kwargs):
            events.append("inside_graph")
            try:
                yield
            finally:
                events.remove("inside_graph")

        with (
            mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream),
            mock.patch.object(torch.cuda, "stream", return_value=contextlib.nullcontext()),
            mock.patch.object(torch.cuda, "graph_pool_handle", return_value="pool_reset"),
            mock.patch.object(torch.cuda, "CUDAGraph", return_value="graph_obj"),
            mock.patch.object(torch.cuda, "graph", side_effect=_fake_graph_ctx),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: events.append("empty_cache")),
            mock.patch.object(torch.cuda, "memory_reserved", side_effect=[1 * 1024**3, 9 * 1024**3]),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(1 * 1024**3, 22 * 1024**3)),
        ):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                runner_stub._capture_graph(512, 0)
        self.assertEqual(events[:6], ["ensure", "warmup", "warmup", "warmup", "empty_cache", "capture"])
        self.assertEqual(runner_stub._graphs, {})
        self.assertEqual(runner_stub._pool, "pool_reset")
        self.assertEqual(runner_stub._pool_reserved_bytes, 0)

        # Model forward & forward_v2_trunk must skip _compiled_train_outer when use_grad_checkpoint is True,
        # and eval_grad_ratios must diagnose with checkpointing enabled, restore it, and handle OOM cleanly.
        g = GAMES["othello4"]
        cfg = _mini_cfg(n_parallel_sp=1)
        cfg.arch = "u_dw_ray"
        cfg.d_model = 32
        cfg.n_heads = 2
        cfg.depth = 2
        cfg.intra_tree_policy = True
        cfg.use_grad_checkpoint = False
        torch.manual_seed(2401)
        m_diag = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))[0].train()
        m_ref = deepcopy(m_diag).train()

        def _forbid_compiled_outer(_x: torch.Tensor) -> torch.Tensor:
            raise AssertionError("_compiled_train_outer must not be invoked when use_grad_checkpoint=True")

        m_diag._compiled_train_outer = _forbid_compiled_outer

        rng = np.random.default_rng(2401)
        buf = RootReplayBuffer(32, g.n_cells, g.n_actions, store_intra=True)
        st = g.initial_state()
        states = []
        for _ in range(16):
            if g.terminal_value(st) is not None:
                st = g.initial_state()
            states.append(st)
            acts = g.legal_actions(st)
            st = g.step(st, int(rng.choice(acts)))
        bsz = len(states)
        toks = np.stack([g.encode_tokens(s).astype(np.int64) for s in states], axis=0)
        msks = np.stack([g.legal_mask(s) for s in states], axis=0)
        pis = msks.astype(np.float32)
        pis /= pis.sum(axis=-1, keepdims=True)
        iw = np.zeros((bsz,), dtype=np.float32)
        iw[:6] = 1.0
        buf.add_batch(
            tokens=toks,
            masks=msks,
            pis=pis,
            vs=rng.uniform(-1.0, 1.0, size=bsz).astype(np.float32),
            fields=rng.integers(0, 3, size=(bsz, g.n_cells), dtype=np.int64),
            has_pi=np.ones((bsz,), dtype=bool),
            draw_probs=np.zeros((bsz,), dtype=np.float32),
            intra_tokens=toks.copy(),
            intra_masks=msks.copy(),
            intra_pis=pis.copy(),
            intra_ws=iw,
        )

        # Direct forward() and forward_v2_trunk() check with use_grad_checkpoint=True
        m_diag.use_grad_checkpoint = True
        with torch.no_grad():
            _ = m_diag.forward_v2_trunk(torch.from_numpy(toks))
            _ = m_diag(torch.from_numpy(toks), torch.from_numpy(msks), tau=1.0)
        m_diag.use_grad_checkpoint = False

        r_diag = IntraBucketPaddingAndZeroSyncTests()._make_runner(m_diag, cfg, is_iface_mode=True, use_field=True)
        r_ref = IntraBucketPaddingAndZeroSyncTests()._make_runner(m_ref, cfg, is_iface_mode=True, use_field=True)
        seen_ckpt_flags: list[bool] = []
        h_hook = m_diag.outer_blocks[0].register_forward_hook(lambda *_: seen_ckpt_flags.append(bool(m_diag.use_grad_checkpoint)))
        try:
            fv_d, fm_d, ir_d = r_diag.eval_grad_ratios(buf, np.random.default_rng(77), 8, None, True, 0.9)
        finally:
            h_hook.remove()
        self.assertEqual(seen_ckpt_flags, [True, True])
        self.assertFalse(m_diag.use_grad_checkpoint)

        # Also verify non-interface use_field=True (retain_graph=True) against an independent un-checkpointed forward.
        m_fld_ref = deepcopy(m_ref).train()
        m_fld_ref.use_grad_checkpoint = False
        r_fld_diag = IntraBucketPaddingAndZeroSyncTests()._make_runner(m_diag, cfg, is_iface_mode=False, use_field=True)
        r_fld_ref = IntraBucketPaddingAndZeroSyncTests()._make_runner(m_fld_ref, cfg, is_iface_mode=False, use_field=True)
        fv_f, fm_f, ir_f = r_fld_diag.eval_grad_ratios(buf, np.random.default_rng(77), 8, None, True, 0.9)
        self.assertFalse(m_diag.use_grad_checkpoint)
        self.assertIsNotNone(fv_f)
        self.assertIsNotNone(fm_f)
        bp_fld = buf.sample(8, np.random.default_rng(77), d4=None, surprise_frac=0.0, two_fold_disjoint=True)
        pout_f = pb_bvw_mod._forward_model(
            m_fld_ref, torch.from_numpy(bp_fld["tokens"]), torch.from_numpy(bp_fld["masks"]), tau=0.9, amp_dtype=None,
        )
        proot_f, pv_f, _, _ = compute_root_losses(pout_f, bp_fld, cfg, torch.device("cpu"))
        gm_f = pb_bvw_mod._trunk_grad_norm_scoped(proot_f, r_fld_ref.trunk_params, retain_graph=True)
        pfld_t = torch.from_numpy(bp_fld["field_tgt"])
        pce_f = torch.nn.functional.cross_entropy(
            pout_f["field_logits"].reshape(-1, 3), pfld_t.reshape(-1), reduction="none",
        ).reshape(int(bp_fld["tokens"].shape[0]), -1)
        active_fw = (
            float(r_fld_ref.field_eff_weight or 0.0)
            if cfg.field_balance_mode == "grad_norm"
            else float(cfg.field_weight)
        )
        pf_raw = (
            pce_f.mean()
            if (cfg.field_balance_mode == "grad_norm" or cfg.field_reduction != "sum")
            else pce_f.sum(dim=-1).mean()
        )
        gv_f = pb_bvw_mod._trunk_grad_norm_scoped(cfg.value_loss_weight * pv_f, r_fld_ref.trunk_params, retain_graph=True)
        gf_f = pb_bvw_mod._trunk_grad_norm_scoped(active_fw * pf_raw, r_fld_ref.trunk_params, retain_graph=False)
        fv_ref = gf_f / max(1e-12, gv_f) if gv_f > 0.0 else 0.0
        fm_ref = gf_f / max(1e-12, gm_f) if gm_f > 0.0 else 0.0
        assert fv_f is not None and fm_f is not None
        self.assertGreater(fv_f, 0.0)
        self.assertGreater(fm_f, 0.0)
        self.assertAlmostEqual(fv_f, fv_ref, places=5)
        self.assertAlmostEqual(fm_f, fm_ref, places=5)
        piw_f = torch.from_numpy(bp_fld["intra_w"])
        pvalid_f = piw_f > 0.0
        if bool(pvalid_f.any().item()):
            pimsk_f = torch.from_numpy(bp_fld["intra_masks"])[pvalid_f]
            pout_fi = pb_bvw_mod._forward_model(
                m_fld_ref, torch.from_numpy(bp_fld["intra_tokens"])[pvalid_f], pimsk_f, tau=0.9, amp_dtype=None,
            )
            pce_fi = -(torch.from_numpy(bp_fld["intra_pi_tgt"])[pvalid_f] * pout_fi["log_pi"].masked_fill(~pimsk_f, 0.0)).sum(dim=-1)
            gi_f = pb_bvw_mod._trunk_grad_norm_scoped(
                (piw_f[pvalid_f] * pce_fi).sum() / float(bp_fld["tokens"].shape[0]),
                r_fld_ref.trunk_params,
                retain_graph=False,
            )
            self.assertIsNotNone(ir_f)
            assert ir_f is not None
            self.assertAlmostEqual(ir_f, gi_f / max(1e-12, gm_f), places=5)

        # Reference eager (non-checkpointed) gradient norm calculation on the same sampled batch.
        bp_ref = buf.sample(8, np.random.default_rng(77), d4=None, surprise_frac=0.0, two_fold_disjoint=True)
        pout_r = pb_bvw_mod._forward_model(m_ref, torch.from_numpy(bp_ref["tokens"]), torch.from_numpy(bp_ref["masks"]), tau=0.9, amp_dtype=None)
        ploss_r, _, _, _ = compute_root_losses(pout_r, bp_ref, cfg, torch.device("cpu"))
        gm_r = pb_bvw_mod._trunk_grad_norm_scoped(ploss_r, r_ref.trunk_params, retain_graph=False)
        piw_r = torch.from_numpy(bp_ref["intra_w"])
        pvalid_r = piw_r > 0.0
        if bool(pvalid_r.any().item()):
            pimsk_r = torch.from_numpy(bp_ref["intra_masks"])[pvalid_r]
            pout_i = pb_bvw_mod._forward_model(m_ref, torch.from_numpy(bp_ref["intra_tokens"])[pvalid_r], pimsk_r, tau=0.9, amp_dtype=None)
            pce_i = -(torch.from_numpy(bp_ref["intra_pi_tgt"])[pvalid_r] * pout_i["log_pi"].masked_fill(~pimsk_r, 0.0)).sum(dim=-1)
            gi_r = pb_bvw_mod._trunk_grad_norm_scoped((piw_r[pvalid_r] * pce_i).sum() / 8.0, r_ref.trunk_params, retain_graph=False)
            ir_ref = gi_r / max(1e-12, gm_r)
            self.assertIsNotNone(ir_d)
            assert ir_d is not None
            self.assertAlmostEqual(ir_d, ir_ref, places=5)
        self.assertIsNone(fv_d)
        self.assertIsNone(fm_d)

        # OOM during eval_grad_ratios drops _cg_runner, clears cache, retries with checkpointing, and restores flag.
        r_diag._cg_runner = mock.Mock()
        r_diag._cg_disabled = False
        orig_fwd = pb_bvw_mod._forward_model
        fwd_calls = 0

        def _oom_once(*args, **kwargs):
            nonlocal fwd_calls
            fwd_calls += 1
            if fwd_calls == 1:
                raise torch.cuda.OutOfMemoryError("mocked pool exhaustion during diag")
            return orig_fwd(*args, **kwargs)

        with (
            mock.patch.object(pb_bvw_mod, "_forward_model", side_effect=_oom_once),
            mock.patch.object(torch.cuda, "empty_cache") as empty_cache_mock,
        ):
            _, _, ir_retry = r_diag.eval_grad_ratios(buf, np.random.default_rng(77), 8, None, True, 0.9)
        self.assertGreaterEqual(fwd_calls, 2)
        empty_cache_mock.assert_called_once()
        self.assertIsNone(r_diag._cg_runner)
        self.assertTrue(r_diag._cg_disabled)
        self.assertFalse(m_diag.use_grad_checkpoint)
        if ir_d is not None:
            self.assertAlmostEqual(ir_retry, ir_d, places=5)

        # Second OOM when _cg_runner is already None propagates and still restores use_grad_checkpoint.
        with mock.patch.object(pb_bvw_mod, "_forward_model", side_effect=torch.cuda.OutOfMemoryError("fatal oom")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                r_diag.eval_grad_ratios(buf, np.random.default_rng(77), 8, None, True, 0.9)
        self.assertFalse(m_diag.use_grad_checkpoint)


class ShardPrefetchAndBatchVerifyEquivalenceTests(unittest.TestCase):
    def test_encode_and_mask_batch_xiangqi_and_gomoku_exact_parity(self) -> None:
        from minimax_flow.gomoku_multirule import Gomoku15MultiRuleGame

        rng = np.random.default_rng(2026)
        for game in (XiangqiGame(max_moves=40), Gomoku15MultiRuleGame()):
            states = []
            for _ in range(4):
                st = game.sample_initial_state(rng)
                for _ in range(8):
                    states.append(st)
                    if game.terminal_value(st) is not None:
                        break
                    acts = game.legal_actions(st)
                    st = game.step(st, int(rng.choice(acts)))
            toks_b, msks_b = game.encode_and_mask_batch(states)
            self.assertEqual(toks_b.shape, (len(states), game.n_cells))
            self.assertEqual(msks_b.shape, (len(states), game.n_actions))
            self.assertEqual(toks_b.dtype, np.int64)
            self.assertEqual(msks_b.dtype, bool)
            for i, st in enumerate(states):
                np.testing.assert_array_equal(toks_b[i], game.encode_tokens(st))
                np.testing.assert_array_equal(msks_b[i], game.legal_mask(st))

    def test_prepared_shard_ingest_and_packed_verify_bitwise_identical_to_sync(self) -> None:
        import hashlib
        import shutil
        from tempfile import TemporaryDirectory
        from minimax_flow.distributed import ingest_shards_for_round
        from minimax_flow.shard_verification import prepare_shard

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            spool_src = root / "src_spool"
            xq_game = XiangqiGame(max_moves=24)
            xq_cfg = _mini_cfg(n_parallel_sp=2)
            xq_cfg.use_proof_bounds = True
            xq_cfg.n_evals_full = 4
            xq_cfg.p_full_search = 0.75
            xq_cfg.train_fast_value_field = True
            xq_cfg.intra_tree_policy = True
            xq_cfg.intra_tree_min_visits = 1
            xq_cfg.enable_aux_heads = True
            xq_cfg.st_value_weight = 0.25
            xq_cfg.opp_policy_weight = 0.25

            device = torch.device("cpu")
            xq_model = _build_gumbel_model_and_eval(xq_game, xq_cfg, device)[0].eval()
            publish_actor_model(
                spool_src,
                model=xq_model,
                round_idx=1,
                cum_evals=0,
                game_name=xq_game.name,
                arm_name="xq_pref",
                cfg=xq_cfg,
            )
            model_fp = ActorSpool(spool_src).models_dir / "round_1.safetensors"
            actor = SelfPlayActorWorker(
                xq_game,
                xq_cfg,
                spool_dir=spool_src,
                device=device,
                seed=1337,
                epoch=3,
                evals_per_shard=320,
                max_pending_shards=8,
            )
            actor.maybe_reload_model()
            shard_fp, _ = actor.run_complete_shard(None)
            meta, _ = read_shard(shard_fp, xq_game, xq_cfg, 320, complete=True)
            sha = hashlib.sha256(shard_fp.read_bytes()).hexdigest()

            lease_spec = {
                "shard_id": "sh_01",
                "sha256": sha,
                "model_round": 1,
                "model_rounds": [1],
                "producer_epoch": 3,
                "target_evals": 320,
                "check_level": "normal",
                "rows_count": int(meta["rows"]),
                "evals_spent": int(meta["evals"]),
            }

            def _make_buf() -> RootReplayBuffer:
                return RootReplayBuffer(
                    512,
                    xq_game.n_cells,
                    xq_game.n_actions,
                    store_opp_pi=True,
                    store_intra=True,
                )

            # 1. Synchronous baseline ingest
            spool_sync = ActorSpool(root / "sync_spool")
            shutil.copy2(shard_fp, spool_sync.incoming_dir / "s0.npz")
            buf_sync = _make_buf()
            recent_sync: dict = {}
            with mock.patch("minimax_flow.distributed.np.random.default_rng", return_value=np.random.default_rng(4242)):
                out_sync = ingest_shards_for_round(
                    spool_sync.root,
                    buf=buf_sync,
                    game_name=xq_game.name,
                    cfg=xq_cfg,
                    current_round=1,
                    target_evals=320,
                    max_model_lag_rounds=4,
                    traj_counter_start=10,
                    game=xq_game,
                    device=device,
                    recent=recent_sync,
                    verify_models={1: model_fp},
                    shard_inputs={"s0.npz": lease_spec},
                    verification_model=None,
                )

            # 2. Pre-unpacked (background-prepared) ingest: read_shard and unpack_games must NOT run in ingest!
            prepared = prepare_shard(shard_fp, xq_game, xq_cfg, 320, complete=True)
            spool_pref = ActorSpool(root / "pref_spool")
            shutil.copy2(shard_fp, spool_pref.incoming_dir / "s0.npz")
            buf_pref = _make_buf()
            recent_pref: dict = {}
            with (
                mock.patch("minimax_flow.distributed.np.random.default_rng", return_value=np.random.default_rng(4242)),
                mock.patch("minimax_flow.distributed.read_shard", side_effect=AssertionError("read_shard called despite prepared_shards")),
                mock.patch.object(sv, "unpack_games", side_effect=AssertionError("unpack_games called despite prepared_shards")),
            ):
                out_pref = ingest_shards_for_round(
                    spool_pref.root,
                    buf=buf_pref,
                    game_name=xq_game.name,
                    cfg=xq_cfg,
                    current_round=1,
                    target_evals=320,
                    max_model_lag_rounds=4,
                    traj_counter_start=10,
                    game=xq_game,
                    device=device,
                    recent=recent_pref,
                    verify_models={1: model_fp},
                    shard_inputs={"s0.npz": lease_spec},
                    verification_model=None,
                    prepared_shards=lambda _p, _l: prepared,
                )

            self.assertEqual(out_sync["shards_consumed"], 1)
            self.assertEqual(out_pref["shards_consumed"], 1)
            self.assertEqual(out_sync["shard_verdicts"], out_pref["shard_verdicts"])
            self.assertEqual(out_sync["new_traj_counter"], out_pref["new_traj_counter"])
            self.assertEqual(list(recent_sync.keys()), list(recent_pref.keys()))
            self.assertEqual(buf_sync.size, buf_pref.size)
            self.assertGreater(buf_sync.size, 0)
            for attr in (
                "tokens",
                "masks",
                "pi_tgt",
                "v_tgt",
                "field_tgt",
                "has_pi",
                "log_work_tgt",
                "draw_prob",
                "score_tgt",
                "st_v_tgt",
                "has_opp_pi",
                "surprise_w",
                "traj_id",
                "opp_pi_tgt",
                "intra_tokens",
                "intra_masks",
                "intra_pi_tgt",
                "intra_w",
            ):
                a_s = getattr(buf_sync, attr)[: buf_sync.size]
                a_p = getattr(buf_pref, attr)[: buf_pref.size]
                np.testing.assert_array_equal(a_s, a_p, err_msg=attr)

    def test_adversarial_zero_step_xiangqi_shard_and_tuple_verify_trees(self) -> None:
        from minimax_flow.shard_records import DTYPES

        xq_game = XiangqiGame(max_moves=400)
        xq_cfg = _mini_cfg(n_parallel_sp=1)
        xq_cfg.rgsc_prob = 0.2

        # 1. Legacy 1-element Python tuple passed to xiangqi_verify_trees must work cleanly.
        init_st = xq_game.initial_state()
        act0 = xq_game.legal_actions(init_st)[0]
        legacy_tuple = ((init_st, [(0, act0, 1, 1)], 4, 0, None),)
        proofs = xq_game._core.xiangqi_verify_trees(legacy_tuple, 400, True, 16, 1, 50.0, 1.0)
        self.assertEqual(len(proofs), 1)
        self.assertGreaterEqual(proofs[0].nn_evals, 1)

        # 2. Adversarial shard with 500 long games and 0 steps must fail immediately without batch-replay OOM.
        rng_m = np.random.default_rng(77)
        legal_seq = []
        st_cur = init_st
        for _ in range(12):
            acts_cur = xq_game.legal_actions(st_cur)
            if not acts_cur:
                break
            m_leg = int(rng_m.choice(acts_cur))
            legal_seq.append(m_leg)
            st_cur = xq_game.step(st_cur, m_leg)
        self.assertGreaterEqual(len(legal_seq), 6)
        moves_one = np.array(legal_seq, dtype="<u2")
        n_games = 500
        bad_arrays = {
            "games": np.array([(0, 4, len(legal_seq) - 1, len(legal_seq), 0)] * n_games, dtype=DTYPES["games"]),
            "moves": np.tile(moves_one, n_games),
            "rounds": np.zeros(len(legal_seq) * n_games, dtype=DTYPES["rounds"]),
            "steps": np.empty(0, dtype=DTYPES["steps"]),
            "edges": np.empty(0, dtype=DTYPES["edges"]),
            "root_q": np.empty(0, dtype=DTYPES["root_q"]),
            "policies": np.empty(0, dtype=DTYPES["policies"]),
        }
        orig_core = xq_game._core

        class _NoBatchReplayCore:
            def __getattr__(self, name):
                return getattr(orig_core, name)

            def xiangqi_replay_games_batch(self, *args, **kwargs):
                raise AssertionError("batch replay must not run on mismatched steps count")

        with mock.patch.object(
            XiangqiGame,
            "_core",
            new_callable=mock.PropertyMock,
            return_value=_NoBatchReplayCore(),
        ):
            with self.assertRaisesRegex(ValueError, "truncated steps array"):
                list(sv.unpack_games(bad_arrays, xq_game, xq_cfg))


if __name__ == "__main__":
    unittest.main()
