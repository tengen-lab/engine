"""Regression & equivalence tests for single-GPU verification and training throughput optimizations."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from minimax_flow.distributed import ActorSpool, SelfPlayActorWorker, publish_actor_model
from minimax_flow.games import GAMES
from minimax_flow.model import BoardTransformer
from minimax_flow.muon import (
    HybridMuonAdamW,
    build_hybrid_muon_adamw,
    mark_adamw,
    mark_muon_trunk,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from minimax_flow.pb_bvw import (
    FlopLedger,
    InterfaceGradTracker,
    PBBVWConfig,
    RootReplayBuffer,
    _GumbelStepRunner,
    _build_gumbel_model_and_eval,
    _iter_prefetched_train_batches,
    _stage_train_batch,
    compute_root_losses,
)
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
            def _wrapped(game, cfg, mdl, states, precision, *, leaf=False, fixed_batch=False, measure_delta=True):
                eff_md = True if force_measure else bool(measure_delta)
                if not leaf:
                    call_log.append((eff_md, len(states)))
                base = real_forward(
                    game, cfg, mdl, states, precision,
                    leaf=leaf, fixed_batch=fixed_batch, measure_delta=False,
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

        seeds = [101, 202, 303, 404]
        with buf.frozen_sampling_window():
            prefetched = list(
                _iter_prefetched_train_batches(
                    buf,
                    batch_size=16,
                    step_rngs=[np.random.default_rng(s) for s in seeds],
                    d4=d4,
                    cfg=cfg,
                    use_field=False,
                    use_two_fold=False,
                    exact_size=False,
                    pin_memory=False,
                    queue_depth=2,
                )
            )
            direct = [
                _stage_train_batch(
                    buf.sample(16, np.random.default_rng(s), d4=d4, surprise_frac=cfg.policy_surprise_weight),
                    cfg=cfg,
                    use_field=False,
                    pin_memory=False,
                )
                for s in seeds
            ]

        self.assertEqual(len(prefetched), len(direct))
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


class IntraBucketPaddingAndZeroSyncTests(unittest.TestCase):
    def _make_runner(self, model: BoardTransformer, cfg: PBBVWConfig) -> _GumbelStepRunner:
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
            is_iface_mode=False,
            use_field=False,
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


if __name__ == "__main__":
    unittest.main()
