"""Unit tests for open-ended continual self-play v2 (inv_sqrt alpha, C1 window, decoupled AdamW, WDL openings, migration)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.distributed import EvaluatorDaemon, SelfPlayActorWorker  # noqa: E402
from minimax_flow.games import GAMES  # noqa: E402
import minimax_flow.gomoku_multirule  # noqa: F401, E402
from minimax_flow.pb_bvw import (  # noqa: E402
    CONTINUAL_DEFAULT_ROUNDS,
    PBBVWConfig,
    RegretStatePool,
    RootReplayBuffer,
    _build_adamw_optimizer,
    _build_gumbel_model_and_eval,
    _compute_lr_multiplier,
    _new_sp_slot,
    _select_wdl_balanced_opening,
    _spawn_gumbel_sp_slot,
    apply_continual_selfplay_preset,
    collect_gumbel_selfplay_batch,
    train_gumbel_az,
)


def _mini_continual_cfg(**overrides) -> PBBVWConfig:
    kw = dict(
        arch="transformer",
        d_model=32,
        n_heads=4,
        depth=2,
        node_batch_size=8,
        td_batch_size=8,
        n_parallel_sp=4,
        n_evals_full=8,
        n_evals_fast=1,
        p_full_search=0.5,
        intra_tree_policy=False,
        compile_eval=False,
        compile_train=False,
        use_grad_checkpoint=False,
        root_buf_cap=64,
        lr=1e-3,
        lr_schedule="inv_sqrt",
        lr_warmup_rounds=2,
        lr_decay_rounds=8,
        lr_min_ratio=0.1,
        replay_window_enabled=True,
        replay_window_r0=0.40,
        replay_window_c=2.0,
        replay_window_beta=0.72,
        replay_window_min=8,
        random_opening_prob=0.5,
        random_opening_max_plies=2,
        rgsc_prob=0.2,
    )
    kw.update(overrides)
    return PBBVWConfig(**kw)


class _OverrideWDLWrapper(torch.nn.Module):
    """Wrap a real model so all expected policy/aux keys exist while controlling WDL logits."""

    def __init__(self, base: torch.nn.Module, logits_fn) -> None:
        super().__init__()
        self.base = base
        self.logits_fn = logits_fn

    def forward(self, tok: torch.Tensor, msk: torch.Tensor, **kw) -> dict[str, torch.Tensor]:
        out = dict(self.base(tok, msk, **kw))
        v_logits = self.logits_fn(tok, msk).to(device=tok.device, dtype=torch.float32)
        probs = torch.softmax(v_logits, dim=-1)
        out["v_logits"] = v_logits
        out["v"] = probs[:, 2] - probs[:, 0]
        return out


class ContinualOpenEndedTests(unittest.TestCase):
    def test_inv_sqrt_lr_and_power_alpha_warmup_decay_floor_and_horizon_independence(self) -> None:
        m0 = _compute_lr_multiplier(0, 10, schedule="inv_sqrt", min_ratio=0.1, warmup_rounds=3, decay_rounds=8)
        m1 = _compute_lr_multiplier(1, 10, schedule="inv_sqrt", min_ratio=0.1, warmup_rounds=3, decay_rounds=8)
        m3 = _compute_lr_multiplier(3, 10, schedule="inv_sqrt", min_ratio=0.1, warmup_rounds=3, decay_rounds=8)
        m11 = _compute_lr_multiplier(11, 10, schedule="inv_sqrt", min_ratio=0.1, warmup_rounds=3, decay_rounds=8)
        m11_huge = _compute_lr_multiplier(11, 999999, schedule="inv_sqrt", min_ratio=0.1, warmup_rounds=3, decay_rounds=8)
        m_far = _compute_lr_multiplier(100000, 10, schedule="inv_sqrt", min_ratio=0.1, warmup_rounds=3, decay_rounds=8)
        m11_alpha = _compute_lr_multiplier(
            11, 10, schedule="inv_sqrt", min_ratio=0.20, warmup_rounds=3, decay_rounds=8, power_alpha=0.30,
        )

        self.assertAlmostEqual(m0, 0.25, places=6)
        self.assertAlmostEqual(m1, 0.50, places=6)
        self.assertAlmostEqual(m3, 1.0, places=6)
        self.assertAlmostEqual(m11, 1.0 / math.sqrt(2.0), places=6)
        self.assertAlmostEqual(m11, m11_huge, places=12)
        self.assertAlmostEqual(m_far, 0.1, places=6)
        self.assertAlmostEqual(m11_alpha, 2.0 ** (-0.30), places=6)

    def test_decoupled_adamw_groups_and_beta2(self) -> None:
        g = GAMES["othello4"]
        cfg = _mini_continual_cfg(decouple_wd_groups=True, adam_beta2=0.99, weight_decay=0.01)
        model, _, _ = _build_gumbel_model_and_eval(g, cfg, torch.device("cpu"))
        opt = _build_adamw_optimizer(
            model,
            lr=1e-3,
            weight_decay=0.01,
            gate_lr_mult=10.0,
            gate_weight_decay=0.0,
            decouple_wd_groups=True,
            adam_beta2=0.99,
        )
        by_name = {pg["group_name"]: pg for pg in opt.param_groups}
        self.assertIn("trunk_decay", by_name)
        self.assertIn("no_decay", by_name)
        self.assertAlmostEqual(float(by_name["trunk_decay"]["weight_decay"]), 0.01, places=12)
        self.assertAlmostEqual(float(by_name["no_decay"]["weight_decay"]), 0.0, places=12)
        for pg in opt.param_groups:
            self.assertEqual(tuple(pg["betas"]), (0.9, 0.99))
        total_in_groups = sum(len(pg["params"]) for pg in opt.param_groups)
        trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
        self.assertEqual(total_in_groups, trainable_count)

    def test_inv_sqrt_resume_horizon_expansion_and_cosine_migration_with_decouple_and_empty_states(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "cont"
            cfg = _mini_continual_cfg(swa_scale=0)
            res1 = train_gumbel_az(
                g, cfg, seed=11, rounds=2, evals_per_round=160, train_steps_per_round=1,
                device=dev, save_dir=d1, arm_name="ot4_cont", resume=False, checkpoint_every=1,
            )
            self.assertEqual(res1["completed_rounds"], 2)
            self.assertTrue((d1 / "othello4_ot4_cont_resume.pt").is_file())
            res2 = train_gumbel_az(
                g, cfg, seed=11, rounds=5, evals_per_round=160, train_steps_per_round=1,
                device=dev, save_dir=d1, arm_name="ot4_cont", resume=True, checkpoint_every=1,
            )
            self.assertEqual(res2["completed_rounds"], 5)

            # Migrate legacy finite cosine checkpoint (single WD group, rgsc=0, different swa_scale)
            # into decoupled AdamW + inv_sqrt + rgsc=0.15 + elastic buffer resize
            d2 = Path(td) / "mig"
            cos_cfg = _mini_continual_cfg(
                lr_schedule="cosine",
                lr_total_rounds=2,
                lr_warmup_rounds=1,
                replay_window_enabled=False,
                replay_window_c=0.0,
                root_buf_cap=48,
                tau_play_start=0.55,
                tau_play_end=0.12,
                swa_scale=2,
                swa_start_round=1,
                decouple_wd_groups=False,
                adam_beta2=0.999,
                rgsc_prob=0.0,
            )
            train_gumbel_az(
                g, cos_cfg, seed=13, rounds=2, evals_per_round=160, train_steps_per_round=1,
                device=dev, save_dir=d2, arm_name="ot4_mig", resume=False, checkpoint_every=1,
            )
            # Simulate a legacy checkpoint with empty slot["states"] and missing buffer total_rows_added
            res_pt = d2 / "othello4_ot4_mig_resume.pt"
            self.assertTrue(res_pt.is_file())
            ck = torch.load(res_pt, map_location="cpu", weights_only=False)
            ck["buf"].pop("total_rows_added", None)
            if ck.get("sp_slots"):
                ck["sp_slots"][0]["states"] = []
            torch.save(ck, res_pt)

            mig_cfg = _mini_continual_cfg(
                lr_schedule="inv_sqrt",
                lr_power_alpha=0.30,
                lr_total_rounds=0,
                root_buf_cap=64,
                tau_play_start=0.25,
                tau_play_end=0.25,
                allow_schedule_migration=True,
                allow_buf_resize=True,
                swa_scale=4,
                swa_start_round=1,
                decouple_wd_groups=True,
                adam_beta2=0.99,
                weight_decay=0.01,
                rgsc_prob=0.15,
            )
            res_mig = train_gumbel_az(
                g, mig_cfg, seed=13, rounds=5, evals_per_round=160, train_steps_per_round=1,
                device=dev, save_dir=d2, arm_name="ot4_mig", resume=True, checkpoint_every=1,
            )
            self.assertEqual(res_mig["completed_rounds"], 5)
            self.assertAlmostEqual(float(res_mig["last_tau_play"]), 0.25, places=6)

    def test_cold_start_max_replay_per_round_gates_early_steps(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            cfg = _mini_continual_cfg(
                node_batch_size=32,
                td_batch_size=32,  # gumbel_batch_size = 64
                max_replay_per_round=1.0,
                swa_scale=0,
                rgsc_prob=0.0,
            )
            res = train_gumbel_az(
                g, cfg, seed=19, rounds=1, evals_per_round=160, train_steps_per_round=10,
                device=dev, save_dir=Path(td), arm_name="ot4_cold", resume=False,
            )
            # With max_replay_per_round=1.0 and << 640 root rows after round 1, steps are gated below 10
            self.assertLess(int(res["train_rows"]), 10 * 64)
            self.assertGreater(int(res["train_rows"]), 0)

    def test_katago_c1_window_legacy_power_law_and_elastic_resize(self) -> None:
        # 1) KataGo C1-anchored power-law window
        c1_buf = RootReplayBuffer(
            64, 4, 4, window_enabled=True, window_r0=0.40, window_beta=0.72, window_min=8,
        )
        c1_buf.size = 8
        c1_buf.total_rows_added = 8
        self.assertEqual(c1_buf.active_window_size(), 8)

        c1_buf.size = 20
        c1_buf.total_rows_added = 20
        expected_20 = 8 + int(0.40 * ((20.0 ** 0.72) - (8.0 ** 0.72)) / (0.72 * (8.0 ** (0.72 - 1.0))))
        w20 = c1_buf.active_window_size()
        self.assertEqual(w20, expected_20)
        self.assertGreaterEqual(w20, 8)
        self.assertLess(w20, 20)

        c1_buf.size = 40
        c1_buf.total_rows_added = 40
        self.assertGreater(c1_buf.active_window_size(), w20)

        c1_buf.size = 64
        c1_buf.total_rows_added = 1_000_000
        self.assertEqual(c1_buf.active_window_size(), 64)

        # 2) Legacy window wraparound slicing + elastic resize
        buf = RootReplayBuffer(16, 4, 4, window_enabled=False, window_c=2.0, window_beta=0.5, window_min=4)
        rng = np.random.default_rng(7)
        for batch_idx in range(3):  # adds 3*10=30 rows; cursor wraps to 14; newest 10 rows have traj_id >= 20
            k = 10
            tok = np.zeros((k, 4), dtype=np.uint8)
            msk = np.ones((k, 4), dtype=bool)
            pi = np.full((k, 4), 0.25, dtype=np.float32)
            v = np.zeros((k,), dtype=np.float32)
            fld = np.zeros((k, 4), dtype=np.uint8)
            tids = np.arange(batch_idx * k, (batch_idx + 1) * k, dtype=np.int64)
            sw = np.full((k,), 1.0, dtype=np.float32)
            buf.add_batch(tok, msk, pi, v, fld, surprise_ws=sw, traj_id=tids)

        w = buf.active_window_size()
        self.assertEqual(w, 10)
        for sf in (0.0, 0.5):
            drawn = buf.sample(10, rng, surprise_frac=sf)
            self.assertEqual(len(drawn["traj_ids"]), 10)
            self.assertGreaterEqual(int(drawn["traj_ids"].min()), 20)

        sd = buf.state_dict()
        buf_strict = RootReplayBuffer(24, 4, 4)
        with self.assertRaises(ValueError):
            buf_strict.load_state_dict(sd, allow_resize=False)

        buf_grow = RootReplayBuffer(24, 4, 4, window_enabled=False, window_c=2.0, window_beta=0.5, window_min=4)
        buf_grow.load_state_dict(sd, allow_resize=True)
        self.assertEqual(buf_grow.size, 16)
        self.assertEqual(buf_grow.total_rows_added, 30)
        self.assertEqual(buf_grow.traj_id[:16].tolist(), list(range(14, 30)))

        buf_shrink = RootReplayBuffer(6, 4, 4)
        buf_shrink.load_state_dict(sd, allow_resize=True)
        self.assertEqual(buf_shrink.size, 6)
        self.assertEqual(buf_shrink.traj_id[:6].tolist(), list(range(24, 30)))

    def test_mix50_wdl_draw_targets_non_zero_and_uncapped(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg = _mini_continual_cfg(
            value_bins=3,
            value_target_mode="mix50",
            n_parallel_sp=1,
            n_evals_full=2,
            n_evals_fast=1,
            p_full_search=1.0,
            random_opening_prob=0.0,
            rgsc_prob=0.0,
        )
        base_m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)

        def _all_draw_logits(tok: torch.Tensor, _msk: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((tok.shape[0], 3), dtype=torch.float32)
            out[:, 1] = 20.0  # p_D ~= 1.0, p_W - p_L = 0.0
            return out

        eval_wrap = _OverrideWDLWrapper(base_m, _all_draw_logits)
        rng = np.random.default_rng(5)
        st = g.initial_state()
        slots = [_new_sp_slot(st, 0)]
        emitted: list[dict] = []

        # Run until at least one game terminates cleanly and emits root rows
        collect_gumbel_selfplay_batch(
            g, cfg, eval_wrap, dev, None, slots,
            target_evals=120, tau_play=0.25, tau_m=1.0, rng=rng,
            emit_trajectory=emitted.append,
        )
        batches = [t["batch"] for t in emitted if t.get("batch") is not None]
        self.assertGreater(len(batches), 0)
        dps = np.concatenate([b["draw_probs"] for b in batches])
        # First move root always sees draw_raw ~= 1.0 and vmix ~= 0.0:
        # non-draw game -> ~0.50 (>0); draw game -> ~1.0 (uncapped at 0.50).
        self.assertTrue(np.all(dps >= 0.45), f"expected draw_probs >= 0.45 under mix50 WDL, got min={dps.min()}")

    def test_wdl_balanced_opening_avoids_draw_sink_and_charges_evals(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg = _mini_continual_cfg(
            value_bins=3,
            n_parallel_sp=1,
            n_evals_full=2,
            n_evals_fast=1,
            p_full_search=1.0,
            random_opening_prob=0.0,
            random_opening_max_plies=1,
            random_opening_box_margin=0,
            balanced_opening_prob=1.0,
            balanced_opening_candidates=4,
            balanced_opening_draw_penalty=0.30,
            balanced_opening_temp=0.02,
            balanced_opening_eps=0.0,
            rgsc_prob=0.0,
        )
        base_m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)

        st0 = g.initial_state()
        legal0 = g.legal_actions(st0)
        dead_draw_tok = torch.from_numpy(g.encode_tokens(g.step(st0, int(legal0[0]))).copy())

        def _avoid_dead_draw_logits(tok: torch.Tensor, _msk: torch.Tensor) -> torch.Tensor:
            out = torch.empty((tok.shape[0], 3), dtype=torch.float32)
            for idx in range(tok.shape[0]):
                if torch.equal(tok[idx].cpu(), dead_draw_tok):
                    out[idx] = torch.tensor([0.0, 12.0, 0.0])  # V=0, p_D~=1 -> dead draw sink
                else:
                    out[idx] = torch.tensor([1.4, -2.5, 1.5])  # |V|~0.05, p_D~=0.02 -> healthy balanced
            return out

        eval_wrap = _OverrideWDLWrapper(base_m, _avoid_dead_draw_logits)
        rng = np.random.default_rng(101)
        for _ in range(15):
            st_picked, ply, ev = _select_wdl_balanced_opening(
                g,
                eval_model=eval_wrap,
                device=dev,
                amp_dtype=None,
                max_plies=1,
                box_margin=0,
                n_candidates=4,
                draw_penalty=0.30,
                temp=0.02,
                eps=0.0,
                rng=rng,
            )
            self.assertEqual(ply, 1)
            self.assertGreaterEqual(ev, 2)
            self.assertFalse(
                np.array_equal(g.encode_tokens(st_picked), dead_draw_tok.numpy()),
                "WDL balanced opening picked the dead-draw V=0, p_D=1 sink instead of avoiding high p_D",
            )

        # Verify collect_gumbel_selfplay_batch invokes _spawn_gumbel_sp_slot with eval_model & charges open_ev
        slots = [_new_sp_slot(st0, 0)]
        emitted: list[dict] = []
        with mock.patch(
            "minimax_flow.pb_bvw._select_wdl_balanced_opening", wraps=_select_wdl_balanced_opening,
        ) as open_spy:
            st = collect_gumbel_selfplay_batch(
                g, cfg, eval_wrap, dev, None, slots,
                target_evals=120, tau_play=0.25, tau_m=1.0, rng=rng,
                emit_trajectory=emitted.append,
            )
            self.assertGreaterEqual(open_spy.call_count, 1)
            self.assertGreaterEqual(int(st["evals"]), 120)
            self.assertGreaterEqual(int(st["root_evals"]), int(open_spy.call_count) * 2)

    def test_regret_state_pool_age_eviction_and_legacy_load(self) -> None:
        pool = RegretStatePool(max_size=8, max_age_adds=10)
        for i in range(8):
            pool.add(f"old_{i}", i, 10.0)
        for j in range(12):  # advances _seq well past max_age_adds=10 for old_0..old_7
            pool.add(f"new_{j}", j, 1.0)
        states_kept = {e[0] for e in pool._entries}
        self.assertTrue(any(str(s).startswith("new_") for s in states_kept))

        # Backward compatibility with legacy 3-tuple state_dict entries
        legacy_sd = {"entries": [("leg_s", 3, 2.5)], "cursor": 0}
        pool.load_state_dict(legacy_sd)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool._entries[0], ("leg_s", 3, 2.5, 0))

    def test_pure_rule_random_opening_and_multirule_sampling(self) -> None:
        rng = np.random.default_rng(123)
        g_line = GAMES["gomoku15"]
        plies = []
        for _ in range(40):
            sl, used_ext, used_rgsc = _spawn_gumbel_sp_slot(
                g_line,
                random_opening_prob=1.0,
                random_opening_max_plies=4,
                random_opening_box_margin=3,
                rng=rng,
            )
            self.assertFalse(used_ext)
            self.assertFalse(used_rgsc)
            self.assertIsNone(g_line.terminal_value(sl["state"]))
            p = int(sl["start_ply"])
            plies.append(p)
            self.assertGreaterEqual(p, 1)
            self.assertLessEqual(p, 4)
            tok = g_line.encode_tokens(sl["state"]).reshape(g_line.rows, g_line.cols)
            self.assertEqual(int(tok[:3, :].sum() + tok[-3:, :].sum() + tok[:, :3].sum() + tok[:, -3:].sum()), 0)
        self.assertEqual(set(plies), {1, 2, 3, 4})

        if "gomoku15_multirule" in GAMES:
            g_mr = GAMES["gomoku15_multirule"]
            try:
                seen_rules = {g_mr.state_rule(g_mr.sample_initial_state(rng)) for _ in range(30)}
                self.assertEqual(seen_rules, {0, 1, 2})
            except RuntimeError:
                pass

    def test_actor_worker_rgsc_tau_default_and_evaluator_daemon_continual(self) -> None:
        g = GAMES["othello4"]
        cfg = apply_continual_selfplay_preset(
            PBBVWConfig(arch="transformer", d_model=32, n_heads=4, depth=2, n_parallel_sp=4, compile_eval=False),
            "gomoku15_multirule",
        )
        self.assertEqual(cfg.lr_schedule, "inv_sqrt")
        self.assertAlmostEqual(float(cfg.lr_power_alpha), 0.30, places=6)
        self.assertEqual(int(cfg.lr_decay_rounds), 256)
        self.assertTrue(bool(cfg.decouple_wd_groups))
        self.assertAlmostEqual(float(cfg.adam_beta2), 0.99, places=6)
        self.assertTrue(bool(cfg.replay_window_enabled))
        self.assertGreater(cfg.rgsc_prob, 0.0)
        self.assertGreater(CONTINUAL_DEFAULT_ROUNDS, 100000)

        with tempfile.TemporaryDirectory() as td:
            spool = Path(td)
            worker = SelfPlayActorWorker(
                g, cfg, spool_dir=spool, device=torch.device("cpu"),
                evals_per_shard=32, max_pending_shards=4, seed=17,
            )
            self.assertIsNotNone(worker.rgsc_pool)
            worker.loaded_sha256 = "dummy"
            worker.loaded_tau_play = 0.25
            with mock.patch("minimax_flow.distributed.collect_gumbel_selfplay_batch", wraps=collect_gumbel_selfplay_batch) as sp_spy:
                shard_fp = worker.run_one_shard()
                self.assertIsNotNone(shard_fp)
                self.assertIs(sp_spy.call_args.kwargs["rgsc_pool"], worker.rgsc_pool)
                self.assertAlmostEqual(float(sp_spy.call_args.kwargs["tau_play"]), 0.25, places=6)

            d_xq = EvaluatorDaemon(
                save_dir=spool,
                game_kind="xiangqi",
                arm="XQ_b6c512",
                seed=17,
                extra_args=["--continual"],
            )
            self.assertEqual(d_xq.save_tag, "XQ_b6c512_r6b_cont_s17")
            self.assertEqual(d_xq.extra_args.count("--continual"), 1)

            d_gm = EvaluatorDaemon(
                save_dir=spool,
                game_kind="gomoku15_multirule",
                arm="GM15_b4c384",
                seed=9,
                continual=True,
            )
            self.assertEqual(d_gm.save_tag, "GM15_b4c384_allrules_cont_s9")
            self.assertEqual(d_gm.extra_args, ["--continual"])


if __name__ == "__main__":
    unittest.main()
