"""Unit and CLI-integration tests for Continual Self-Play v2.1 invariants."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
from pathlib import Path
import signal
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

from minimax_flow.actor_weights import read_actor_config, save_actor_weights  # noqa: E402
from minimax_flow.distributed import (  # noqa: E402
    EvaluatorDaemon,
    SelfPlayActorWorker,
    ingest_shards_for_round,
    publish_actor_model,
)
from minimax_flow.games import GAMES  # noqa: E402
import minimax_flow.gomoku_multirule  # noqa: F401, E402
from minimax_flow.pb_bvw import (  # noqa: E402
    CONTINUAL_DEFAULT_ROUNDS,
    CONTINUAL_MILESTONES,
    CompiledEvalWrapper,
    PBBVWConfig,
    RegretStatePool,
    RootReplayBuffer,
    _PackedBoolMatrix,
    _SparsePolicyMatrix,
    _build_adamw_optimizer,
    _build_gumbel_model_and_eval,
    _compute_lr_multiplier,
    _new_sp_slot,
    _select_wdl_balanced_opening,
    _spawn_gumbel_sp_slot,
    apply_continual_selfplay_preset,
    collect_gumbel_selfplay_batch,
    compute_continual_evals_full,
    continual_milestones_crossed,
    train_gumbel_az,
)
from minimax_flow.script_runner import run_script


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

    def test_decoupled_adamw_groups_across_u_dw_ray_u_ray2_and_transformer(self) -> None:
        configs = [
            (
                GAMES["xiangqi"],
                _mini_continual_cfg(
                    arch="u_dw_ray", d_model=64, n_heads=4, depth=2,
                    n_outer_override=1, d_inner_override=32, ffn_hidden_override=96,
                    edge_dist_k=9, cond_mode="sc_ada", stem_mode="none",
                    decouple_wd_groups=True, adam_beta2=0.99, weight_decay=0.01,
                ),
            ),
            (
                GAMES["othello4"],
                _mini_continual_cfg(
                    arch="u_ray2", d_model=64, n_heads=4, depth=2,
                    cond_mode="sc_ada", stem_mode="none",
                    decouple_wd_groups=True, adam_beta2=0.99, weight_decay=0.01,
                ),
            ),
            (
                GAMES["othello4"],
                _mini_continual_cfg(
                    arch="transformer", d_model=32, n_heads=4, depth=2,
                    decouple_wd_groups=True, adam_beta2=0.99, weight_decay=0.01,
                ),
            ),
        ]
        for game, cfg in configs:
            model, _, _ = _build_gumbel_model_and_eval(game, cfg, torch.device("cpu"))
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

            pid_to_group: dict[int, str] = {}
            for pg in opt.param_groups:
                for p in pg["params"]:
                    pid_to_group[id(p)] = str(pg["group_name"])
            self.assertEqual(len(pid_to_group), len({id(p) for p in model.parameters() if p.requires_grad}))

            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                grp = pid_to_group[id(p)]
                is_non_matrix_in_no_decay = (
                    name.endswith(".freqs")
                    or ".w_a." in name
                    or ".w_gates." in name
                    or "dwconv" in name
                    or "dw_conv" in name
                    or "cond_mod" in name
                    or "cls_pool" in name
                    or "norm" in name
                    or "emb" in name
                    or "rel_bias" in name
                    or name.endswith(".bias")
                    or name.startswith(("v_head", "sigma_head", "field_head", "place_head", "move_", "value_head"))
                )
                if is_non_matrix_in_no_decay:
                    self.assertEqual(grp, "no_decay", f"{cfg.arch}: {name} (shape={tuple(p.shape)}) leaked into {grp}")
                elif (
                    (name.startswith("blocks.") or name.startswith("shared_block.") or name.startswith("outer_blocks."))
                    and p.ndim == 2
                    and any(
                        tok in name for tok in (
                            ".qkv.weight", ".proj.weight", ".w13.weight", ".w2.weight",
                            ".down_proj.weight", ".up_proj.weight", ".v_proj.weight",
                            ".out_gate.weight", ".o_proj.weight", ".ffn.0.weight", ".ffn.2.weight",
                        )
                    )
                ):
                    self.assertEqual(grp, "trunk_decay", f"{cfg.arch}: trunk Linear {name} missed trunk_decay (got {grp})")

    def test_apply_continual_preset_zeros_fast_temp_and_horizon_not_bound_to_lr(self) -> None:
        base = PBBVWConfig(
            arch="transformer", d_model=32, n_heads=4, depth=2, compile_eval=False,
            fast_move_temp_early=0.5, fast_move_temp_end=0.15, fast_move_temp_halflife=10.0,
        )
        apply_continual_selfplay_preset(base, "xiangqi")
        self.assertEqual(float(base.fast_move_temp_early), 0.0)
        self.assertEqual(float(base.fast_move_temp_end), 0.0)
        self.assertEqual(float(base.fast_move_temp_halflife), 0.0)
        self.assertAlmostEqual(float(base.tau_play_start), 0.25, places=6)
        self.assertAlmostEqual(float(base.tau_play_end), 0.25, places=6)
        self.assertIn(8, CompiledEvalWrapper._BUCKETS)

        # inv_sqrt is horizon-free: lr_total_rounds < rounds must still run cleanly
        g = GAMES["othello4"]
        cfg = _mini_continual_cfg(lr_total_rounds=2, swa_scale=0)
        res = train_gumbel_az(
            g, cfg, seed=3, rounds=3, evals_per_round=64, train_steps_per_round=1, device=torch.device("cpu"),
        )
        self.assertEqual(res["completed_rounds"], 3)

    def test_inv_sqrt_resume_migration_same_group_beta2_and_missing_buf_total(self) -> None:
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

            # 1) Migrate legacy finite cosine checkpoint (single WD group -> decoupled, empty sl["states"], non-wrapped buf)
            d2 = Path(td) / "mig"
            cos_cfg = _mini_continual_cfg(
                lr_schedule="cosine",
                lr_total_rounds=2,
                lr_warmup_rounds=1,
                replay_window_enabled=False,
                replay_window_c=0.0,
                root_buf_cap=512,
                tau_play_start=0.55,
                tau_play_end=0.12,
                fast_move_temp_early=0.5,
                fast_move_temp_end=0.15,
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
            res_pt = d2 / "othello4_ot4_mig_resume.pt"
            self.assertTrue(res_pt.is_file())
            ck = torch.load(res_pt, map_location="cpu", weights_only=False)
            saved_sz = int(ck["buf"]["size"])
            ck["buf"].pop("total_rows_added", None)
            if ck.get("sp_slots"):
                ck["sp_slots"][0]["states"] = []
            torch.save(ck, res_pt)

            mig_cfg = _mini_continual_cfg(
                lr_schedule="inv_sqrt",
                lr_power_alpha=0.30,
                lr_total_rounds=0,
                root_buf_cap=512,
                tau_play_start=0.25,
                tau_play_end=0.25,
                fast_move_temp_early=0.0,
                fast_move_temp_end=0.0,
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

            # Check non-wrapped exact buf.total_rows_added preservation without cum_evals//35 over-estimate
            ck_after = torch.load(res_pt, map_location="cpu", weights_only=False)
            self.assertLess(int(ck_after["buf"]["size"]), 512)
            self.assertGreaterEqual(int(ck_after["buf"]["total_rows_added"]), saved_sz)

            # 2) Same-group ungrouped migration where beta2 & weight_decay change must update optimizer param_groups
            d3 = Path(td) / "same_grp"
            same1 = _mini_continual_cfg(
                lr_schedule="cosine", lr_total_rounds=2, decouple_wd_groups=False,
                weight_decay=1e-4, adam_beta2=0.999, swa_scale=0, rgsc_prob=0.0,
                replay_window_enabled=False, replay_window_c=0.0,
            )
            train_gumbel_az(
                g, same1, seed=21, rounds=2, evals_per_round=128, train_steps_per_round=1,
                device=dev, save_dir=d3, arm_name="sg", resume=False, checkpoint_every=1,
            )
            same2 = _mini_continual_cfg(
                lr_schedule="inv_sqrt", lr_total_rounds=0, decouple_wd_groups=False,
                weight_decay=0.01, adam_beta2=0.99, swa_scale=0, rgsc_prob=0.0,
                replay_window_enabled=False, replay_window_c=0.0, replay_window_beta=0.5,
                allow_schedule_migration=True,
            )
            train_gumbel_az(
                g, same2, seed=21, rounds=3, evals_per_round=128, train_steps_per_round=1,
                device=dev, save_dir=d3, arm_name="sg", resume=True, checkpoint_every=1,
            )
            ck_sg = torch.load(d3 / "othello4_sg_resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(tuple(ck_sg["optimizer"]["param_groups"][0]["betas"]), (0.9, 0.99))
            self.assertAlmostEqual(float(ck_sg["optimizer"]["param_groups"][0]["weight_decay"]), 0.01, places=9)

            # Same-beta2 ungrouped migration changing only weight_decay (0.01 -> 0.02) must also persist
            same2_sameb_wd = _mini_continual_cfg(
                lr_schedule="inv_sqrt", lr_total_rounds=0, decouple_wd_groups=False,
                weight_decay=0.02, adam_beta2=0.99, swa_scale=0, rgsc_prob=0.0,
                replay_window_enabled=False, replay_window_c=0.0, replay_window_beta=0.5,
                allow_schedule_migration=True,
            )
            train_gumbel_az(
                g, same2_sameb_wd, seed=21, rounds=4, evals_per_round=128, train_steps_per_round=1,
                device=dev, save_dir=d3, arm_name="sg", resume=True, checkpoint_every=1,
            )
            ck_sg2 = torch.load(d3 / "othello4_sg_resume.pt", map_location="cpu", weights_only=False)
            self.assertAlmostEqual(float(ck_sg2["optimizer"]["param_groups"][0]["weight_decay"]), 0.02, places=9)

            # Changing inactive replay_window_beta while window is disabled (enabled=False, c=0.0) must NOT fail strict resume
            strict_inactive_ok = _mini_continual_cfg(
                lr_schedule="inv_sqrt", lr_total_rounds=0, decouple_wd_groups=False,
                weight_decay=0.02, adam_beta2=0.99, swa_scale=0, rgsc_prob=0.0,
                replay_window_enabled=False, replay_window_c=0.0, replay_window_beta=0.72,
                allow_schedule_migration=False,
            )
            res_inact = train_gumbel_az(
                g, strict_inactive_ok, seed=21, rounds=5, evals_per_round=128, train_steps_per_round=1,
                device=dev, save_dir=d3, arm_name="sg", resume=True, checkpoint_every=1,
            )
            self.assertEqual(int(res_inact["completed_rounds"]), 5)

            # 3) Strict resume must reject replay_window_r0 change when window IS active
            strict_cfg = _mini_continual_cfg(replay_window_r0=0.90, swa_scale=0, allow_schedule_migration=False)
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    g, strict_cfg, seed=11, rounds=6, evals_per_round=160, train_steps_per_round=1,
                    device=dev, save_dir=d1, arm_name="ot4_cont", resume=True,
                )

    def test_cli_legacy_tag_migration_resolves_legacy_resume_and_validates(self) -> None:
        import scripts.run_xiangqi_scale as xq_cli

        tiny_spec = dict(xq_cli.XQ_SPECS["XQ_b3c320"])
        tiny_spec.update({
            "d_model": 32, "n_heads": 4, "depth": 2,
            "n_outer_override": 1, "d_inner_override": 16, "n_heads_override": 4, "ffn_hidden_override": 32,
            "lr_warmup_rounds": 1,
        })
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(xq_cli.XQ_SPECS, {"XQ_b3c320": tiny_spec}):
            save_dir = Path(td)
            base_ns = dict(
                mode="train",
                arm="XQ_b3c320",
                save_dir=str(save_dir),
                seed=17,
                rounds=4,
                lr_total_rounds=4,
                stop_after_round=1,
                evals_per_round=64,
                train_steps=1,
                eval_every=1,
                checkpoint_every=1,
                n_parallel_sp=2,
                n_evals_full=2,
                milestones="64",
                continual=False,
                lr_decay_rounds=8,
                migrate_continual=False,
                migrate_from=None,
                external_restart_prob=0.0,
                train_openings_file=str(REPO / "data" / "xiangqi_balanced_train.json"),
                eval_openings_file=str(REPO / "data" / "xiangqi_balanced_eval_50.json"),
                grad_checkpoint="off",
                compile_eval="off",
                compile_train="off",
                actor_spool_dir=None,
                max_model_lag=8,
                root_buf_cap=128,
                tau_schedule_evals=0,
                device="cpu",
            )
            # Fail loudly when migrate_continual has no source resume on disk
            with self.assertRaises(FileNotFoundError):
                xq_cli.run_train(
                    argparse.Namespace(**{**base_ns, "continual": True, "migrate_continual": True, "stop_after_round": 2}),
                    torch.device("cpu"),
                )
            # Explicit external_restart_prob > 0 under --continual is allowed as an ablation override (warns, no crash)
            ext_dir = save_dir / "ext_override"
            ext_buf = io.StringIO()
            with contextlib.redirect_stdout(ext_buf):
                xq_cli.run_train(
                    argparse.Namespace(**{**base_ns, "save_dir": str(ext_dir), "continual": True, "external_restart_prob": 0.5}),
                    torch.device("cpu"),
                )
            self.assertIn("[WARN]", ext_buf.getvalue())
            ext_meta = json.loads((ext_dir / "xiangqi_XQ_b3c320_r6b_cont_s17_meta.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(ext_meta["external_restart_prob"]), 0.5, places=6)

            # Produce round-1 legacy _bal_s17 checkpoint + _e64 milestone
            xq_cli.run_train(argparse.Namespace(**base_ns), torch.device("cpu"))
            leg_res = save_dir / "xiangqi_XQ_b3c320_r6b_bal_s17_resume.pt"
            self.assertTrue(leg_res.is_file())
            self.assertTrue((save_dir / "xiangqi_XQ_b3c320_r6b_bal_s17_e64.pt").is_file())

            # CLI --continual --migrate-continual resolves legacy _bal_s17_resume.pt, inherits e64, ignores older e32, r=1 -> r=2
            xq_cli.run_train(
                argparse.Namespace(**{**base_ns, "continual": True, "migrate_continual": True, "stop_after_round": 2, "milestones": "32,64,250000"}),
                torch.device("cpu"),
            )
            new_cont_res = save_dir / "xiangqi_XQ_b3c320_r6b_cont_s17_resume.pt"
            self.assertTrue(new_cont_res.is_file())
            self.assertTrue((save_dir / "xiangqi_XQ_b3c320_r6b_cont_s17_e64.pt").is_file())
            self.assertFalse((save_dir / "xiangqi_XQ_b3c320_r6b_cont_s17_e32.pt").exists())
            ck_cont = torch.load(new_cont_res, map_location="cpu", weights_only=False)
            self.assertEqual(int(ck_cont["round"]), 2)
            self.assertEqual(ck_cont["lr_schedule"], "inv_sqrt")
            self.assertEqual(tuple(ck_cont["optimizer"]["param_groups"][0]["betas"]), (0.9, 0.99))
            self.assertGreaterEqual(int(ck_cont.get("migrated_at_evals", 0)), 64)

            # 2nd strict resume (migrate_continual=False) r=2 -> r=3 must succeed cleanly without rewriting e32
            xq_cli.run_train(
                argparse.Namespace(**{**base_ns, "continual": True, "migrate_continual": False, "stop_after_round": 3, "milestones": "32,64,250000"}),
                torch.device("cpu"),
            )
            ck_cont3 = torch.load(new_cont_res, map_location="cpu", weights_only=False)
            self.assertEqual(int(ck_cont3["round"]), 3)
            self.assertFalse((save_dir / "xiangqi_XQ_b3c320_r6b_cont_s17_e32.pt").exists())

            # Standalone --migrate-from (without --migrate-continual) into a separate directory
            standalone_dir = save_dir / "standalone_from"
            xq_cli.run_train(
                argparse.Namespace(**{**base_ns, "save_dir": str(standalone_dir), "continual": True, "migrate_continual": False, "migrate_from": str(leg_res), "stop_after_round": 2, "milestones": "32,64,250000"}),
                torch.device("cpu"),
            )
            self.assertEqual(int(torch.load(standalone_dir / "xiangqi_XQ_b3c320_r6b_cont_s17_resume.pt", map_location="cpu", weights_only=False)["round"]), 2)

    def test_cold_start_floor_gating_on_active_window(self) -> None:
        # Exact floor arithmetic matches audit specification (W=742, B=512, cap=8 -> 11 steps <= 8.0x)
        self.assertEqual(int((8.0 * 742.0) // 512.0), 11)

        g = GAMES["othello4"]
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            cfg = _mini_continual_cfg(
                node_batch_size=32,
                td_batch_size=32,  # gumbel_batch_size = 64
                max_replay_per_round=1.0,
                swa_scale=0,
                rgsc_prob=0.0,
                replay_window_enabled=True,
                replay_window_min=16,
            )
            res = train_gumbel_az(
                g, cfg, seed=19, rounds=1, evals_per_round=160, train_steps_per_round=10,
                device=dev, save_dir=Path(td), arm_name="ot4_cold", resume=False,
            )
            self.assertLess(int(res["train_rows"]), 10 * 64)
            self.assertGreater(int(res["train_rows"]), 0)

    def test_katago_c1_window_legacy_power_law_and_elastic_resize(self) -> None:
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

        # Wraparound sampling + two_fold_disjoint=True under KataGo C1 mode (window_enabled=True)
        wrap_c1 = RootReplayBuffer(16, 4, 4, window_enabled=True, window_r0=0.40, window_beta=0.72, window_min=8)
        rng = np.random.default_rng(7)
        for batch_idx in range(3):
            k = 10
            tok = np.zeros((k, 4), dtype=np.uint8)
            msk = np.ones((k, 4), dtype=bool)
            pi = np.full((k, 4), 0.25, dtype=np.float32)
            v = np.zeros((k,), dtype=np.float32)
            fld = np.zeros((k, 4), dtype=np.uint8)
            tids = np.arange(batch_idx * k, (batch_idx + 1) * k, dtype=np.int64)
            wrap_c1.add_batch(tok, msk, pi, v, fld, traj_id=tids)
        w_wrap = wrap_c1.active_window_size()
        self.assertGreater(w_wrap, 8)
        self.assertLessEqual(w_wrap, 16)
        min_expected_tid = 30 - w_wrap
        drawn_2f = wrap_c1.sample(8, rng, two_fold_disjoint=True)
        self.assertTrue(bool(drawn_2f["folds_disjoint"]))
        self.assertGreaterEqual(int(drawn_2f["traj_ids"].min()), min_expected_tid)

        # Legacy constant window (window_enabled=False, window_c > 0, window_beta=0.0) must be accepted
        const_buf = RootReplayBuffer(16, 4, 4, window_enabled=False, window_c=100.0, window_beta=0.0, window_min=4)
        const_buf.size = 16
        const_buf.total_rows_added = 64
        self.assertEqual(const_buf.active_window_size(), 16)

        # Legacy window wraparound slicing + elastic resize
        buf = RootReplayBuffer(16, 4, 4, window_enabled=False, window_c=2.0, window_beta=0.5, window_min=4)
        for batch_idx in range(3):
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
            out[:, 1] = 20.0
            return out

        eval_wrap = _OverrideWDLWrapper(base_m, _all_draw_logits)
        rng = np.random.default_rng(5)
        st = g.initial_state()
        slots = [_new_sp_slot(st, 0)]
        emitted: list[dict] = []

        collect_gumbel_selfplay_batch(
            g, cfg, eval_wrap, dev, None, slots,
            target_evals=120, tau_play=0.25, tau_m=1.0, rng=rng,
            emit_trajectory=emitted.append,
        )
        batches = [t["batch"] for t in emitted if t.get("batch") is not None]
        self.assertGreater(len(batches), 0)
        dps = np.concatenate([b["draw_probs"] for b in batches])
        self.assertTrue(np.all(dps >= 0.45), f"expected draw_probs >= 0.45 under mix50 WDL, got min={dps.min()}")

    def test_wdl_balanced_opening_continuous_and_initial_slot_eval_billing(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg = _mini_continual_cfg(
            value_bins=3,
            n_parallel_sp=2,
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
            swa_scale=0,
        )
        base_m, _, _ = _build_gumbel_model_and_eval(g, cfg, dev)

        st0 = g.initial_state()
        legal0 = g.legal_actions(st0)
        high_v_sharp_tok = torch.from_numpy(g.encode_tokens(g.step(st0, int(legal0[0]))).copy())

        # Candidate 0 has |V| ~ 0.36, p_D ~ 0.0 -> cost = 0.36
        # Others have |V| ~ 0.30, p_D ~ 0.50 -> cost = 0.45
        # Continuous objective must prefer cost=0.36 (NOT zero it out at |V|>0.35!)
        def _sharp_logits(tok: torch.Tensor, _msk: torch.Tensor) -> torch.Tensor:
            out = torch.empty((tok.shape[0], 3), dtype=torch.float32)
            for idx in range(tok.shape[0]):
                if torch.equal(tok[idx].cpu(), high_v_sharp_tok):
                    p_l, p_d, p_w = 0.68, 0.0001, 0.3199  # |V|=0.3601, cost~0.3601
                else:
                    p_l, p_d, p_w = 0.10, 0.50, 0.40     # |V|=0.30, p_D=0.50, cost=0.45
                out[idx] = torch.log(torch.tensor([p_l, p_d, p_w]))
            return out

        eval_wrap = _OverrideWDLWrapper(base_m, _sharp_logits)
        rng = np.random.default_rng(101)
        picked_sharp = 0
        for _ in range(15):
            st_picked, opening, ev = _select_wdl_balanced_opening(
                g,
                eval_model=eval_wrap,
                device=dev,
                amp_dtype=None,
                max_plies=1,
                box_margin=0,
                n_candidates=4,
                draw_penalty=0.30,
                temp=0.005,
                eps=0.0,
                rng=rng,
            )
            self.assertEqual(len(opening), 1)
            self.assertGreaterEqual(ev, 2)
            if np.array_equal(g.encode_tokens(st_picked), high_v_sharp_tok.numpy()):
                picked_sharp += 1
        self.assertEqual(picked_sharp, 15, "Continuous WDL cost must not drop |V|=0.36 candidate when its cost is lowest")

        # Initial train_gumbel_az slot spawn uses balanced opening and charges init evals to round 1
        with mock.patch("minimax_flow.pb_bvw._select_wdl_balanced_opening", wraps=_select_wdl_balanced_opening) as open_spy:
            res = train_gumbel_az(
                g, cfg, seed=77, rounds=1, evals_per_round=64, train_steps_per_round=1, device=dev,
            )
            self.assertGreaterEqual(open_spy.call_count, 2)
            self.assertGreaterEqual(int(res["cum_nn_evals"]), 64)

        # Fallback random_opening_prob must NOT inflate when eval_model is None
        r_hits = 0
        rng_fb = np.random.default_rng(9)
        for _ in range(400):
            sl, _, _ = _spawn_gumbel_sp_slot(
                g, balanced_opening_prob=0.35, random_opening_prob=0.15,
                random_opening_max_plies=1, eval_model=None, rng=rng_fb,
            )
            if int(sl["start_ply"]) > 0:
                r_hits += 1
        self.assertLess(r_hits, 95, f"expected ~15% random openings (<=95/400), got {r_hits}/400")

    def test_regret_state_pool_excludes_expired_entries_on_sample(self) -> None:
        pool = RegretStatePool(max_size=16, max_age_adds=16)
        pool.add("expired_boss", 1, 1000.0)
        for j in range(17):  # _seq advances 1 -> 18, age of expired_boss is 17 > 16
            pool.add(f"fresh_{j}", j, 1.0)
        rng = np.random.default_rng(0)
        for _ in range(50):
            st, _ = pool.sample(rng)
            self.assertNotEqual(st, "expired_boss", "RegretStatePool.sample drew an expired entry")

        legacy_sd = {"entries": [("leg_s", 3, 2.5)], "cursor": 0, "max_age_adds": 1}
        pool_exp = RegretStatePool(max_size=16, max_age_adds=1)
        pool_exp.load_state_dict({"entries": [("leg_s", 3, 2.5, 0)], "cursor": 0, "seq": 10})
        self.assertEqual(pool_exp.valid_count(), 0)
        with self.assertRaises(ValueError):
            pool_exp.sample(rng)

        # _spawn_gumbel_sp_slot must ignore expired RGSC pool and fall back cleanly
        sl_fb, _, used_rgsc_fb = _spawn_gumbel_sp_slot(
            GAMES["othello4"], rgsc_pool=pool_exp, rgsc_prob=1.0, allow_rgsc=True, rng=rng,
        )
        self.assertFalse(used_rgsc_fb)
        self.assertEqual(int(sl_fb["start_ply"]), 0)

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
            seen_rules = {g_mr.state_rule(g_mr.sample_initial_state(rng)) for _ in range(30)}
            self.assertEqual(seen_rules, {0, 1, 2})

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

    def test_continual_resume_archived_milestones_truncates_sp_rounds_and_sigterm_syncs_meta(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg = apply_continual_selfplay_preset(
            _mini_continual_cfg(
                replay_window_min=8,
                rgsc_prob=0.0,
                balanced_opening_prob=0.0,
                random_opening_prob=0.0,
            ),
            "xiangqi",
            root_buf_cap=64,
        )
        arm = "arch_test"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            res1 = train_gumbel_az(
                g,
                cfg,
                seed=11,
                rounds=3,
                evals_per_round=16,
                train_steps_per_round=1,
                device=dev,
                save_dir=td_p,
                arm_name=arm,
                milestone_evals=(8,),
                checkpoint_every=1,
                eval_every=1,
                resume=True,
                stop_after_round=1,
            )
            self.assertEqual(int(res1["completed_rounds"]), 1)
            ms_fp = td_p / f"othello4_{arm}_e8.pt"
            sp_fp = td_p / f"othello4_{arm}_sp_rounds.jsonl"
            self.assertTrue(ms_fp.exists())
            self.assertTrue(sp_fp.exists())

            # Archived historical milestone files never block resume regardless of config, and _sp_rounds.jsonl self-heals
            self.assertFalse(hasattr(cfg, "allow_archived_milestones"))
            ms_fp.unlink()
            with sp_fp.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"round": 2, "cum_nn_evals": 999999}) + "\n")
                fh.write('{"round": 3')

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                res2 = train_gumbel_az(
                    g,
                    cfg,
                    seed=11,
                    rounds=3,
                    evals_per_round=16,
                    train_steps_per_round=1,
                    device=dev,
                    save_dir=td_p,
                    arm_name=arm,
                    milestone_evals=(8,),
                    checkpoint_every=1,
                    eval_every=1,
                    resume=True,
                    stop_after_round=2,
                )
            self.assertEqual(int(res2["completed_rounds"]), 2)
            self.assertIn("truncated", stdout_buf.getvalue())
            self.assertFalse(ms_fp.exists(), "must not recreate already-recorded historical milestone")
            rows = [json.loads(ln) for ln in sp_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([int(r["round"]) for r in rows], [1, 2])
            self.assertLess(int(rows[1]["cum_nn_evals"]), 999999)

            # Plain default non-continual PBBVWConfig also resumes when recorded historical milestones are archived
            plain_cfg = _mini_continual_cfg(
                replay_window_min=8,
                rgsc_prob=0.0,
                balanced_opening_prob=0.0,
                random_opening_prob=0.0,
            )
            plain_dir = td_p / "plain_cfg"
            train_gumbel_az(
                g,
                plain_cfg,
                seed=11,
                rounds=3,
                evals_per_round=16,
                train_steps_per_round=1,
                device=dev,
                save_dir=plain_dir,
                arm_name="plain_arch",
                milestone_evals=(8,),
                checkpoint_every=1,
                eval_every=1,
                resume=True,
                stop_after_round=1,
            )
            (plain_dir / "othello4_plain_arch_e8.pt").unlink()
            res_plain = train_gumbel_az(
                g,
                plain_cfg,
                seed=11,
                rounds=3,
                evals_per_round=16,
                train_steps_per_round=1,
                device=dev,
                save_dir=plain_dir,
                arm_name="plain_arch",
                milestone_evals=(8,),
                checkpoint_every=1,
                eval_every=1,
                resume=True,
                stop_after_round=2,
            )
            self.assertEqual(int(res_plain["completed_rounds"]), 2)
            self.assertFalse((plain_dir / "othello4_plain_arch_e8.pt").exists())

            # Passing a genuinely unrecorded milestone still raises cleanly
            with self.assertRaisesRegex(ValueError, "Cannot retroactively request"):
                train_gumbel_az(
                    g,
                    cfg,
                    seed=11,
                    rounds=3,
                    evals_per_round=16,
                    train_steps_per_round=1,
                    device=dev,
                    save_dir=td_p,
                    arm_name=arm,
                    milestone_evals=(4, 8),
                    checkpoint_every=1,
                    eval_every=1,
                    resume=True,
                    stop_after_round=3,
                )

            # SIGTERM graceful save (even with checkpoint_every=0) invokes round_callback with sigterm_checkpoint=True
            cb_calls: list[tuple[int, bool]] = []

            def _cb_sigterm(r_done: int, _m, _swa, _buf, entry: dict) -> None:
                is_sig = bool(entry.get("sigterm_checkpoint"))
                cb_calls.append((int(r_done), is_sig))
                if int(r_done) == 3 and not is_sig:
                    os.kill(os.getpid(), signal.SIGTERM)

            with self.assertRaises(SystemExit) as cm:
                train_gumbel_az(
                    g,
                    cfg,
                    seed=11,
                    rounds=5,
                    evals_per_round=16,
                    train_steps_per_round=1,
                    device=dev,
                    save_dir=td_p,
                    arm_name=arm,
                    milestone_evals=(8,),
                    checkpoint_every=0,
                    eval_every=1,
                    resume=True,
                    stop_after_round=5,
                    round_callback=_cb_sigterm,
                )
            self.assertEqual(cm.exception.code, 75)
            self.assertEqual(cb_calls, [(3, False), (3, True)])

    def test_scale_script_continual_refreshes_meta_json_on_checkpoint_and_missing_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cmd_base = [
                sys.executable,
                str(REPO / "scripts" / "run_xiangqi_scale.py"),
                "--mode",
                "train",
                "--continual",
                "--arm",
                "XQ_b3c320",
                "--seed",
                "17",
                "--save-dir",
                str(td_p),
                "--rounds",
                "4",
                "--evals-per-round",
                "16",
                "--train-steps",
                "1",
                "--n-parallel-sp",
                "2",
                "--n-evals-full",
                "2",
                "--checkpoint-every",
                "1",
                "--eval-every",
                "1",
                "--milestones",
                "9999999",
                "--compile-eval",
                "off",
                "--compile-train",
                "off",
                "--grad-checkpoint",
                "off",
                "--device",
                "cpu",
            ]
            subprocess.run([*cmd_base, "--stop-after-round", "1"], cwd=str(REPO), capture_output=True, text=True, check=True)
            meta_fp = td_p / "xiangqi_XQ_b3c320_r6b_cont_s17_meta.json"
            self.assertTrue(meta_fp.exists())
            meta1 = json.loads(meta_fp.read_text(encoding="utf-8"))
            self.assertEqual(int(meta1["completed_rounds"]), 1)
            self.assertIsInstance(meta1["base_lrs"], list)
            self.assertGreater(int(meta1["param_count"]), 0)

            # Simulate fresh VM without copied _meta.json: resume rebuilds _meta.json on checkpoint even with no milestone
            meta_fp.unlink()
            subprocess.run([*cmd_base, "--stop-after-round", "2"], cwd=str(REPO), capture_output=True, text=True, check=True)
            self.assertTrue(meta_fp.exists())
            meta2 = json.loads(meta_fp.read_text(encoding="utf-8"))
            self.assertEqual(int(meta2["completed_rounds"]), 2)
            self.assertGreater(int(meta2["cum_nn_evals"]), int(meta1["cum_nn_evals"]))

            # Also verify _on_round_callback itself refreshes _meta.json before DONE (at checkpoint_every & SIGTERM)
            from scripts import run_xiangqi_scale as rxs
            with mock.patch("scripts.run_xiangqi_scale.save_json_atomic", wraps=rxs.save_json_atomic) as save_spy:
                ns = argparse.Namespace(
                    mode="train",
                    arm="XQ_b3c320",
                    seed=17,
                    save_dir=str(td_p / "live_cb"),
                    continual=True,
                    rounds=4,
                    lr_total_rounds=0,
                    lr_decay_rounds=256,
                    stop_after_round=2,
                    evals_per_round=16,
                    train_steps=1,
                    n_parallel_sp=2,
                    n_evals_full=2,
                    eval_every=1,
                    checkpoint_every=1,
                    milestones="9999999",
                    compile_eval="off",
                    compile_train="off",
                    grad_checkpoint="off",
                    root_buf_cap=64,
                    tau_schedule_evals=0,
                    actor_spool_dir=None,
                    max_model_lag=8,
                    migrate_continual=False,
                    migrate_from=None,
                    external_restart_prob=-1.0,
                    train_openings_file="",
                    device="cpu",
                )
                rc = rxs.run_train(ns, torch.device("cpu"))
                self.assertEqual(rc, 0)
            written_rounds = [int(c.args[1]["completed_rounds"]) for c in save_spy.call_args_list]
            self.assertEqual(written_rounds, [1, 2, 2])
            self.assertIsNone(save_spy.call_args_list[0].args[1]["base_lrs"])
            self.assertIsNone(save_spy.call_args_list[0].args[1]["final_ckpt_rounds"])
            self.assertIsNone(save_spy.call_args_list[1].args[1]["final_ckpt_rounds"])
            self.assertIsInstance(save_spy.call_args_list[2].args[1]["base_lrs"], list)
            self.assertEqual(int(save_spy.call_args_list[2].args[1]["final_ckpt_rounds"]), 2)

            # Staged run whose live _meta.json recorded completed_rounds=2 (final_ckpt_rounds=None) must NOT skip
            live_meta_fp = td_p / "live_cb" / "xiangqi_XQ_b3c320_r6b_cont_s17_meta.json"
            staged_meta = json.loads(live_meta_fp.read_text(encoding="utf-8"))
            staged_meta["final_ckpt_rounds"] = None
            live_meta_fp.write_text(json.dumps(staged_meta), encoding="utf-8")
            stdout_staged = io.StringIO()
            with contextlib.redirect_stdout(stdout_staged):
                rc_staged = rxs.run_train(ns, torch.device("cpu"))
            self.assertEqual(rc_staged, 0)
            self.assertNotIn("skipping completed", stdout_staged.getvalue())
            repaired_meta = json.loads(live_meta_fp.read_text(encoding="utf-8"))
            self.assertEqual(int(repaired_meta["final_ckpt_rounds"]), 2)

            # Legacy _meta.json (without milestone_records or final_ckpt_rounds) still skips cleanly even when e*.pt archived
            legacy_meta = json.loads(live_meta_fp.read_text(encoding="utf-8"))
            legacy_meta.pop("milestone_records", None)
            legacy_meta.pop("final_ckpt_rounds", None)
            legacy_meta["cum_nn_evals"] = 32
            live_meta_fp.write_text(json.dumps(legacy_meta), encoding="utf-8")
            ns_legacy = argparse.Namespace(**{**vars(ns), "milestones": "16"})
            stdout_legacy = io.StringIO()
            with contextlib.redirect_stdout(stdout_legacy):
                rc_legacy = rxs.run_train(ns_legacy, torch.device("cpu"))
            self.assertEqual(rc_legacy, 0)
            self.assertIn("skipping completed", stdout_legacy.getvalue())

    def test_continual_milestones_crossed_unbounded_and_edge_triggered(self) -> None:
        self.assertEqual(continual_milestones_crossed(0, 33_554_432_000), list(CONTINUAL_MILESTONES))
        self.assertEqual(len(CONTINUAL_MILESTONES), 17)
        self.assertEqual(continual_milestones_crossed(33_554_432_000, 70_000_000_000), [67_108_864_000])
        self.assertEqual(continual_milestones_crossed(1_024_000, 2_048_000), [2_048_000])
        self.assertEqual(continual_milestones_crossed(1_023_999, 2_048_000), [1_024_000, 2_048_000])
        self.assertEqual(continual_milestones_crossed(1_500_000, 1_500_000), [])

    def test_save_ordering_and_non_multiple_last_round_sigterm(self) -> None:
        g = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg = apply_continual_selfplay_preset(
            _mini_continual_cfg(
                replay_window_min=8,
                rgsc_prob=0.0,
                balanced_opening_prob=0.0,
                random_opening_prob=0.0,
            ),
            "xiangqi",
            root_buf_cap=64,
        )
        arm = "post_ckpt_sigterm"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            resume_fp = td_p / f"othello4_{arm}_resume.pt"
            sp_fp = td_p / f"othello4_{arm}_sp_rounds.jsonl"
            events: list[tuple[int, bool, bool, int, int]] = []

            def _cb_ordered(r_done: int, _m, _swa, _buf, entry: dict) -> None:
                is_post = bool(entry.get("post_checkpoint"))
                is_sig = bool(entry.get("sigterm_checkpoint"))
                ck_round = int(torch.load(resume_fp, map_location="cpu", weights_only=False)["round"]) if resume_fp.exists() else 0
                sp_last = 0
                if sp_fp.exists():
                    lines = [json.loads(ln) for ln in sp_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if lines:
                        sp_last = int(lines[-1]["round"])
                events.append((int(r_done), is_post, is_sig, ck_round, sp_last))
                # Inject SIGTERM on final non-multiple round (r=3 with checkpoint_every=2) before post_checkpoint runs
                if int(r_done) == 3 and not is_post:
                    os.kill(os.getpid(), signal.SIGTERM)

            with self.assertRaises(SystemExit) as cm:
                train_gumbel_az(
                    g,
                    cfg,
                    seed=19,
                    rounds=3,
                    evals_per_round=16,
                    train_steps_per_round=1,
                    device=dev,
                    save_dir=td_p,
                    arm_name=arm,
                    milestone_evals=(8,),
                    checkpoint_every=2,
                    eval_every=1,
                    resume=False,
                    stop_after_round=3,
                    round_callback=_cb_ordered,
                )
            self.assertEqual(cm.exception.code, 75)
            # Round 1: pre-cb only (ckpt not saved); Round 2: pre-cb + post-cb after r=2 resume/sp; Round 3: pre-cb + single post-cb with sigterm after r=3 resume/sp
            self.assertEqual(
                events,
                [
                    (1, False, False, 0, 0),
                    (2, False, False, 0, 1),
                    (2, True, False, 2, 2),
                    (3, False, False, 2, 2),
                    (3, True, True, 3, 3),
                ],
            )

    def test_packed_bool_and_sparse_policy_matrix_exact_and_memory_footprint(self) -> None:
        rng = np.random.default_rng(2026)
        rows, cols = 64, 96
        dense_masks = rng.random((rows, cols)) < 0.35
        dense_pi = np.zeros((rows, cols), dtype=np.float32)
        for r in range(rows):
            nnz = 60 if r in (5, 42) else int(rng.integers(0, 44))
            if nnz > 0:
                chosen = rng.choice(cols, size=nnz, replace=False)
                vals = rng.random(nnz, dtype=np.float32) + np.float32(0.01)
                dense_pi[r, chosen] = vals
        dense_pi[7, 13] = np.float32(-0.0)
        dense_pi[5, 0] = np.float32(-0.0)

        pmat = _PackedBoolMatrix(rows, cols)
        smat = _SparsePolicyMatrix(rows, cols, inline_k=48)
        pmat[:rows] = dense_masks
        smat[:rows] = dense_pi
        np.testing.assert_array_equal(pmat[:], dense_masks)
        np.testing.assert_array_equal(smat[:].view(np.uint32), dense_pi.view(np.uint32))
        self.assertEqual(pmat[5, 3], dense_masks[5, 3])
        self.assertTrue(np.array_equal(smat[[5, 7, 42]], dense_pi[[5, 7, 42]]))

        # 2-tuple assignment like benchmark_hub_resume
        col_pick = np.stack([rng.choice(cols, size=8, replace=False) for _ in range(4)])
        row_pick = np.array([1, 3, 9, 12])[:, None]
        upd_vals = rng.random((4, 8), dtype=np.float32)
        dense_masks[row_pick, col_pick] = True
        pmat[row_pick, col_pick] = True
        dense_pi[row_pick, col_pick] = upd_vals
        smat[row_pick, col_pick] = upd_vals
        np.testing.assert_array_equal(pmat[:], dense_masks)
        np.testing.assert_array_equal(smat[:].view(np.uint32), dense_pi.view(np.uint32))

        # Xiangqi replay buffer memory footprint (< 1.5 KB/row with store_intra=True)
        xq = GAMES["xiangqi"]
        xq_buf = RootReplayBuffer(4096, xq.n_cells, xq.n_actions, store_intra=True)
        bytes_per_row = (
            sum(
                getattr(xq_buf, name).nbytes
                for name in (
                    "tokens", "masks", "pi_tgt", "v_tgt", "field_tgt", "has_pi",
                    "log_work_tgt", "draw_prob", "score_tgt", "st_v_tgt", "surprise_w",
                    "traj_id", "has_opp_pi", "intra_tokens", "intra_masks", "intra_pi_tgt", "intra_w",
                )
            )
            / 4096.0
        )
        self.assertLess(bytes_per_row, 1536.0)

        # Packed round-trip and legacy dense load round-trip preserve exact bits including -0.0
        buf1 = RootReplayBuffer(64, 4, cols, store_intra=True)
        toks = np.zeros((rows, 4), dtype=np.uint8)
        buf1.add_batch(
            toks,
            dense_masks,
            dense_pi,
            np.zeros((rows,), dtype=np.float32),
            toks,
            intra_tokens=toks,
            intra_masks=dense_masks,
            intra_pis=dense_pi,
            intra_ws=np.ones((rows,), dtype=np.float32),
        )
        sd_packed = buf1.state_dict()
        self.assertEqual(sd_packed["masks"]["__enc__"], "packbits_zlib_v1")
        self.assertEqual(sd_packed["pi_tgt"]["__enc__"], "csr_zlib_v1")

        buf2 = RootReplayBuffer(64, 4, cols, store_intra=True)
        buf2.load_state_dict(sd_packed)
        np.testing.assert_array_equal(buf2.masks[:rows], dense_masks)
        np.testing.assert_array_equal(buf2.pi_tgt[:rows].view(np.uint32), dense_pi.view(np.uint32))

        sd_dense = {**sd_packed, "masks": dense_masks.copy(), "pi_tgt": dense_pi.copy()}
        buf3 = RootReplayBuffer(64, 4, cols, store_intra=True)
        buf3.load_state_dict(sd_dense)
        np.testing.assert_array_equal(buf3.masks[:rows], dense_masks)
        np.testing.assert_array_equal(buf3.pi_tgt[:rows].view(np.uint32), dense_pi.view(np.uint32))

    def test_unbounded_root_replay_buffer_grows_past_300k_tracking_power_law_window(self) -> None:
        buf = RootReplayBuffer(
            0,
            2,
            8,
            window_enabled=True,
            window_r0=0.40,
            window_c=0.0,
            window_beta=0.72,
            window_min=8192,
        )
        self.assertTrue(buf.unbounded)
        self.assertEqual(buf.maxlen, 65536)

        k = 20_000
        tok = np.zeros((k, 2), dtype=np.uint8)
        msk = np.ones((k, 8), dtype=bool)
        pi = np.full((k, 8), 0.125, dtype=np.float32)
        fld = np.zeros((k, 2), dtype=np.uint8)
        for batch_idx in range(20):  # 400,000 cumulative rows -> W(400k) > 65,536
            v = np.full((k,), float(batch_idx), dtype=np.float32)
            buf.add_batch(tok, msk, pi, v, fld, traj_id=batch_idx + 1)

        self.assertGreater(buf.maxlen, 65536)
        self.assertGreaterEqual(buf.size, buf.active_window_size())
        # Advance cumulative rows to 3,000,000 where W(N) > 300,000 and verify buffer grows beyond 300k
        buf.total_rows_added = 3_000_000
        buf.add_batch(tok[:1000], msk[:1000], pi[:1000], np.full((1000,), 99.0, dtype=np.float32), fld[:1000])
        self.assertGreater(buf.maxlen, 300_000)
        self.assertGreaterEqual(buf.size, buf.active_window_size())
        restored = RootReplayBuffer(
            0,
            2,
            8,
            window_enabled=True,
            window_r0=0.40,
            window_c=0.0,
            window_beta=0.72,
            window_min=8192,
        )
        restored.load_state_dict(buf.state_dict())
        self.assertGreater(restored.maxlen, 300_000)
        self.assertEqual(restored.size, buf.size)
        self.assertEqual(restored.total_rows_added, buf.total_rows_added)

    def test_compute_continual_evals_full_and_actor_config_mixed_shard_ingest(self) -> None:
        base = PBBVWConfig(
            arch="transformer", d_model=32, n_heads=4, depth=2, n_parallel_sp=2, n_evals_full=32, compile_eval=False,
        )
        apply_continual_selfplay_preset(base, "xiangqi")
        self.assertEqual(base.root_buf_cap, 0)
        self.assertFalse(base.auto_scale_evals_full)
        self.assertEqual(compute_continual_evals_full(base, 0), 32)
        self.assertEqual(compute_continual_evals_full(base, 26_000_000), 32)

        opt_in = PBBVWConfig(
            arch="transformer", d_model=32, n_heads=4, depth=2, n_parallel_sp=2, n_evals_full=32, compile_eval=False,
        )
        apply_continual_selfplay_preset(opt_in, "xiangqi", auto_scale_evals_full=True)
        self.assertTrue(opt_in.auto_scale_evals_full)
        self.assertEqual(compute_continual_evals_full(opt_in, 0), 32)
        self.assertEqual(compute_continual_evals_full(opt_in, 26_000_000), 32)
        self.assertEqual(compute_continual_evals_full(opt_in, 30_000_000), 49)
        self.assertEqual(compute_continual_evals_full(opt_in, 140_000_000), 65)
        aggressive = PBBVWConfig(**{**opt_in.__dict__, "evals_scale_r0_rows": 500_000, "evals_scale_gamma": 0.28})
        self.assertEqual(compute_continual_evals_full(aggressive, 24_700_000), 65)
        self.assertEqual(compute_continual_evals_full(aggressive, 27_000_000), 97)
        self.assertEqual(compute_continual_evals_full(aggressive, 100_000_000), 129)
        self.assertEqual(compute_continual_evals_full(aggressive, 500_000_000), 193)
        self.assertEqual(compute_continual_evals_full(PBBVWConfig(**{**opt_in.__dict__, "n_evals_full": 512}), 26_000_000), 512)

        g = GAMES["othello4"]
        dev = torch.device("cpu")
        cfg0 = apply_continual_selfplay_preset(
            _mini_continual_cfg(n_parallel_sp=2, n_evals_full=4, replay_window_min=8),
            "othello4",
        )
        cfg1 = PBBVWConfig(**{**cfg0.__dict__, "n_evals_full": 8})
        model, _, _ = _build_gumbel_model_and_eval(g, cfg0, dev)
        model.eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            actor_sf = root / "actor.safetensors"
            save_actor_weights(actor_sf, model, g.name, "mini", cfg1)
            self.assertEqual(read_actor_config(actor_sf)["n_evals_full"], 8)
            legacy_pt = root / "legacy.pt"
            torch.save(model.state_dict(), legacy_pt)
            self.assertIsNone(read_actor_config(legacy_pt))

            spool = root / "spool"
            actor_spool = root / "actor_sp"
            publish_actor_model(spool, model=model, round_idx=0, cum_evals=0, game_name=g.name, arm_name="mini", cfg=cfg0, tau_play=0.25)
            w0 = SelfPlayActorWorker(g, cfg0, spool_dir=actor_spool, device=dev, evals_per_shard=48, seed=3)
            publish_actor_model(actor_spool, model=model, round_idx=0, cum_evals=0, game_name=g.name, arm_name="mini", cfg=cfg0, tau_play=0.25)
            w0.maybe_reload_model()
            s0 = w0.run_one_shard()
            self.assertIsNotNone(s0)

            publish_actor_model(spool, model=model, round_idx=1, cum_evals=48, game_name=g.name, arm_name="mini", cfg=cfg1, tau_play=0.25)
            w1 = SelfPlayActorWorker(g, cfg1, spool_dir=actor_spool, device=dev, evals_per_shard=64, seed=5)
            publish_actor_model(actor_spool, model=model, round_idx=1, cum_evals=48, game_name=g.name, arm_name="mini", cfg=cfg1, tau_play=0.25)
            w1.maybe_reload_model()
            s1 = w1.run_one_shard()
            self.assertIsNotNone(s1)

            incoming = spool / "incoming"
            incoming.mkdir(parents=True, exist_ok=True)
            (incoming / s0.name).write_bytes(s0.read_bytes())
            (incoming / s1.name).write_bytes(s1.read_bytes())
            buf = RootReplayBuffer(0, g.n_cells, g.n_actions, store_intra=cfg1.intra_tree_policy)
            with self.assertRaisesRegex(ValueError, "root_buf_cap"):
                buf.configure_capacity(8)
            ing = ingest_shards_for_round(
                spool,
                buf=buf,
                game_name=g.name,
                cfg=cfg1,
                current_round=2,
                target_evals=200,
                max_model_lag_rounds=4,
                traj_counter_start=0,
                game=g,
                device=dev,
            )
            self.assertEqual(ing["shards_consumed"], 2)
            self.assertTrue(all(v["outcome"] == "ingested" for v in ing["shard_verdicts"]))

    def test_packed_bool_and_sparse_policy_matrix_edge_cases(self) -> None:
        from minimax_flow.pb_bvw import _PackedBoolMatrix, _SparsePolicyMatrix

        bm = _PackedBoolMatrix(4, 17)
        bm[[2, 0], 0] = [True, False]
        self.assertTrue(bool(bm[2, 0]))
        self.assertFalse(bool(bm[0, 0]))
        dup_b = np.zeros((2, 17), dtype=np.bool_)
        dup_b[0, :5] = True
        bm[[1, 1]] = dup_b
        self.assertEqual(int(np.count_nonzero(bm[1])), 0)

        sp = _SparsePolicyMatrix(4, 96)
        sp[[2, 0], 0] = [0.75, 0.25]
        self.assertEqual(float(sp[2, 0]), 0.75)
        self.assertEqual(float(sp[0, 0]), 0.25)

        ov_row = np.zeros((2, 96), dtype=np.float32)
        ov_row[0, :55] = 1.0
        sp[[1, 1]] = ov_row
        self.assertEqual(int(np.count_nonzero(sp[1])), 0)
        self.assertNotIn(1, sp.overflow)

        single_ov = np.zeros((96,), dtype=np.float32)
        single_ov[:55] = 1.0
        sp[3] = single_ov
        sp_restored = _SparsePolicyMatrix(4, 96)
        sp_restored.load_packed_dict(sp.to_packed_dict(4), 4)
        self.assertIn(3, sp_restored.overflow)
        ov_c, ov_v = sp_restored.overflow[3]
        self.assertIsNone(ov_c.base)
        self.assertIsNone(ov_v.base)
        self.assertTrue(np.array_equal(sp_restored[3], single_ov))


if __name__ == "__main__":
    unittest.main()
