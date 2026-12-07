"""Regression tests for canonical joint-likelihood value_loss_weight=1.0 and standalone target_reuse."""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

import minimax_flow.games  # noqa: F401
from minimax_flow.games import GAMES
from minimax_flow.gomoku_recipe import SPECS as GM15_SPECS, build_arg_parser as gm_parser, build_gm15_cfg, train_cfg_from_args as gm_train_cfg
from minimax_flow.pb_bvw import PBBVWConfig, train_gumbel_az
from minimax_flow.xiangqi_recipe import XQ_SPECS, build_arg_parser as xq_parser, build_xq_cfg, train_cfg_from_args as xq_train_cfg
from scripts.run_hub_task import resolve_run_setup


class CanonicalValueWeightTests(unittest.TestCase):
    def test_recipes_and_hub_setup_default_to_canonical_unit_value_weight(self) -> None:
        self.assertEqual(PBBVWConfig().value_loss_weight, 1.0)
        xq_cfg = build_xq_cfg(XQ_SPECS["XQ_b3c320"], lr_total_rounds=64, continual=True)
        gm_cfg = build_gm15_cfg(GM15_SPECS["GM15_b3c320"], lr_total_rounds=64, continual=True)
        self.assertEqual(xq_cfg.value_loss_weight, 1.0)
        self.assertEqual(gm_cfg.value_loss_weight, 1.0)
        self.assertEqual(xq_cfg.intra_scale_mode, "prop")
        self.assertEqual(gm_cfg.intra_scale_mode, "prop")

        xq_args = xq_parser().parse_args(["--mode", "train", "--continual"])
        gm_args = gm_parser().parse_args(["--mode", "train", "--continual"])
        self.assertEqual(xq_train_cfg(xq_args, torch.device("cpu")).value_loss_weight, 1.0)
        self.assertEqual(gm_train_cfg(gm_args, torch.device("cpu")).value_loss_weight, 1.0)

        for game_name, arm in (("xiangqi", "XQ_b6c512"), ("gomoku15_multirule", "GM15_b3c320"), ("go9", "b3c128")):
            setup = resolve_run_setup(
                {"game": game_name, "arm": arm, "seed": 17, "samples_per_round": 65536},
                {},
                torch.device("cpu"),
            )
            self.assertEqual(setup.cfg.value_loss_weight, 1.0)

    def test_resume_from_legacy_035_checkpoint_transitions_cleanly_to_10(self) -> None:
        game = GAMES["othello4"]
        base_cfg = PBBVWConfig(
            d_model=32,
            n_heads=2,
            depth=1,
            value_bins=3,
            n_evals_full=8,
            n_evals_fast=1,
            p_full_search=0.5,
            n_parallel_sp=4,
            node_batch_size=8,
            td_batch_size=8,
            intra_tree_policy=True,
            intra_tree_min_visits=2,
            intra_scale_mode="prop",
            two_fold_replay=True,
            value_loss_weight=0.35,
            target_reuse=4.0,
            lr_schedule="inv_sqrt",
            lr_decay_rounds=16,
            lr_min_ratio=0.2,
            compile_eval=False,
            compile_train=False,
            use_d4=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp)
            train_gumbel_az(
                game,
                base_cfg,
                rounds=4,
                evals_per_round=64,
                train_steps_per_round=4,
                seed=7,
                device=torch.device("cpu"),
                save_dir=save_dir,
                arm_name="vw_mig",
                stop_after_round=2,
                checkpoint_every=1,
            )
            resume_fp = save_dir / f"{game.name}_vw_mig_resume.pt"
            ck_before = torch.load(resume_fp, map_location="cpu", weights_only=False)
            self.assertAlmostEqual(float(ck_before["value_loss_weight"]), 0.35)
            self.assertIn("local_sample_credit", ck_before)

            canon_cfg = replace(base_cfg, value_loss_weight=1.0)
            train_gumbel_az(
                game,
                canon_cfg,
                rounds=4,
                evals_per_round=64,
                train_steps_per_round=4,
                seed=7,
                device=torch.device("cpu"),
                save_dir=save_dir,
                arm_name="vw_mig",
                stop_after_round=4,
                checkpoint_every=1,
            )
            ck_after = torch.load(resume_fp, map_location="cpu", weights_only=False)
            self.assertEqual(int(ck_after["round"]), 4)
            self.assertAlmostEqual(float(ck_after["value_loss_weight"]), 1.0)
            rows_added = int(ck_after["buf"]["total_rows_added"])
            trained_root = int(ck_after["train_root_rows"])
            self.assertLessEqual(trained_root, int(rows_added * 4.0) + 16)


if __name__ == "__main__":
    unittest.main()
