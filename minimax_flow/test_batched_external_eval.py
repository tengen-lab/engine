"""Unit & parity tests for FP32 Ray2 gate precision, 32-multiple width check, and batched concurrent external eval."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.external_binaries import engine_binary
from minimax_flow.backbone_v2 import ChannelSplitDiffRay2D, PackedTwoStateRayScan2D  # noqa: E402
from minimax_flow.batched_external_eval import (  # noqa: E402
    play_paired_pikafish_openings_batched,
    play_paired_rapfi_multirule_batched,
)
from minimax_flow.games import GAMES  # noqa: E402
from minimax_flow.gomoku_external import play_paired_rapfi_multirule  # noqa: E402
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_NAMES, RULE_RENJU, RULE_STANDARD  # noqa: E402
from minimax_flow.idea30_kit import build_idea30_model, save_json_atomic  # noqa: E402
from minimax_flow.pb_bvw import GumbelSearchAgent  # noqa: E402
from minimax_flow.xiangqi import XiangqiGame  # noqa: E402
from minimax_flow.xiangqi_external import play_paired_pikafish_openings  # noqa: E402
from scripts.run_fast_milestone_eval import main as fast_eval_main  # noqa: E402
from scripts.run_gomoku15_multirule_scale import SPECS as GM_SPECS, save_tag_for as gm_save_tag_for  # noqa: E402
from scripts.run_xiangqi_scale import XQ_SPECS, save_tag_for as xq_save_tag_for  # noqa: E402


class _MockPikafishPlayer:
    """Deterministic position-hash UCI opponent verifying clean per-game lifecycle & close()."""

    def __init__(self, *, fail_on_call: int | None = None, closed_log: list[bool] | None = None) -> None:
        self.new_games = 0
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.closed_log = closed_log
        self.closed = False
        self._game = XiangqiGame(max_moves=0)

    def new_game(self) -> None:
        self.new_games += 1

    def search_position(self, *, moves_uci: list[str] | tuple[str, ...] = (), **_kw) -> tuple[str, int]:
        self.calls += 1
        if self.fail_on_call is not None and self.calls >= self.fail_on_call:
            raise RuntimeError("injected Pikafish worker failure")
        st = self._game.initial_state()
        for mv in moves_uci:
            st = self._game.step(st, self._game.uci_to_action(st, mv))
        legal = self._game.legal_actions(st)
        idx = (len(moves_uci) * 31 + len(legal) * 7) % len(legal)
        return self._game.action_to_uci(st, legal[idx]), 0

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if self.closed_log is not None:
                self.closed_log.append(True)


class _MockRapfiPlayer:
    """Deterministic stateful Gomocup opponent verifying BEGIN / BOARD / TURN / RESTART & close()."""

    def __init__(self, *, rule: int = 0, fail_on_turn: bool = False, closed_log: list[bool] | None = None) -> None:
        self.rule = int(rule)
        self.fail_on_turn = bool(fail_on_turn)
        self.closed_log = closed_log
        self.closed = False
        self.occupied: set[int] = set()
        self.new_games = 0
        self._game = GAMES["gomoku15_multirule"]
        self._game_rule = {0: RULE_FREESTYLE, 1: RULE_STANDARD, 4: RULE_RENJU}[self.rule]
        self._st: bytes | None = None

    def new_game(self) -> None:
        self.new_games += 1
        self.occupied.clear()
        self._st = self._game.initial_state(self._game_rule)

    def _pick_free(self, salt: int) -> int:
        assert self._st is not None
        legal = self._game.legal_actions(self._st)
        mv = int(legal[(salt + len(self.occupied) * 13) % len(legal)])
        self.occupied.add(mv)
        self._st = self._game.step(self._st, mv)
        return mv

    def begin(self) -> int:
        if len(self.occupied) != 0:
            raise AssertionError("BEGIN called on non-empty Rapfi board")
        return self._pick_free(11)

    def play_board_openings(self, moves: list[int]) -> int:
        self.occupied = {int(m) for m in moves}
        self._st = self._game.state_from_moves(self._game_rule, [int(m) for m in moves])
        return self._pick_free(29)

    def turn(self, opp_act: int) -> int:
        if self.fail_on_turn:
            raise RuntimeError("injected Rapfi worker failure")
        assert self._st is not None
        self.occupied.add(int(opp_act))
        self._st = self._game.step(self._st, int(opp_act))
        return self._pick_free(47)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if self.closed_log is not None:
                self.closed_log.append(True)


class TestBatchedExternalEvalAndRay2(unittest.TestCase):
    def test_ray2_fp32_gate_linear_and_32_width_constraint(self) -> None:
        with self.assertRaises(ValueError):
            PackedTwoStateRayScan2D(48, 4, 4, n_gate_groups=2, use_triton=False)
        for d_ok in (32, 64, 96, 160, 192, 256):
            mod = PackedTwoStateRayScan2D(d_ok, 4, 4, n_gate_groups=2, use_triton=False)
            self.assertEqual(mod.d_model, d_ok)

        # Tiny input perturbation (0.002) against bias=log(0.9/0.1)~2.197 would round to 0 in BF16 F.linear!
        torch.manual_seed(23)
        op_fp32 = PackedTwoStateRayScan2D(32, 2, 3, n_gate_groups=2, use_triton=False)
        with torch.no_grad():
            op_fp32.w_gates.weight.fill_(1e-3)
        import copy

        op_bf16 = copy.deepcopy(op_fp32)
        x = torch.randn(2, 6, 32)
        y_fp32 = op_fp32(x)
        y_fp32.pow(2).sum().backward()

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y_bf16 = op_bf16(x)
        y_bf16.float().pow(2).sum().backward()

        # Verify gate difference induced by tiny weights is NOT quantized out vs zeroed weights
        op_zero = copy.deepcopy(op_fp32)
        with torch.no_grad():
            op_zero.w_gates.weight.zero_()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y_zero = op_zero(x)
        diff_gate = float((y_bf16.detach().float() - y_zero.detach().float()).abs().max())
        self.assertGreater(diff_gate, 1e-4)

        g_fp32 = op_fp32.w_gates.weight.grad
        g_bf16 = op_bf16.w_gates.weight.grad
        assert g_fp32 is not None and g_bf16 is not None
        self.assertTrue(bool(torch.isfinite(g_bf16).all()))
        self.assertGreater(float(g_bf16.abs().max()), 1e-5)
        self.assertLess(float((g_fp32 - g_bf16).abs().max()), 5e-2)

        # ChannelSplitDiffRay2D(ray_two_state=True): rejects non-32-multiple d_model=48 (d_ray=24), accepts d_model=64 (d_ray=32)
        with self.assertRaises(ValueError):
            ChannelSplitDiffRay2D(48, 3, 3, ray_two_state=True, use_triton=False)
        cs_fp32 = ChannelSplitDiffRay2D(64, 3, 3, ray_two_state=True, use_triton=False)
        with torch.no_grad():
            assert cs_fp32.w_gates_ray2 is not None
            cs_fp32.w_gates_ray2.weight.fill_(1e-3)
        cs_bf16 = copy.deepcopy(cs_fp32)
        mask = torch.ones(2, 9, dtype=torch.bool)
        mask[:, 0] = False
        x_cs = torch.randn(2, 9, 64)
        y_cs_fp = cs_fp32(x_cs, valid_cell_mask=mask)
        y_cs_fp.pow(2).sum().backward()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y_cs_bf = cs_bf16(x_cs, valid_cell_mask=mask)
        y_cs_bf.float().pow(2).sum().backward()
        assert cs_bf16.w_gates_ray2 is not None and cs_bf16.w_gates_ray2.weight.grad is not None
        self.assertTrue(bool(torch.isfinite(cs_bf16.w_gates_ray2.weight.grad).all()))
        self.assertGreater(float(cs_bf16.w_gates_ray2.weight.grad.abs().max()), 1e-5)
        self.assertLess(float((y_cs_fp.detach() - y_cs_bf.detach().float()).abs().max()), 5e-2)

    def test_pikafish_batched_matches_serial_and_cleans_up(self) -> None:
        game = XiangqiGame(max_moves=10)
        spec = dict(
            XQ_SPECS["XQ_b3c320"],
            d_model=64,
            d_outer_override=64,
            d_inner_override=32,
            n_heads=2,
            n_heads_override=2,
            ffn_hidden_override=64,
            n_outer_override=1,
            depth=3,
        )
        torch.manual_seed(5)
        model = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).eval()
        # Mix even-ply (Red to move) and odd-ply (Black to move) openings
        openings = [
            [],
            ["b2e2"],
            ["c3c4", "h7e7"],
        ]

        ag_serial = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=2, max_considered_actions=8, use_proof_bounds=True)
        serial_pf = _MockPikafishPlayer()
        try:
            serial_games = []
            res_serial = play_paired_pikafish_openings(ag_serial, serial_pf, game, openings, eval_max_moves=10, games_out=serial_games)
        finally:
            serial_pf.close()

        closed_log: list[bool] = []
        ag_batch1 = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=2, max_considered_actions=8, use_proof_bounds=True)
        batch_games = []
        res_batch1 = play_paired_pikafish_openings_batched(
            ag_batch1,
            openings,
            player_factory=lambda: _MockPikafishPlayer(closed_log=closed_log),
            eval_max_moves=10,
            max_workers=4,
            max_batch=1,
            games_out=batch_games,
        )
        self.assertEqual(batch_games, serial_games)
        self.assertEqual(len(closed_log), 4)
        self.assertEqual(game.max_moves, 10)
        for k in (
            "games",
            "pairs",
            "wins",
            "draws",
            "losses",
            "score_first",
            "score_second",
            "score_red",
            "score_black",
            "opening_scores",
        ):
            self.assertEqual(res_batch1[k], res_serial[k], f"Mismatch for key {k}")
        for k in ("score", "elo_diff", "mean_plies"):
            self.assertAlmostEqual(float(res_batch1[k]), float(res_serial[k]), places=10)

        # Multi-tree batched run should complete deterministically with same shape/score bounds
        ag_batch8 = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=2, max_considered_actions=8, use_proof_bounds=True)
        res_batch8 = play_paired_pikafish_openings_batched(
            ag_batch8,
            openings,
            player_factory=_MockPikafishPlayer,
            eval_max_moves=10,
            max_workers=4,
            max_batch=8,
        )
        self.assertEqual(res_batch8["games"], len(openings) * 2)

        # Exception mid-match must close all spawned workers without leaking
        err_closed: list[bool] = []
        with self.assertRaises(RuntimeError):
            play_paired_pikafish_openings_batched(
                ag_batch8,
                openings,
                player_factory=lambda: _MockPikafishPlayer(fail_on_call=1, closed_log=err_closed),
                eval_max_moves=10,
                max_workers=3,
                max_batch=4,
            )
        self.assertEqual(len(err_closed), 3)

        # Partial worker-pool constructor failure must still close already-spawned workers
        partial_closed: list[bool] = []
        spawn_count = 0

        def _partial_fail_pf():
            nonlocal spawn_count
            spawn_count += 1
            if spawn_count >= 2:
                raise RuntimeError("injected spawn failure #2")
            return _MockPikafishPlayer(closed_log=partial_closed)

        with self.assertRaises(RuntimeError):
            play_paired_pikafish_openings_batched(
                ag_batch8,
                openings,
                player_factory=_partial_fail_pf,
                eval_max_moves=10,
                max_workers=3,
            )
        self.assertEqual(len(partial_closed), 1)

        # Real Pikafish UCI binary parity when installed
        pf_bin = engine_binary("pikafish")
        if pf_bin.exists():
            from minimax_flow.xiangqi_external import PikafishUCIPlayer

            real_ops = [[], ["b2e2"]]
            ag_real_s = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=2, max_considered_actions=8, use_proof_bounds=True)
            with PikafishUCIPlayer(binary_path=pf_bin, nodes=100, threads=1, hash_mb=16) as pf_s:
                res_rs = play_paired_pikafish_openings(ag_real_s, pf_s, game, real_ops, eval_max_moves=10)
            ag_real_b = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=2, max_considered_actions=8, use_proof_bounds=True)
            res_rb = play_paired_pikafish_openings_batched(
                ag_real_b,
                real_ops,
                binary_path=pf_bin,
                nodes=100,
                threads=1,
                hash_mb=16,
                eval_max_moves=10,
                max_workers=2,
                max_batch=1,
            )
            for k in ("games", "wins", "draws", "losses", "opening_scores"):
                self.assertEqual(res_rb[k], res_rs[k], f"Real Pikafish parity mismatch for {k}")

    def test_rapfi_batched_matches_serial_across_all_rules_and_cleans_up(self) -> None:
        game = GAMES["gomoku15_multirule"]
        spec = dict(
            GM_SPECS["GM15_b3c320"],
            d_model=64,
            d_outer_override=64,
            d_inner_override=32,
            n_heads=2,
            n_heads_override=2,
            ffn_hidden_override=64,
            n_outer_override=1,
            depth=3,
        )
        torch.manual_seed(9)
        model = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).eval()

        class _NearWinMockRapfi(_MockRapfiPlayer):
            pass

        for rule_id, rp_rule in ((RULE_FREESTYLE, 0), (RULE_STANDARD, 1), (RULE_RENJU, 4)):
            # Construct near-5 openings so games terminate within ~10-20 plies cleanly on CPU
            # Black has 3-in-a-row, White has 2 stones away
            openings = [
                [],  # exercises BEGIN vs BOARD path
                [112, 0, 113, 1, 114, 15],
            ]
            # Wait: for fast deterministic completion in unit test, pick openings where line-4 is one step away,
            # or limit to 2 short games using budget_evals=1!
            ag_s = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8, use_proof_bounds=True)
            rp_s = _NearWinMockRapfi(rule=rp_rule)
            try:
                serial_games = []
                res_s = play_paired_rapfi_multirule(ag_s, rp_s, rule=rule_id, openings_moves=openings, games_out=serial_games)
            finally:
                rp_s.close()

            closed_log: list[bool] = []
            ag_b = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8, use_proof_bounds=True)
            batch_games = []
            res_b = play_paired_rapfi_multirule_batched(
                ag_b,
                rule=rule_id,
                openings_moves=openings,
                player_factory=lambda r=rp_rule: _NearWinMockRapfi(rule=r, closed_log=closed_log),
                max_workers=4,
                max_batch=1,
                games_out=batch_games,
            )
            self.assertEqual(batch_games, serial_games)
            self.assertEqual(len(closed_log), 4)
            for k in ("rule", "games", "pairs", "wins", "draws", "losses", "distinct_games", "opening_scores"):
                self.assertEqual(res_b[k], res_s[k], f"Mismatch on rule={rule_id} key={k}")
            for k in ("score", "elo_diff", "avg_plies"):
                self.assertAlmostEqual(float(res_b[k]), float(res_s[k]), places=10)

            # Also exercise batched multi-tree inference (max_batch=8) on multi-rule Gomoku
            ag_b8 = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8, use_proof_bounds=True)
            res_b8 = play_paired_rapfi_multirule_batched(
                ag_b8,
                rule=rule_id,
                openings_moves=openings,
                player_factory=lambda r=rp_rule: _NearWinMockRapfi(rule=r),
                max_workers=4,
                max_batch=8,
            )
            self.assertEqual(res_b8["games"], len(openings) * 2)

        # Immediate terminal reply on 1st opponent move + slot reuse across smaller max_workers=2
        class _ImmediateWinMockRapfi(_MockRapfiPlayer):
            def play_board_openings(self, moves: list[int]) -> int:
                return 115  # completes 5-in-a-row 111..115 on Black's 1st reply!

        imm_ops = [[111, 0, 112, 1, 113, 2, 114, 3], [96, 0, 97, 1, 98, 2, 99, 3]]
        ag_imm_s = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8)
        rp_imm_s = _ImmediateWinMockRapfi(rule=0)
        try:
            res_imm_s = play_paired_rapfi_multirule(ag_imm_s, rp_imm_s, rule=RULE_FREESTYLE, openings_moves=imm_ops[:1])
        finally:
            rp_imm_s.close()
        ag_imm_b = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8)
        res_imm_b = play_paired_rapfi_multirule_batched(
            ag_imm_b,
            rule=RULE_FREESTYLE,
            openings_moves=imm_ops[:1],
            player_factory=lambda: _ImmediateWinMockRapfi(rule=0),
            max_workers=2,
            max_batch=2,
        )
        self.assertEqual(res_imm_b["opening_scores"], res_imm_s["opening_scores"])

        # Rule mismatch & worker exception & illegal Rapfi move cleanup checks
        ag_err = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8)

        class _IllegalRapfi(_MockRapfiPlayer):
            def play_board_openings(self, moves: list[int]) -> int:
                return int(moves[0])  # occupied cell -> illegal!

        illegal_closed: list[bool] = []
        with self.assertRaises(RuntimeError):
            play_paired_rapfi_multirule_batched(
                ag_err,
                rule=RULE_FREESTYLE,
                openings_moves=[[112, 0]],
                player_factory=lambda: _IllegalRapfi(rule=0, closed_log=illegal_closed),
                max_workers=2,
            )
        self.assertEqual(len(illegal_closed), 2)
        wrong_closed: list[bool] = []
        with self.assertRaises(ValueError):
            play_paired_rapfi_multirule_batched(
                ag_err,
                rule=RULE_RENJU,
                openings_moves=[[112, 0]],
                player_factory=lambda: _MockRapfiPlayer(rule=0, closed_log=wrong_closed),
                max_workers=2,
            )
        self.assertEqual(len(wrong_closed), 2)

        turn_err_closed: list[bool] = []
        with self.assertRaises(RuntimeError):
            play_paired_rapfi_multirule_batched(
                ag_err,
                rule=RULE_FREESTYLE,
                openings_moves=[[112, 0], [113, 1]],
                player_factory=lambda: _MockRapfiPlayer(rule=0, fail_on_turn=True, closed_log=turn_err_closed),
                max_workers=3,
            )
        self.assertEqual(len(turn_err_closed), 3)

        # Real Rapfi Gomocup binary parity when installed
        rp_bin = engine_binary("rapfi")
        if rp_bin.exists():
            from minimax_flow.gomoku_external import RapfiGomocupPlayer

            real_ops = [[], [112, 0]]
            for rule_id, rp_rule in ((RULE_FREESTYLE, 0), (RULE_RENJU, 4)):
                ag_rs = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8, use_proof_bounds=True)
                with RapfiGomocupPlayer(binary_path=rp_bin, max_node=32, threads=1, rule=rp_rule) as rp_s:
                    res_rs = play_paired_rapfi_multirule(ag_rs, rp_s, rule=rule_id, openings_moves=real_ops)
                ag_rb = GumbelSearchAgent(game, model, torch.device("cpu"), budget_evals=1, max_considered_actions=8, use_proof_bounds=True)
                res_rb = play_paired_rapfi_multirule_batched(
                    ag_rb,
                    rule=rule_id,
                    openings_moves=real_ops,
                    binary_path=rp_bin,
                    max_node=32,
                    threads=1,
                    max_workers=2,
                    max_batch=1,
                )
                for k in ("games", "wins", "draws", "losses", "distinct_games", "opening_scores"):
                    self.assertEqual(res_rb[k], res_rs[k], f"Real Rapfi parity mismatch on rule={rule_id} key={k}")

    def test_fast_milestone_eval_cli_xiangqi_and_gomoku(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fast_eval_cli_") as td:
            root = Path(td)
            # 1) Xiangqi two-milestone CLI smoke
            xq_dir = root / "xq"
            xq_dir.mkdir()
            g_xq = GAMES["xiangqi"]
            spec_xq = dict(
                XQ_SPECS["XQ_b3c320"],
                d_model=64,
                d_outer_override=64,
                d_inner_override=32,
                n_heads=2,
                n_heads_override=2,
                ffn_hidden_override=64,
                n_outer_override=1,
                depth=3,
            )
            m_xq = build_idea30_model(g_xq, spec_xq, pass_token_mode="legacy", value_bins=3).eval()
            tag_xq = xq_save_tag_for("XQ_b3c320", seed=17, continual=True)
            for mv in (1024000, 2048000):
                torch.save(m_xq.state_dict(), xq_dir / f"xiangqi_{tag_xq}_e{mv}.pt")
            save_json_atomic(
                xq_dir / f"xiangqi_{tag_xq}_meta.json",
                {
                    "game": "xiangqi",
                    "arm": tag_xq,
                    "arm_short": "XQ_b3c320",
                    **spec_xq,
                    "pass_token_mode": "legacy",
                    "value_bins": 3,
                    "cum_nn_evals": 2048000,
                    "swa_count": 0,
                    "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}},
                },
            )
            save_json_atomic(
                xq_dir / "xq_tiny_eval.json",
                {"openings": [{"moves": ["b2e2"], "state_hex": g_xq.step(g_xq.initial_state(), g_xq.uci_to_action(g_xq.initial_state(), "b2e2")).hex()}]},
            )
            rc = fast_eval_main([
                "--game", "xiangqi",
                "--arm", "XQ_b3c320",
                "--save-dir", str(xq_dir),
                "--eval-openings-file", str(xq_dir / "xq_tiny_eval.json"),
                "--seed", "17",
                "--continual",
                "--milestones", "1024000,2048000",
                "--arena-batch-size", "2",
                "--xq-ladder-eval-m", "2",
                "--eval-max-moves", "6",
                "--compile-eval", "off",
                "--skip-pikafish",
                "--device", "cpu",
            ])
            self.assertEqual(rc, 0)
            xq_lad_fp = xq_dir / f"ladder_{tag_xq}.json"
            self.assertTrue(xq_lad_fp.is_file())
            xq_lad_doc = json.loads(xq_lad_fp.read_text(encoding="utf-8"))
            self.assertIn("e2048000", xq_lad_doc["ratings"])
            for mv in (1024000, 2048000):
                doc = json.loads((xq_dir / f"eval_{tag_xq}_m{mv}.json").read_text(encoding="utf-8"))
                self.assertEqual(doc["milestone"], mv)
                self.assertEqual(doc["compile_eval_mode"], "off")
                self.assertIn("wall_breakdown_s", doc)

            # 2) Multi-rule Gomoku15 two-milestone CLI smoke including ladder JSON persistence
            gm_dir = root / "gm"
            gm_data = root / "gm_data"
            gm_dir.mkdir()
            gm_data.mkdir()
            g_gm = GAMES["gomoku15_multirule"]
            spec_gm = dict(
                GM_SPECS["GM15_b3c320"],
                d_model=64,
                d_outer_override=64,
                d_inner_override=32,
                n_heads=2,
                n_heads_override=2,
                ffn_hidden_override=64,
                n_outer_override=1,
                depth=3,
            )
            m_gm = build_idea30_model(g_gm, spec_gm, pass_token_mode="legacy", value_bins=3).eval()
            tag_gm = gm_save_tag_for("GM15_b3c320", seed=17, continual=True)
            for mv in (2048000, 4096000):
                torch.save(m_gm.state_dict(), gm_dir / f"gomoku15_multirule_{tag_gm}_e{mv}.pt")
            save_json_atomic(
                gm_dir / f"gomoku15_multirule_{tag_gm}_meta.json",
                {
                    "game": "gomoku15_multirule",
                    "rule_cond_modes": 4,
                    "arm": tag_gm,
                    "arm_short": "GM15_b3c320",
                    **spec_gm,
                    "pass_token_mode": "legacy",
                    "value_bins": 3,
                    "cum_nn_evals": 4096000,
                    "swa_count": 0,
                    "milestone_records": {"2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}},
                },
            )
            for rid in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU):
                rn = RULE_NAMES[rid]
                save_json_atomic(
                    gm_data / f"gomoku15_eval_{rn}_50.json",
                    {"rule": rid, "openings": [{"rule": rid, "moves": [112, 0]}]},
                )
            rc_gm = fast_eval_main([
                "--game", "gomoku15_multirule",
                "--arm", "GM15_b3c320",
                "--save-dir", str(gm_dir),
                "--data-dir", str(gm_data),
                "--seed", "17",
                "--continual",
                "--milestones", "2048000,4096000",
                "--ladder-eval-m", "1",
                "--compile-eval", "off",
                "--skip-rapfi",
                "--device", "cpu",
            ])
            self.assertEqual(rc_gm, 0)
            ladder_fp = gm_dir / f"ladder_{tag_gm}.json"
            self.assertTrue(ladder_fp.is_file())
            lad_doc = json.loads(ladder_fp.read_text(encoding="utf-8"))
            self.assertIn("e4096000", lad_doc["ratings"])
            self.assertIn("by_rule", lad_doc)
            doc_gm = json.loads((gm_dir / f"eval_{tag_gm}_m4096000.json").read_text(encoding="utf-8"))
            self.assertEqual(doc_gm["exp"], "gomoku15_multirule_eval")
            self.assertEqual(len(doc_gm["opening_probes"]), 2)

    def test_root_replay_buffer_compact_state_dict_lossless_and_legacy_compat(self) -> None:
        from minimax_flow.pb_bvw import RootReplayBuffer

        fields = (
            "tokens", "masks", "pi_tgt", "v_tgt", "field_tgt", "has_pi",
            "log_work_tgt", "draw_prob", "score_tgt", "st_v_tgt", "has_opp_pi",
            "surprise_w", "traj_id", "opp_pi_tgt", "intra_tokens", "intra_masks", "intra_pi_tgt", "intra_w",
        )
        rng = np.random.default_rng(2026)

        with tempfile.TemporaryDirectory(prefix="compact_replay_test_") as td:
            td_p = Path(td)
            # 1. Empty buffer roundtrip (size=0)
            empty_buf = RootReplayBuffer(64, 90, 2086, store_opp_pi=True, store_intra=True)
            empty_fp = td_p / "empty.pt"
            torch.save(empty_buf.state_dict(), empty_fp)
            empty_loaded = torch.load(empty_fp, map_location="cpu", weights_only=False)
            empty_dst = RootReplayBuffer(64, 90, 2086, store_opp_pi=True, store_intra=True)
            empty_dst.load_state_dict(empty_loaded)
            self.assertEqual(empty_dst.size, 0)
            self.assertEqual(empty_dst.cursor, 0)

            # 2. Xiangqi-shaped sparse policies + bool masks + fast non-search rows + circular wrap
            src = RootReplayBuffer(256, 90, 2086, store_opp_pi=True, store_intra=True)
            n = 200
            src.size = n
            src.cursor = 73
            src.total_rows_added = 456
            src.tokens[:n] = rng.integers(0, 15, size=(n, 90), dtype=np.uint8)
            src.masks[:n] = rng.random((n, 2086)) < 0.025
            src.pi_tgt[:n].fill(0.0)
            src.opp_pi_tgt[:n].fill(0.0)
            src.intra_pi_tgt[:n].fill(0.0)
            src.has_pi[:n] = (rng.random(n) < 0.25)
            src.has_opp_pi[:n] = (rng.random(n) < 0.20)
            for row in range(n):
                if src.has_pi[row]:
                    cols = rng.choice(2086, size=16, replace=False)
                    vals = rng.dirichlet(np.ones(16)).astype(np.float32)
                    src.pi_tgt[row, cols] = vals
                    src.masks[row, cols] = True
                if src.has_opp_pi[row]:
                    ocols = rng.choice(2086, size=8, replace=False)
                    src.opp_pi_tgt[row, ocols] = rng.dirichlet(np.ones(8)).astype(np.float32)
                if row % 2 == 0:
                    icols = rng.choice(2086, size=12, replace=False)
                    src.intra_pi_tgt[row, icols] = rng.dirichlet(np.ones(12)).astype(np.float32)
            src.intra_tokens[:n] = rng.integers(0, 15, size=(n, 90), dtype=np.uint8)
            src.intra_masks[:n] = rng.random((n, 2086)) < 0.025
            src.intra_w[:n] = rng.uniform(0.0, 2.0, size=n).astype(np.float32)
            src.v_tgt[:n] = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
            src.field_tgt[:n] = rng.integers(0, 3, size=(n, 90), dtype=np.uint8)
            src.log_work_tgt[:n] = rng.uniform(0.0, 5.0, size=n).astype(np.float32)
            src.draw_prob[:n] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
            src.score_tgt[:n] = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
            src.st_v_tgt[:n] = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
            src.surprise_w[:n] = rng.uniform(0.5, 2.0, size=n).astype(np.float32)
            src.traj_id[:n] = rng.integers(1, 10000, size=n, dtype=np.int64)

            zero_action = np.flatnonzero(src.pi_tgt[0] == 0)[0]
            src.pi_tgt[0, zero_action] = -0.0
            dense_bytes = sum(int(getattr(src, f)[:n].nbytes) for f in fields)
            compact_sd = src.state_dict()
            self.assertIsNotNone(compact_sd.get("intra_tokens"))
            self.assertEqual(compact_sd["masks"]["__enc__"], "packbits_zlib_v1")
            self.assertEqual(compact_sd["pi_tgt"]["__enc__"], "csr_zlib_v1")
            compact_fp = td_p / "compact.pt"
            torch.save(compact_sd, compact_fp)
            compact_bytes = compact_fp.stat().st_size
            self.assertLess(compact_bytes, 0.12 * dense_bytes)

            loaded_sd = torch.load(compact_fp, map_location="cpu", weights_only=False)
            dst = RootReplayBuffer(256, 90, 2086, store_opp_pi=True, store_intra=True)
            dst.load_state_dict(loaded_sd)
            self.assertEqual(dst.size, src.size)
            self.assertEqual(dst.cursor, src.cursor)
            self.assertEqual(dst.total_rows_added, src.total_rows_added)
            for f in fields:
                self.assertTrue(
                    getattr(dst, f)[:n].tobytes() == getattr(src, f)[:n].tobytes(),
                    msg=f"Bitwise mismatch in {f}",
                )

            # allow_resize=True shrink & grow
            shrunk = RootReplayBuffer(128, 90, 2086, store_opp_pi=True, store_intra=True)
            shrunk.load_state_dict(loaded_sd, allow_resize=True)
            self.assertEqual(shrunk.size, 128)
            chrono = np.arange(n, dtype=np.int64)
            keep_shrink = chrono[-128:]
            for f in fields:
                self.assertTrue(np.array_equal(getattr(shrunk, f)[:128], getattr(src, f)[keep_shrink]))

            grown = RootReplayBuffer(512, 90, 2086, store_opp_pi=True, store_intra=True)
            grown.load_state_dict(loaded_sd, allow_resize=True)
            self.assertEqual(grown.size, n)
            for f in fields:
                self.assertTrue(np.array_equal(getattr(grown, f)[:n], getattr(src, f)[:n]))

            # 3. Small-board dense fallback (n_actions=9 -> raw_zlib_v1)
            small = RootReplayBuffer(32, 9, 9, store_opp_pi=False, store_intra=False)
            small.size = 24
            small.tokens[:24] = rng.integers(0, 3, size=(24, 9), dtype=np.uint8)
            small.masks[:24] = rng.random((24, 9)) > 0.2
            small.pi_tgt[:24] = rng.uniform(0.05, 1.0, size=(24, 9)).astype(np.float32)
            small_sd = small.state_dict()
            self.assertEqual(small_sd["pi_tgt"]["__enc__"], "raw_zlib_v1")
            small_fp = td_p / "small.pt"
            torch.save(small_sd, small_fp)
            small_dst = RootReplayBuffer(32, 9, 9, store_opp_pi=False, store_intra=False)
            small_dst.load_state_dict(torch.load(small_fp, map_location="cpu", weights_only=False))
            self.assertTrue(np.array_equal(small_dst.pi_tgt[:24], small.pi_tgt[:24]))
            self.assertTrue(np.array_equal(small_dst.masks[:24], small.masks[:24]))

            # 4. Legacy dense numpy ndarray backward compatibility (normal + allow_resize=True)
            legacy_sd = {
                "size": n,
                "cursor": src.cursor,
                "maxlen": src.maxlen,
                "total_rows_added": src.total_rows_added,
                **{f: getattr(src, f)[:n].copy() for f in fields},
            }
            leg_normal = RootReplayBuffer(256, 90, 2086, store_opp_pi=True, store_intra=True)
            leg_normal.load_state_dict(legacy_sd)
            for f in fields:
                self.assertTrue(np.array_equal(getattr(leg_normal, f)[:n], getattr(src, f)[:n]))

            leg_shrink = RootReplayBuffer(100, 90, 2086, store_opp_pi=True, store_intra=True)
            leg_shrink.load_state_dict(legacy_sd, allow_resize=True)
            for f in fields:
                self.assertTrue(np.array_equal(getattr(leg_shrink, f)[:100], getattr(src, f)[chrono[-100:]]))


if __name__ == "__main__":
    unittest.main()
