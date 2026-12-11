"""Gate 0 tests for idea-0044 zero-threshold dual-50% search budget escalation."""
from __future__ import annotations

import unittest

import torch

from minimax_flow.auto_budget import (
    LongitudinalMilestone,
    check_horizontal_elasticity,
    check_longitudinal_saturation,
    evals_per_row_scale_factor,
    next_budget_on_grid,
    run_budget_probe,
)
from minimax_flow.games import GAMES
from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import _GUMBEL_SH_GRID_K16


class TestAutoBudgetGridAndScaling(unittest.TestCase):
    def test_grid_stepping_and_cap(self) -> None:
        seq: list[int] = []
        cur: int | None = 17
        while cur is not None:
            seq.append(cur)
            cur = next_budget_on_grid(cur, max_evals=257)
        self.assertEqual(tuple(seq), _GUMBEL_SH_GRID_K16)
        self.assertIsNone(next_budget_on_grid(257, max_evals=257))
        self.assertEqual(next_budget_on_grid(32, max_evals=65), 49)
        self.assertIsNone(next_budget_on_grid(65, max_evals=65))
        # Non-grid current budget snaps upward to the next grid tier.
        self.assertEqual(next_budget_on_grid(20, max_evals=257), 32)

    def test_evals_per_row_scale_factor(self) -> None:
        # At p_full = 0.25, fast_ratio = 3.0 -> 32->65 ratio is 35/68, fast 1->4 at M=129 is 132/141.
        self.assertAlmostEqual(evals_per_row_scale_factor(32, 65), 35.0 / 68.0, places=9)
        self.assertAlmostEqual(evals_per_row_scale_factor(32, 32), 1.0, places=9)
        self.assertAlmostEqual(
            evals_per_row_scale_factor(129, 129, old_evals_fast=1, new_evals_fast=4),
            132.0 / 141.0,
            places=9,
        )
        self.assertAlmostEqual(
            evals_per_row_scale_factor(129, 193, old_evals_fast=4, new_evals_fast=4),
            141.0 / 205.0,
            places=9,
        )
        with self.assertRaises(ValueError):
            evals_per_row_scale_factor(0, 32)
        with self.assertRaises(ValueError):
            evals_per_row_scale_factor(32, 65, full_search_prob=0.0)
        with self.assertRaises(ValueError):
            evals_per_row_scale_factor(129, 129, old_evals_fast=0, new_evals_fast=1)


class TestLongitudinalSaturationGate(unittest.TestCase):
    def test_live_xq_b6c512_replay(self) -> None:
        """Replay actual live XQ_b6c512 r3504..r4032 (160g/milestone) progression."""
        live_history = [
            (3504, 0.556),
            (3552, 0.544),
            (3600, 0.603),
            (3648, 0.566),
            (3696, 0.597),
            (3744, 0.588),
            (3792, 0.597),
            (3840, 0.544),
            (3888, 0.650),
            (3936, 0.572),
            (3984, 0.541),
            (4032, 0.525),
        ]
        # Climbing phase (r3600..r3888): never falsely saturated with k=2.
        climbing = [LongitudinalMilestone(r, 160, s) for r, s in live_history[:9]]
        chk_climb = check_longitudinal_saturation(climbing, consecutive_k=2)
        self.assertFalse(chk_climb.saturated)

        # Latest two milestones (r3984=54.1%, r4032=52.5%): both LCB95 <= 0.50 -> triggers.
        full = [LongitudinalMilestone(r, 160, s) for r, s in live_history]
        chk_now = check_longitudinal_saturation(full, consecutive_k=2)
        self.assertTrue(chk_now.saturated)
        self.assertEqual(chk_now.evaluated_milestones, (3984, 4032))
        self.assertTrue(all(x <= 0.50 for x in chk_now.recent_lcb95))

        # k=3 requires r3936 (57.2%, Wilson LCB95 = 0.5067 > 0.50) to also saturate -> not yet.
        chk_k3 = check_longitudinal_saturation(full, consecutive_k=3)
        self.assertFalse(chk_k3.saturated)
        self.assertEqual(chk_k3.consecutive_saturated, 2)

    def test_insufficient_milestones_never_triggers(self) -> None:
        only_one = [LongitudinalMilestone(48, 160, 0.45)]
        chk = check_longitudinal_saturation(only_one, consecutive_k=2)
        self.assertFalse(chk.saturated)
        self.assertIn("insufficient_milestones", chk.reason)

    def test_pooled_k3_blocks_slow_climb_and_triggers_plateau(self) -> None:
        # 3 consecutive milestones at 54% (160g each): individual LCB95=0.474 <= 0.50,
        # but pooled over 480g LCB95=0.5024 > 0.50 -> still improving.
        slow_climb = [LongitudinalMilestone(r, 160, 0.54) for r in (5696, 5728, 5760)]
        chk = check_longitudinal_saturation(slow_climb)
        self.assertFalse(chk.saturated)
        self.assertEqual(chk.consecutive_saturated, 3)
        self.assertGreater(chk.pooled_lcb95, 0.50)
        self.assertEqual(chk.reason, "pooled_still_improving")

        plateau = [
            LongitudinalMilestone(5088, 160, 0.51875),
            LongitudinalMilestone(5120, 160, 0.50625),
            LongitudinalMilestone(5152, 160, 0.525),
        ]
        sat = check_longitudinal_saturation(plateau)
        self.assertTrue(sat.saturated)
        self.assertLessEqual(sat.pooled_lcb95, 0.50)
        self.assertEqual(sat.reason, "saturated")


class TestHorizontalElasticityGate0(unittest.TestCase):
    def test_zero_variance_tie_and_win(self) -> None:
        # Solved / identical play: every pair splits 0.5 -> strictly blocked.
        tie = check_horizontal_elasticity([0.5] * 32, min_pairs=16)
        self.assertFalse(tie.promote)
        self.assertAlmostEqual(tie.paired_lcb95 or 0.0, 0.50, places=9)

        # Clean dominance: every pair 1.0 -> cleanly promoted.
        dom = check_horizontal_elasticity([1.0] * 16, min_pairs=16)
        self.assertTrue(dom.promote)
        self.assertAlmostEqual(dom.paired_lcb95 or 0.0, 1.0, places=9)

        # Insufficient pairs -> blocked even at 100%.
        small = check_horizontal_elasticity([1.0] * 8, min_pairs=16)
        self.assertFalse(small.promote)

    def test_untrained_blind_search_blocks_false_escalation(self) -> None:
        """Gate 0: on a non-trivial board (othello6) where 32 evals cannot reach terminal,
        a blind zero-weight network plays identically at M=32 vs M=17 and blocks escalation."""
        game = GAMES["othello6"]
        model = BoardTransformer(game, d_model=16, n_heads=2, depth=1, value_bins=3).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()

        init = game.initial_state()
        openings: list[list[int]] = []
        for a1 in game.legal_actions(init):
            s1 = game.step(init, a1)
            for a2 in game.legal_actions(s1):
                s2 = game.step(s1, a2)
                for a3 in game.legal_actions(s2):
                    openings.append([a1, a2, a3])
                    if len(openings) >= 16:
                        break
                if len(openings) >= 16:
                    break
            if len(openings) >= 16:
                break

        res = run_budget_probe(
            game,
            model,
            torch.device("cpu"),
            from_evals=17,
            to_evals=32,
            openings_by_rule=[("standard", init, openings)],
            min_pairs=16,
            max_batch=32,
            use_proof_bounds=False,
        )
        self.assertEqual(res["games"], 32)
        self.assertEqual(res["pairs"], 16)
        self.assertFalse(res["promote"])
        self.assertLessEqual(res["paired_lcb95"], 0.50 + 1e-9)

    def test_real_terminal_lookahead_triggers_promotion(self) -> None:
        """Gate 0 positive control: on othello4 from 3-ply openings (9 plies left), M=32
        genuinely reads deeper to terminal than M=17 and triggers promote=True."""
        game = GAMES["othello4"]
        model = BoardTransformer(game, d_model=16, n_heads=2, depth=1, value_bins=3).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()

        init = game.initial_state()
        openings: list[list[int]] = []
        for a1 in game.legal_actions(init):
            s1 = game.step(init, a1)
            for a2 in game.legal_actions(s1):
                s2 = game.step(s1, a2)
                for a3 in game.legal_actions(s2):
                    openings.append([a1, a2, a3])
                    if len(openings) >= 16:
                        break
                if len(openings) >= 16:
                    break
            if len(openings) >= 16:
                break

        res = run_budget_probe(
            game,
            model,
            torch.device("cpu"),
            from_evals=17,
            to_evals=32,
            openings_by_rule=[("standard", init, openings)],
            min_pairs=16,
            max_batch=32,
            use_proof_bounds=False,
        )
        self.assertEqual(res["pairs"], 16)
        self.assertTrue(res["promote"])
        self.assertGreater(res["paired_lcb95"], 0.50)

    def test_solved_othello4_with_proof_bounds_blocks_false_escalation(self) -> None:
        """Gate 0: on a tiny solved game (othello4 from 6-ply endgame openings with proof bounds),
        M=17 already solves to terminal; M=32 vs M=17 yields 50% and blocks escalation."""
        torch.manual_seed(29)
        game = GAMES["othello4"]
        model = BoardTransformer(game, d_model=32, n_heads=2, depth=2, value_bins=3).eval()
        init = game.initial_state()

        # Collect 16 distinct 6-ply states (only <=6 plies left on 4x4 board -> M=17 already solves).
        openings: list[list[int]] = []
        stack: list[tuple[object, list[int]]] = [(init, [])]
        seen: set[tuple[int, ...]] = set()
        while stack and len(openings) < 16:
            st, path = stack.pop()
            if len(path) == 6:
                if game.terminal_value(st) is None:
                    key = tuple(path)
                    if key not in seen:
                        seen.add(key)
                        openings.append(path)
                continue
            for a in game.legal_actions(st):
                ns = game.step(st, a)
                if game.terminal_value(ns) is None:
                    stack.append((ns, path + [a]))

        self.assertEqual(len(openings), 16)
        progress_events: list[tuple[int, int, int]] = []
        res = run_budget_probe(
            game,
            model,
            torch.device("cpu"),
            from_evals=17,
            to_evals=32,
            openings_by_rule=[("standard", init, openings)],
            min_pairs=16,
            max_batch=32,
            max_considered_actions=8,
            use_proof_bounds=True,
            on_batch_done=lambda done, total, nn_evals: progress_events.append((done, total, nn_evals)),
        )
        with self.assertRaises(ValueError):
            run_budget_probe(
                game,
                model,
                torch.device("cpu"),
                from_evals=17,
                to_evals=32,
                openings_by_rule=[("standard", init, openings)],
                max_considered_actions=1,
            )
        self.assertEqual(res["pairs"], 16)
        self.assertFalse(res["promote"])
        self.assertLessEqual(res["paired_lcb95"], 0.50 + 1e-9)
        self.assertGreater(res["nn_evals"], 0)
        self.assertTrue(progress_events)
        self.assertEqual(progress_events[-1][0], 32)
        self.assertEqual(progress_events[-1][1], 32)
        self.assertEqual(progress_events[-1][2], res["nn_evals"])


if __name__ == "__main__":
    unittest.main()
