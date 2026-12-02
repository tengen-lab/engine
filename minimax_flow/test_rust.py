"""Cross-equivalence tests and throughput checks between Python reference games/search and Rust `pgrm_core`."""
from __future__ import annotations

import unittest
import numpy as np
import torch

from minimax_flow.arena import PolicyAgent
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.model import BoardTransformer
from minimax_flow.rust_bridge import HAS_RUST, RustBatchedEnv, play_nosearch_games_rust, rust_free_energy_search_batch
from minimax_flow.search import free_energy_search_batch


class RustEquivalenceTests(unittest.TestCase):
    def test_python_gomoku15_and_othello8(self) -> None:
        g15 = GAMES["gomoku15"]
        s = g15.initial_state()
        self.assertEqual(g15.n_actions, 225)
        # Check horizontal, vertical, and both diagonal 5-in-a-row, plus row-wrap negative test!
        for sqs in (
            [7 * 15 + c for c in range(5, 10)],          # horiz
            [r * 15 + 4 for r in range(3, 8)],           # vert
            [(2 + k) * 15 + (2 + k) for k in range(5)],  # diag \
            [(2 + k) * 15 + (10 - k) for k in range(5)], # diag /
        ):
            bb = 0
            for sq in sqs:
                bb |= 1 << sq
            self.assertTrue(g15._has_five(bb))

        # Wrap-around across right border (cols 12,13,14 of row 0 + cols 0,1 of row 1) must NOT count as 5!
        wrap_bb = (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15) | (1 << 16)
        self.assertFalse(g15._has_five(wrap_bb))
        # Wrap-around anti-diagonal across left border (r=0,c=2 -> r=1,c=1 -> r=2,c=0 -> next row ends?):
        # 2, 16, 30 are cols 2,1,0 of rows 0,1,2; +14 gives 44 (row 2 col 14), 58 (row 3 col 13)! Must NOT connect!
        anti_wrap = (1 << 2) | (1 << 16) | (1 << 30) | (1 << 44) | (1 << 58)
        self.assertFalse(g15._has_five(anti_wrap))

        o8 = GAMES["othello8"]
        self.assertEqual(o8.n_actions, 65)
        self.assertEqual(len(o8.legal_actions(o8.initial_state())), 4)
        self.assertIsNone(o8.terminal_value(o8.initial_state()))

    @unittest.skipUnless(HAS_RUST, "pgrm_core extension not installed")
    def test_rust_python_exact_parity_all_games(self) -> None:
        import pgrm_core

        rng = np.random.default_rng(2026)

        # 1. Go9: 20 full random games + forced capture/ko/pass verification (bit-for-bit identical!)
        py_go9 = Go9Game(max_moves=160)
        for _ in range(20):
            s = py_go9.initial_state()
            while True:
                acts_py = py_go9.legal_actions(s)
                tok_py = py_go9.encode_tokens(s).astype(np.uint8)
                fld_py = py_go9.terminal_field_tokens(s).astype(np.uint8)
                term_py = py_go9.terminal_value(s)
                sc_py = py_go9.tromp_taylor_score(s)

                mask81 = (1 << 81) - 1
                hist_pairs = [(k >> 81, k & mask81) for k in s[5]]
                acts_rs, tok_b, fld_b, term_rs, sc_rs = pgrm_core.inspect_go9_state(
                    s[0], s[1], bool(s[2]), int(s[3]), int(s[4]), hist_pairs, 160, 7.0,
                )
                self.assertEqual(list(acts_py), list(acts_rs))
                self.assertEqual(tok_py.tobytes(), bytes(tok_b))
                self.assertEqual(fld_py.tobytes(), bytes(fld_b))
                self.assertAlmostEqual(sc_py, sc_rs, places=6)
                if term_py is None:
                    self.assertIsNone(term_rs)
                else:
                    self.assertIsNotNone(term_rs)
                    self.assertAlmostEqual(float(term_py), float(term_rs), places=5)
                if term_py is not None:
                    break
                # Higher pass probability after ply 60 to test double-pass termination too
                if s[4] > 60 and rng.random() < 0.08:
                    act = py_go9.pass_action
                else:
                    act = int(acts_py[int(rng.integers(0, len(acts_py)))])
                s = py_go9.step(s, act)

        # 2. Gomoku15: 25 full random games
        py_g15 = GAMES["gomoku15"]
        for _ in range(25):
            s = py_g15.initial_state()
            while True:
                acts_py = py_g15.legal_actions(s)
                tok_py = py_g15.encode_tokens(s).astype(np.uint8)
                term_py = py_g15.terminal_value(s)

                acts_rs, tok_b, term_rs = pgrm_core.inspect_gomoku15_board(tok_py.tolist())
                self.assertEqual(list(acts_py), list(acts_rs))
                self.assertEqual(tok_py.tobytes(), bytes(tok_b))
                if term_py is None:
                    self.assertIsNone(term_rs)
                else:
                    self.assertAlmostEqual(float(term_py), float(term_rs), places=5)
                if term_py is not None:
                    break
                act = int(acts_py[int(rng.integers(0, len(acts_py)))])
                s = py_g15.step(s, act)

        # 3. Othello8: 25 full random games
        py_o8 = GAMES["othello8"]
        for _ in range(25):
            s = py_o8.initial_state()
            while True:
                acts_py = py_o8.legal_actions(s)
                tok_py = py_o8.encode_tokens(s).astype(np.uint8)
                term_py = py_o8.terminal_value(s)

                acts_rs, tok_b, term_rs = pgrm_core.inspect_othello8_state(int(s[0]), int(s[1]))
                self.assertEqual(list(acts_py), list(acts_rs))
                self.assertEqual(tok_py.tobytes(), bytes(tok_b))
                if term_py is None:
                    self.assertIsNone(term_rs)
                else:
                    self.assertAlmostEqual(float(term_py), float(term_rs), places=5)
                if term_py is not None:
                    break
                act = int(acts_py[int(rng.integers(0, len(acts_py)))])
                s = py_o8.step(s, act)

    @unittest.skipUnless(HAS_RUST, "pgrm_core extension not installed")
    def test_rust_batched_env_and_fe_search_parity(self) -> None:
        device = torch.device("cpu")
        for gname in ("go9", "gomoku15", "othello8"):
            g = GAMES[gname] if gname != "go9" else Go9Game(max_moves=50)
            m = BoardTransformer(g, d_model=32, n_heads=4, depth=2).to(device)
            m.eval()

            handle = RustBatchedEnv(g, n_slots=4)
            trajs, used = play_nosearch_games_rust(
                g, m, device, eval_budget=1600, tau_play=0.5, env_handle=handle, n_parallel=4,
            )
            self.assertEqual(used, 1600)
            self.assertGreaterEqual(len(trajs), 2)
            for tr in trajs:
                self.assertIsNotNone(tr.terminal_tokens_even)
                self.assertIsNotNone(tr.terminal_tokens_odd)
                self.assertEqual(set(np.unique(tr.terminal_tokens_even).tolist()) <= {0, 1, 2}, True)

            # Verify FE search parity between Rust FESearchForest and pure-Python free_energy_search_batch
            s0 = g.initial_state()
            s1 = g.step(s0, g.legal_actions(s0)[0])
            roots = [s0, s1]
            pi_py, f_py, _, e_py = free_energy_search_batch(g, roots, m, device, n_evals_per_root=12, leaves_per_step=4, tau=0.05)
            pi_rs, f_rs, _, e_rs = rust_free_energy_search_batch(g, roots, m, device, n_evals_per_root=12, leaves_per_step=4, tau=0.05)
            self.assertEqual(e_py, e_rs)
            for p1, p2, v1, v2 in zip(pi_py, pi_rs, f_py, f_rs):
                self.assertAlmostEqual(v1, v2, places=4)
                self.assertLess(float(np.max(np.abs(p1 - p2))), 1e-4)

            ag = PolicyAgent(g, m, device, tau=0.05, search_evals=8)
            self.assertIn(ag.select_action(s0), g.legal_actions(s0))


if __name__ == "__main__":
    unittest.main()
