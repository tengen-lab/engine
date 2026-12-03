"""Verification suite for Chinese Xiangqi Rust engine, 39 repetition fixtures, and unified training pipeline."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import minimax_flow.games  # noqa: F401
from minimax_flow.games import GAMES  # noqa: E402
from minimax_flow.idea30_kit import build_idea30_model  # noqa: E402
from minimax_flow.pb_bvw import GumbelSearchAgent, train_gumbel_az  # noqa: E402
from minimax_flow.symmetry import maybe_game_symmetry  # noqa: E402
from minimax_flow.xiangqi_external import PikafishUCIPlayer, play_paired_pikafish_openings  # noqa: E402
from run_xiangqi_scale import XQ_SPECS, _default_pikafish_bin, build_xq_cfg  # noqa: E402


class TestXiangqiPikafish(unittest.TestCase):
    def test_perft_matches_pikafish_binary(self) -> None:
        g = GAMES["xiangqi"]
        s0 = g.initial_state()
        self.assertEqual([g.perft(s0, d) for d in (1, 2, 3, 4)], [44, 1920, 79666, 3290240])

        tactical_fens = [
            "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
            "r1ba1a3/4kn3/2n1b4/pNp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2BAKAB2 w - - 0 1",
            "1cbak4/9/n2a5/2p1p3p/5cp2/2n2N3/6PCP/3AB4/2C6/3A1K1N1 w - - 0 1",
            "2bak4/9/3a5/p2Np3p/3n1P3/3pc3P/P4r1c1/B2CC2R1/4A4/3AK1B2 b - - 0 1",
            "1r1akabr1/1c7/2n1b1n2/p1p1p3p/6p2/PN3R3/1cP1P1P1P/2C1C1N2/1R7/2BAKAB2 b - - 0 1",
            "2b1ka2r/3na2c1/4b3n/8R/8C/4C1P2/P1P1P3P/4B1N2/1r2A4/2BAK4 w - - 0 1",
        ]
        pf_bin = Path(_default_pikafish_bin())
        if pf_bin.exists():
            with PikafishUCIPlayer(binary_path=pf_bin, nodes=100, threads=1) as pf:
                for fen in tactical_fens:
                    st = g.from_fen(fen)
                    for d in (1, 2, 3):
                        rust_n = g.perft(st, d)
                        pf_n = pf.perft(d, fen=fen)
                        self.assertEqual(rust_n, pf_n, f"Perft mismatch depth={d} fen={fen}: {rust_n} vs {pf_n}")

    def test_all_39_repetition_cases(self) -> None:
        cases_fp = REPO / "data" / "xiangqi_repetition_cases.json"
        payload = json.loads(cases_fp.read_text(encoding="utf-8"))
        cases = payload["cases"]
        self.assertEqual(len(cases), 39)

        g = GAMES["xiangqi"]
        for c in cases:
            st = g.from_fen(c["fen"])
            for idx, uci in enumerate(c["moves"]):
                tv_before = g.terminal_value(st)
                self.assertIsNone(tv_before, f"{c['id']} terminated early at ply {idx}")
                act = g.uci_to_action(st, uci)
                self.assertIn(act, g.legal_actions(st), f"{c['id']} illegal move {uci} at ply {idx}")
                st = g.step(st, act)
            tv_final = g.terminal_value(st)
            self.assertIsNotNone(tv_final, f"{c['id']} did not terminate on 3rd repetition!")
            stm, _, _, _, _, _ = g.state_info(st)  # 0=WHITE(Red), 1=BLACK
            exp = c["expected_result"]
            if exp == "draw":
                expected_val = 0.0
            elif exp == "red_loses":
                expected_val = -1.0 if stm == 0 else 1.0
            elif exp == "black_loses":
                expected_val = -1.0 if stm == 1 else 1.0
            else:
                raise AssertionError(f"Unknown expected_result {exp}")
            self.assertEqual(
                float(tv_final),
                expected_val,
                f"{c['id']} expected={exp} (stm={stm} -> {expected_val}), got {tv_final}",
            )

    def test_synthetic_rule60_check10_insufficient_and_pins(self) -> None:
        g = GAMES["xiangqi"]
        # 1. rule60 == 119 -> quiet move gives rule60 == 120 -> draw
        s_r60 = g.from_fen("3k5/9/9/9/9/5R3/9/9/9/4K4 w - - 119 1")
        s_end = g.step(s_r60, g.uci_to_action(s_r60, "f4g4"))
        self.assertEqual(g.state_info(s_end)[1], 120)
        self.assertEqual(g.terminal_value(s_end), 0.0)

        # 2. insufficient_material: K vs K -> direct draw; KC vs K -> direct draw; R present -> None
        self.assertEqual(g.terminal_value(g.from_fen("3k5/9/9/9/9/9/9/9/9/4K4 w - - 0 1")), 0.0)
        self.assertEqual(g.terminal_value(g.from_fen("4k4/9/9/9/9/9/9/9/4C4/4K4 w - - 0 1")), 0.0)
        self.assertEqual(g.terminal_value(g.from_fen("4k4/4a4/9/9/9/9/9/9/9/4K1C2 w - - 0 1")), 0.0)
        self.assertIsNone(g.terminal_value(g.from_fen("4k4/9/9/9/9/9/9/9/2R6/3K5 w - - 0 1")))

        # 3. Flying general illegal move: Red P between K and k cannot move sideways off shared file
        s_pin = g.from_fen("4k4/9/9/9/4P4/9/9/9/9/4K4 w - - 0 1")
        acts_pin = set(g.legal_actions(s_pin))
        self.assertNotIn(g.uci_to_action(s_pin, "e5f5"), acts_pin)
        self.assertIn(g.uci_to_action(s_pin, "e5e6"), acts_pin)

        # 4. check10 > 10 clamping: non-capture checks 1..10 increment rule60 normally; 11th+ check does NOT increment rule60
        s_chk = g.from_fen("4k4/9/9/9/9/9/R8/1R7/9/5K3 w - - 0 1")
        stack = [(s_chk, 0, [])]
        found_seq = None
        seen_keys = set()
        while stack and len(seen_keys) < 5000:
            st_n, n_chk, hist_st = stack.pop()
            if n_chk == 11:
                found_seq = hist_st
                break
            for a_w in g.legal_actions(st_n):
                s_after_w = g.step(st_n, a_w)
                if g.terminal_value(s_after_w) is not None:
                    continue
                w_info = g.state_info(s_after_w)
                if not w_info[5] or w_info[2] != n_chk + 1:
                    continue
                if n_chk + 1 == 11:
                    found_seq = hist_st + [(st_n, s_after_w)]
                    break
                for a_b in g.legal_actions(s_after_w):
                    s_after_b = g.step(s_after_w, a_b)
                    if g.terminal_value(s_after_b) is not None:
                        continue
                    if g.state_info(s_after_b)[2] != n_chk + 1:  # avoid Rook capture resetting check10
                        continue
                    k_b = (g.encode_tokens(s_after_b).tobytes(), n_chk + 1)
                    if k_b not in seen_keys:
                        seen_keys.add(k_b)
                        stack.append((s_after_b, n_chk + 1, hist_st + [(st_n, s_after_w)]))
                        break
                if found_seq is not None:
                    break
        self.assertIsNotNone(found_seq)
        # Before check 11: check10[0] == 10 and rule60 == 20 (10 checks + 10 escapes); on check 11: rule60 remains 20!
        s_before_11, s_after_11 = found_seq[-1]
        info_pre = g.state_info(s_before_11)
        info_11 = g.state_info(s_after_11)
        self.assertEqual(info_pre[2], 10)
        self.assertEqual(info_11[2], 11)
        self.assertEqual(info_11[1], info_pre[1])  # rule60 NOT incremented on 11th check!

        # 5. Double cannon screen: moving non-pinned Rook leaves 2 screens (Black p e6, Red P e3) -> LEGAL!
        s_dbl = g.from_fen("4c4/3k5/9/4p4/9/4R4/4P4/9/9/4K4 w - - 0 1")
        self.assertIn(g.uci_to_action(s_dbl, "e4f4"), set(g.legal_actions(s_dbl)))

    def test_symmetry_flip_tokens_and_pipeline_smoke(self) -> None:
        g = GAMES["xiangqi"]
        sym = maybe_game_symmetry(g)
        self.assertIsNotNone(sym)
        assert sym is not None and sym.n_elems == 2

        spec = dict(XQ_SPECS["XQ_b3c320"], d_model=64, d_inner_override=32, n_heads=2, n_heads_override=2, ffn_hidden_override=64)
        dev = torch.device("cpu")
        m = build_idea30_model(g, spec, pass_token_mode="legacy", value_bins=3).to(dev).eval()

        # Non-symmetric state after "h2e2", "h9g7"
        st = g.initial_state()
        for mv in ("h2e2", "h9g7"):
            st = g.step(st, g.uci_to_action(st, mv))
        tok = g.encode_tokens(st)
        msk = g.legal_mask(st)
        mir_tok = tok[sym.cell_gather[1]]
        mir_msk = msk[sym.act_gather[1]]
        with torch.no_grad():
            o1 = m(torch.from_numpy(tok).unsqueeze(0), torch.from_numpy(msk).unsqueeze(0), tau=1.0)
            o2 = m(torch.from_numpy(mir_tok).unsqueeze(0), torch.from_numpy(mir_msk).unsqueeze(0), tau=1.0)
        self.assertAlmostEqual(float(o1["v"].item()), float(o2["v"].item()), places=5)
        log_pi1 = o1["log_pi"].squeeze(0).numpy()
        log_pi2 = o2["log_pi"].squeeze(0).numpy()
        self.assertTrue(np.allclose(log_pi1[sym.act_gather[1]], log_pi2, atol=1e-4))

        # Check {0,1,2} terminal_field_tokens & 180-deg flip alignment
        s_next = g.step(st, g.uci_to_action(st, "b0c2"))
        f_even = g.terminal_field_tokens(s_next)
        self.assertTrue(set(np.unique(f_even).tolist()).issubset({0, 1, 2}))
        f_odd = g.flip_tokens(f_even)
        tok_prev = g.encode_tokens(st)
        # In st, squares where tok_prev != 0 must match flipped ownership of s_next (for untouched opponent/own pieces)
        # Specifically after b0c2 (non-capture Red move): c2 in s_next's 180-deg-flipped frame == 1 in f_odd!
        self.assertEqual(int(f_odd[2 * 9 + 2]), 1)  # c2 = r2,f2 -> index 20 was Red's knight destination (Red=1 in st!)
        self.assertEqual(int(f_odd[0 * 9 + 1]), 0)  # b0 now empty

        # 2-round train_gumbel_az + Pikafish single-position move smoke
        cfg = build_xq_cfg(spec, lr_total_rounds=4, use_grad_checkpoint=False, compile_eval=False, n_parallel_sp=8, swa_scale=2, swa_start_round=1)
        cfg.node_batch_size = 8
        cfg.td_batch_size = 8
        with tempfile.TemporaryDirectory() as td:
            res = train_gumbel_az(
                g, cfg, seed=17, rounds=2, evals_per_round=256, train_steps_per_round=1,
                device=dev, save_dir=Path(td), arm_name="xq_smoke", checkpoint_every=1,
            )
            self.assertGreater(int(res["cum_nn_evals"]), 0)

        pf_bin = Path(_default_pikafish_bin())
        if pf_bin.exists():
            ag = GumbelSearchAgent(g, m, dev, budget_evals=8, max_considered_actions=8)
            with PikafishUCIPlayer(binary_path=pf_bin, nodes=50, threads=1) as pf:
                bm, _ = pf.search_position(moves_uci=["h2e2", "h9g7"])
                self.assertIsNotNone(bm)
                act = ag.select_action(st)
                self.assertIn(act, g.legal_actions(st))



    def test_05_codex_audit_regressions(self) -> None:
        import subprocess
        import pgrm_core
        from minimax_flow.xiangqi import XiangqiGame

        g = GAMES["xiangqi"]
        # P0-01: checkmate and stalemate roots return -1.0 in Gumbel & FE (never +0.75 or 0)
        for fen in (
            "R2k5/4R4/9/9/9/9/9/9/9/5K3 b - - 0 1",
            "3k5/R8/4R4/9/9/9/9/9/9/5K3 b - - 0 1",
        ):
            st_term = g.from_fen(fen)
            self.assertEqual(g.terminal_value(st_term), -1.0)
            gf = pgrm_core.GumbelSearchForest(
                "xiangqi", [], [], [],
                np.zeros((1, 2062), dtype=np.float32).tobytes(),
                np.array([0.75], dtype=np.float32).tobytes(),
                400, 0.0, 32, 16, 50.0, 1.0, False, True, 17, False, [list(st_term)],
            )
            _, _, vmix, _ = gf.finish()
            self.assertAlmostEqual(float(vmix[0]), -1.0, places=5)
            ff = pgrm_core.FESearchForest(
                "xiangqi", [], [], [],
                np.zeros((1, 2062), dtype=np.float32).tobytes(),
                np.array([0.05], dtype=np.float32).tobytes(),
                400, 0.0, 16, 4, 0.05, 0.25, 0.03, [list(st_term)],
            )
            _, fs_fe, _ = ff.finish()
            self.assertAlmostEqual(float(fs_fe[0]), -1.0, places=5)

        # P1-01: single legal move leading to immediate draw returns exact vmix=0.0
        st_one = g.from_fen("9/3rkr3/2c1ca3/9/9/9/9/9/4A4/3KC4 w - - 119 1")
        gf1 = pgrm_core.GumbelSearchForest(
            "xiangqi", [], [], [],
            np.zeros((1, 2062), dtype=np.float32).tobytes(),
            np.array([0.75], dtype=np.float32).tobytes(),
            400, 0.0, 32, 16, 50.0, 1.0, False, True, 17, False, [list(st_one)],
        )
        while True:
            pnd = gf1.next_pending_batch()
            if pnd is None:
                break
            raise AssertionError("Single-move immediate terminal root should not expand leaves")
        best1, _, vmix1, ev1 = gf1.finish()
        self.assertEqual(int(best1[0]), 290)
        self.assertEqual(int(ev1), 1)
        self.assertAlmostEqual(float(vmix1[0]), 0.0, places=5)

        # P1-03 & P2-03: XiangqiGame(max_moves=0) does not artificially truncate at ply 400; odd-ply score_red/score_black
        seq_30 = (
            "b9c7 a0a1 b7b0 e0e1 a9b9 c0a2 h7h1 i0i1 h1a1 "
            "g0i2 b0b1 e1e0 a1i1 d0e1 i9i8 e0d0 i8d8 d0e0 b9b2 "
            "h0f1 i1i0 f1h0 b2a2 e1d0 a2e2 d0e1 e6e5 i2g0 i0g0"
        ).split()
        class _ReplayBot:
            def search_position(self, moves_uci):
                return seq_30[len(moves_uci) - 1], None
            def new_game(self):
                pass
        class _ReplayAgent:
            def __init__(self, game_obj):
                self.game = game_obj
            def select_action(self, st):
                ply = int(self.game.state_info(st)[4])
                return self.game.uci_to_action(st, seq_30[ply - 1])
        res_odd = play_paired_pikafish_openings(_ReplayAgent(XiangqiGame(400)), _ReplayBot(), g, [["h2e2"]])
        self.assertEqual(res_odd["games"], 2)
        self.assertEqual(res_odd["score_first"], 1.0)
        self.assertEqual(res_odd["score_second"], 0.0)
        self.assertEqual(res_odd["score_black"], 1.0)
        self.assertEqual(res_odd["score_red"], 0.0)

        # Verify eval_max_moves=0 continues past ply 1 even when agent game has max_moves=1
        class _FirstLegalBot:
            def new_game(self):
                pass
            def search_position(self, moves_uci):
                tmp = g.initial_state()
                for m_str in moves_uci:
                    tmp = g.step(tmp, g.uci_to_action(tmp, m_str))
                return g.action_to_uci(tmp, g.legal_actions(tmp)[0]), None
        class _StopAfter4Agent:
            def __init__(self):
                self.game = XiangqiGame(max_moves=1)
                self.calls = 0
            def select_action(self, st):
                self.calls += 1
                # Agent receives eval_game.max_moves=0 temporarily during play_paired_pikafish_openings!
                return self.game.legal_actions(st)[0]
        # Build a 2-ply legal cap test with eval_max_moves=4 vs agent default 1 -> agent still gets legal moves past ply 1
        ag_mm = _StopAfter4Agent()
        res_mm = play_paired_pikafish_openings(ag_mm, _FirstLegalBot(), g, [[]], eval_max_moves=4)
        self.assertEqual(res_mm["games"], 2)
        self.assertEqual(res_mm["mean_plies"], 4.0)
        self.assertEqual(ag_mm.game.max_moves, 1)

        # P1-04: Illegal Xiangqi action rejected at Rust boundary
        with self.assertRaises(ValueError):
            g.step(g.initial_state(), g.uci_to_action(g.initial_state(), "a0a9"))

        # P1-07: Lazy pgrm_core allows pure Python games without pgrm_core AND direct XiangqiGame import works
        sub1 = subprocess.run(
            [sys.executable, "-c", "from minimax_flow.xiangqi import XiangqiGame; print(XiangqiGame().name)"],
            cwd=str(REPO), capture_output=True, text=True, check=True,
        )
        self.assertEqual(sub1.stdout.strip(), "xiangqi")
        sub2 = subprocess.run(
            [sys.executable, "-c", "import sys; sys.modules['pgrm_core']=None; from minimax_flow.games import GAMES; print(GAMES['ttt'].name)"],
            cwd=str(REPO), capture_output=True, text=True, check=True,
        )
        self.assertEqual(sub2.stdout.strip(), "ttt")

        # P2-01: FEN rule60 range + ply reconstruction
        with self.assertRaises(ValueError):
            g.from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - -1 1")
        with self.assertRaises(ValueError):
            g.from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 120 1")
        st_f1 = g.from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/P8/2P1P1P1P/1C5C1/9/RNBAKABNR b - - 1 1")
        self.assertEqual(int(g.state_info(st_f1)[4]), 1)

        # P2-02: tampered terminal flag byte[114]=1 rejected
        bad_xq = bytearray(g.initial_state())
        bad_xq[114] = 1
        with self.assertRaises(ValueError):
            g.terminal_value(bytes(bad_xq))

        # P1-05, P2-04, P2-05, P2-07: strict eval loader & milestone / SWA / Pikafish checks
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            spec = dict(XQ_SPECS["XQ_b3c320"], d_model=64, d_inner_override=32, n_heads=2, n_heads_override=2, ffn_hidden_override=64)
            _rng_state = torch.random.get_rng_state()
            torch.manual_seed(1)
            try:
                m_save = build_idea30_model(g, spec, pass_token_mode="legacy", value_bins=3)
            finally:
                torch.random.set_rng_state(_rng_state)
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            meta_p = td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json"
            meta_p.write_text(json.dumps({
                "game": "xiangqi", "arm": "XQ_b3c320_r6b_bal_s17", "arch": spec["arch"],
                "d_model": 64, "n_heads": 2, "depth": spec["depth"], "pos_mode": spec["pos_mode"],
                "edge_dist_k": spec["edge_dist_k"], "pass_token_mode": "legacy", "value_bins": 3,
                "loop_mid_iters": spec["loop_mid_iters"], "n_outer_override": spec["n_outer_override"],
                "d_outer_override": spec["d_outer_override"], "d_inner_override": 32,
                "n_heads_override": 2, "ffn_hidden_override": 64,
                "cond_mode": spec["cond_mode"], "cond_start_layer": spec["cond_start_layer"],
                "cond_norm": spec["cond_norm"], "swa_count": 0, "cum_nn_evals": 114,
            }), encoding="utf-8")

            bad_ev = td_p / "bad_eval.json"
            bad_ev.write_text(json.dumps({"openings": [{"state_hex": g.initial_state().hex(), "moves": ["a3a4"]}]}), encoding="utf-8")
            from run_xiangqi_scale import load_xq_eval_openings
            with self.assertRaises(ValueError):
                load_xq_eval_openings(bad_ev)

            r_ms = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "1024000", "--skip-pikafish", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_ms.returncode, 0)

            r_swa = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--pikafish-weights", "swa", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_swa.returncode, 0)

            r_pf = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--pikafish-bin", str(td_p / "no_pf"), "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_pf.returncode, 0)


    def test_06_round2_audit_regressions(self) -> None:
        import hashlib
        import subprocess
        from minimax_flow.xiangqi import XiangqiGame
        from minimax_flow.xiangqi_external import play_paired_pikafish_openings

        g = XiangqiGame(0)

        # P2-3: FEN fullmove exceeding u16 ply limit returns ValueError instead of silent 65535 clamp
        s_max_w = g.from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 32768")
        self.assertEqual(int(g.state_info(s_max_w)[4]), 65534)
        s_max_b = g.from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR b - - 0 32768")
        self.assertEqual(int(g.state_info(s_max_b)[4]), 65535)
        with self.assertRaises(ValueError):
            g.from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 32769")

        # P2-1: 4004-ply live game completes past 4000 without silent draw truncation
        segments = [
            (10552818390353912124, 130), (7638582417193533984, 115), (1914334031817995396, 52),
            (4550405299414357454, 106), (9837691070450576161, 1), (11862488012881741296, 11),
            (11382601961237997651, 101), (1008350747932499703, 143), (12176045026985542315, 97),
            (7078844062081284740, 4), (1298234277136437460, 82), (12319215363966813561, 122),
            (1604536546332554094, 162), (10802193852599910126, 168), (4349832380498085879, 126),
            (6966082409987254621, 144), (11225104081549468827, 242), (13211623395559705989, 426),
            (14196079246135405407, 305), (7394868743500538958, 168), (16176087841901566362, 168),
            (18106373151493377269, 192), (14293502507998587007, 186), (8869843461843393706, 221),
            (8086355953913645636, 170), (6179430245814727094, 281), (16797723287660209775, 77),
        ]
        state = g.initial_state()
        moves = []
        for seed, length in segments:
            for _ in range(length):
                keys = {state[i : i + 8] for i in range(121, len(state), 11)}
                best_score = -100_000
                chosen = ""
                successor = state
                for action in g.legal_actions(state):
                    child = g.step(state, action)
                    if g.terminal_value(child) is not None:
                        continue
                    seed = (seed * 6364136223846793005 + 1442695040888963407) % (1 << 64)
                    score = (seed >> 32) % 1000
                    mv = g.action_to_uci(state, action)
                    target = 9 * int(mv[3]) + ord(mv[2]) - ord("a")
                    piece = state[4 + target] & 7
                    if piece:
                        score += 50_000 if g.state_info(state)[1] >= 113 else -50_000
                        score -= {1: 1400, 3: 700, 5: 700}.get(piece, 0)
                    score += 1350 * child[97] - 850 * (child[106:114] in keys)
                    if score > best_score:
                        best_score, chosen, successor = score, mv, child
                moves.append(chosen)
                state = successor
        self.assertEqual(hashlib.sha256(" ".join(moves).encode()).hexdigest(), "231eaca6ea06d209dc66b1fa53dd49daf44f8b94c5ec4c00864e5a9044ca9826")
        line = moves + "e2e1 f0g0 e1e0 a1c2".split()
        st_4003 = state
        for mv in line[4000:-1]:
            st_4003 = g.step(st_4003, g.uci_to_action(st_4003, mv))
        st_4004 = g.step(st_4003, g.uci_to_action(st_4003, line[-1]))
        self.assertEqual(g.terminal_value(st_4004), -1.0)

        class _ReplayAgent:
            game = XiangqiGame(400)
            def select_action(self, s):
                return self.game.uci_to_action(s, line[self.game.state_info(s)[4]])
        class _ReplayPlayer:
            def new_game(self):
                pass
            def search_position(self, moves_uci):
                return line[len(moves_uci)], None

        r_full = play_paired_pikafish_openings(_ReplayAgent(), _ReplayPlayer(), g, [[]])
        self.assertEqual((r_full["wins"], r_full["draws"], r_full["losses"]), (1, 0, 1))
        self.assertEqual(r_full["mean_plies"], 4004.0)
        self.assertEqual(r_full["opening_scores"], [0.5])
        r_full2 = play_paired_pikafish_openings(_ReplayAgent(), _ReplayPlayer(), g, [[], []])
        self.assertEqual(r_full2["opening_scores"], [0.5, 0.5])
        self.assertEqual(r_full2["paired_se"], 0.0)
        self.assertEqual(r_full2["paired_lcb95"], 0.5)

        # P1 & P2-2: run_eval uses XiangqiGame(0) for anchor_1m H2H and validates non-empty budgets/pairs
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            spec = dict(XQ_SPECS["XQ_b3c320"], d_model=64, d_inner_override=32, n_heads=2, n_heads_override=2, ffn_hidden_override=64)
            m_save = build_idea30_model(g, spec, pass_token_mode="legacy", value_bins=3)
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e1024000.pt")
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt")
            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json").write_text(json.dumps({
                "game": "xiangqi", "arm": "XQ_b3c320_r6b_bal_s17", "arch": spec["arch"],
                "d_model": 64, "n_heads": 2, "depth": spec["depth"], "pos_mode": spec["pos_mode"],
                "edge_dist_k": spec["edge_dist_k"], "pass_token_mode": "legacy", "value_bins": 3,
                "loop_mid_iters": spec["loop_mid_iters"], "n_outer_override": spec["n_outer_override"],
                "d_outer_override": spec["d_outer_override"], "d_inner_override": 32,
                "n_heads_override": 2, "ffn_hidden_override": 64,
                "cond_mode": spec["cond_mode"], "cond_start_layer": spec["cond_start_layer"],
                "cond_norm": spec["cond_norm"], "swa_count": 0, "cum_nn_evals": 2048000,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}},
            }), encoding="utf-8")

            op_4003 = td_p / "op_4003.json"
            op_4003.write_text(json.dumps({"openings": [{"state_hex": st_4003.hex(), "moves": line[:4003]}]}), encoding="utf-8")
            out_h2h = td_p / "out_h2h.json"
            r_h2h = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "2048000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_h2h)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertIn("W1-D0-L1", r_h2h.stdout)
            res_h2h = json.loads(out_h2h.read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(res_h2h["h2h_summary"]["cand_raw"]["vs_anchor_1m_m64"]), 0.5, places=5)
            from minimax_flow.idea30_kit import Idea30Arena
            arena0 = Idea30Arena(XiangqiGame(0), {"c": (m_save, None), "a": (m_save, None)}, torch.device("cpu"))
            _, rec_ply4003, _ = arena0.play_cached("c", 16, "a", 16, [st_4003], opening_seed=9301, max_considered_actions=16)
            self.assertEqual((rec_ply4003["wins_a"], rec_ply4003["draws"], rec_ply4003["losses_a"]), (1, 0, 1))

            pf_bin = _default_pikafish_bin()
            r_empty_b = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "2048000", "--eval-openings-file", str(op_4003),
                 "--pikafish-bin", str(pf_bin), "--pikafish-pairs", "1",
                 "--pikafish-nodes-m64", "", "--pikafish-nodes-m256", "", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_empty_b.returncode, 0)

            r_too_many = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "2048000", "--eval-openings-file", str(op_4003),
                 "--pikafish-bin", str(pf_bin), "--pikafish-pairs", "2",
                 "--pikafish-nodes-m64", "10", "--pikafish-nodes-m256", "", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_too_many.returncode, 0)

            # R3-P1 & R3-P2-1: completed checkpoint-every=0 run with missed milestone fails fast without overwriting old weights
            tr_dir = td_p / "xq_ms_guard"
            tr_ops = td_p / "xq_tr_ops.json"
            s_op = g.step(g.initial_state(), g.uci_to_action(g.initial_state(), "h2e2"))
            s_op = g.step(s_op, g.uci_to_action(s_op, "h9g7"))
            tr_ops.write_text(json.dumps({"openings": [{"state_hex": s_op.hex(), "moves": ["h2e2", "h9g7"], "plies": 2}]}), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "train", "--device", "cpu", "--seed", "17", "--arm", "XQ_b3c320",
                 "--save-dir", str(tr_dir), "--rounds", "1", "--lr-total-rounds", "1",
                 "--evals-per-round", "16", "--n-parallel-sp", "2", "--n-evals-full", "2", "--train-steps", "1",
                 "--compile-eval", "off", "--compile-train", "off", "--eval-every", "1", "--checkpoint-every", "0",
                 "--train-openings-file", str(tr_ops), "--milestones", "8"],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            e8_fp = tr_dir / "xiangqi_XQ_b3c320_r6b_bal_s17_e8.pt"
            self.assertTrue(e8_fp.exists())
            e8_bytes = e8_fp.read_bytes()
            r_xq_retro = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "train", "--device", "cpu", "--seed", "17", "--arm", "XQ_b3c320",
                 "--save-dir", str(tr_dir), "--rounds", "1", "--lr-total-rounds", "1",
                 "--evals-per-round", "16", "--n-parallel-sp", "2", "--n-evals-full", "2", "--train-steps", "1",
                 "--compile-eval", "off", "--compile-train", "off", "--eval-every", "1", "--checkpoint-every", "0",
                 "--train-openings-file", str(tr_ops), "--milestones", "4"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_xq_retro.returncode, 0)
            self.assertEqual(e8_fp.read_bytes(), e8_bytes)

            e8_fp.unlink()
            r_xq_missing = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "train", "--device", "cpu", "--seed", "17", "--arm", "XQ_b3c320",
                 "--save-dir", str(tr_dir), "--rounds", "1", "--lr-total-rounds", "1",
                 "--evals-per-round", "16", "--n-parallel-sp", "2", "--n-evals-full", "2", "--train-steps", "1",
                 "--compile-eval", "off", "--compile-train", "off", "--eval-every", "1", "--checkpoint-every", "0",
                 "--train-openings-file", str(tr_ops), "--milestones", "8"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertEqual(r_xq_missing.returncode, 0)
            self.assertIn("skipping completed", r_xq_missing.stdout)

            # 3-milestone stepping-stone ladder (e1024000 -> e2048000 -> e4096000) auto-discovery & backfill
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt")
            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json").write_text(json.dumps({
                "game": "xiangqi", "arm": "XQ_b3c320_r6b_bal_s17", "arch": spec["arch"],
                "d_model": 64, "n_heads": 2, "depth": spec["depth"], "pos_mode": spec["pos_mode"],
                "edge_dist_k": spec["edge_dist_k"], "pass_token_mode": "legacy", "value_bins": 3,
                "loop_mid_iters": spec["loop_mid_iters"], "n_outer_override": spec["n_outer_override"],
                "d_outer_override": spec["d_outer_override"], "d_inner_override": 32,
                "n_heads_override": 2, "ffn_hidden_override": 64,
                "cond_mode": spec["cond_mode"], "cond_start_layer": spec["cond_start_layer"],
                "cond_norm": spec["cond_norm"], "swa_count": 0, "cum_nn_evals": 4096000,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}},
            }), encoding="utf-8")
            out_4m = td_p / "out_4m.json"
            r_4m = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_4m)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertIn("Bradley-Terry Elo", r_4m.stdout)
            d4m = json.loads(out_4m.read_text(encoding="utf-8"))
            self.assertIn("vs_e2048000_m64", d4m["h2h_summary"]["cand_raw"])
            self.assertIn("vs_anchor_1m_m64", d4m["h2h_summary"]["cand_raw"])
            self.assertEqual(set(d4m["ladder"]["ratings"].keys()), {"e1024000", "e2048000", "e4096000"})
            self.assertEqual(d4m["ladder"]["ratings"]["e1024000"]["elo_se"], 0.0)
            self.assertGreater(d4m["ladder"]["ratings"]["e4096000"]["elo_se"], 0.0)

            from minimax_flow.idea30_kit import fit_bradley_terry_elo
            chain16 = [{"player_a": f"e{i+1}", "player_b": f"e{i}", "wins_a": 71, "draws": 0, "losses_a": 29} for i in range(1, 16)]
            bt0 = fit_bradley_terry_elo(chain16, anchor_player="e1", anchor_elo=1000.0)
            bt1 = fit_bradley_terry_elo(chain16 + [{"player_a": "e16", "player_b": "e1", "wins_a": 100, "draws": 0, "losses_a": 0}], anchor_player="e1", anchor_elo=1000.0)
            self.assertGreaterEqual(bt1["e16"]["elo"], bt0["e16"]["elo"])

            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            out_0m = td_p / "out_0m.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_0m)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d0m = json.loads(out_0m.read_text(encoding="utf-8"))
            self.assertEqual(d0m["eff_milestone"], 4096000)
            self.assertIn("e4096000", d0m["ladder"]["ratings"])

            # Overshoot cum_nn_evals (4098049 > 4096000) with identical weights deduplicates to 4096000
            xq_lad_fp = td_p / "ladder_XQ_b3c320_r6b_bal_s17.json"
            xq_lad_before = xq_lad_fp.read_text(encoding="utf-8")
            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json").write_text(json.dumps({
                "game": "xiangqi", "arm": "XQ_b3c320_r6b_bal_s17", "arch": spec["arch"],
                "d_model": 64, "n_heads": 2, "depth": spec["depth"], "pos_mode": spec["pos_mode"],
                "edge_dist_k": spec["edge_dist_k"], "pass_token_mode": "legacy", "value_bins": 3,
                "loop_mid_iters": spec["loop_mid_iters"], "n_outer_override": spec["n_outer_override"],
                "d_outer_override": spec["d_outer_override"], "d_inner_override": 32,
                "n_heads_override": 2, "ffn_hidden_override": 64,
                "cond_mode": spec["cond_mode"], "cond_start_layer": spec["cond_start_layer"],
                "cond_norm": spec["cond_norm"], "swa_count": 0, "cum_nn_evals": 4098049,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}},
            }), encoding="utf-8")
            out_0m_ov = td_p / "out_0m_ov.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_0m_ov)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d0m_ov = json.loads(out_0m_ov.read_text(encoding="utf-8"))
            self.assertEqual(d0m_ov["eff_milestone"], 4096000)
            self.assertNotIn("vs_e4096000_m64", d0m_ov["h2h_summary"]["cand_raw"])
            self.assertEqual(xq_lad_fp.read_text(encoding="utf-8"), xq_lad_before)

            # Distinct final weights with --milestone 0 evaluate e4098049 without mutating ladder json on disk
            with torch.no_grad():
                for prm in m_save.parameters():
                    prm.add_(0.01)
                    break
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            out_0m_dist = td_p / "out_0m_dist.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_0m_dist)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d0m_dist = json.loads(out_0m_dist.read_text(encoding="utf-8"))
            self.assertEqual(d0m_dist["eff_milestone"], 4098049)
            self.assertIn("e4098049", d0m_dist["ladder"]["ratings"])
            self.assertEqual(xq_lad_fp.read_text(encoding="utf-8"), xq_lad_before)

            # Codex Round-1 regressions:
            # 1) Unrecorded milestone e120.pt rejected by --milestone 120 and ignored by ladder discovery
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e120.pt")
            r_unrec = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "120", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_120.json")],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_unrec.returncode, 0)

            # 2) _canon_state_z2 catches b2e2 b7e7 vs b2c2 b7c7 c2e2 c7e7 transposition
            from scripts.gen_xiangqi_balanced_openings import _canon_state_z2
            s_2p = g.step(g.step(g.initial_state(), g.uci_to_action(g.initial_state(), "b2e2")),
                          g.uci_to_action(g.step(g.initial_state(), g.uci_to_action(g.initial_state(), "b2e2")), "b7e7"))
            s_4p = g.initial_state()
            for mv in ("b2c2", "b7c7", "c2e2", "c7e7"):
                s_4p = g.step(s_4p, g.uci_to_action(s_4p, mv))
            self.assertEqual(_canon_state_z2(g, s_2p), _canon_state_z2(g, s_4p))

            # 3) opening_wdl_a exact draw count check via play_paired_match
            from minimax_flow.arena import play_paired_match
            class _DrawAgent:
                def select_action(self, s):
                    return g.uci_to_action(s, line[g.state_info(s)[4]])
            pm_draw = play_paired_match(XiangqiGame(400), _DrawAgent(), _DrawAgent(), [st_4003], batched=False)
            self.assertEqual(pm_draw["opening_scores_a"], [0.5])
            self.assertEqual(pm_draw["opening_wdl_a"], [(0, 2, 0)])
            pm_wl = play_paired_match(XiangqiGame(0), _DrawAgent(), _DrawAgent(), [st_4003], batched=False)
            self.assertEqual(pm_wl["opening_scores_a"], [0.5])
            self.assertEqual(pm_wl["opening_wdl_a"], [(1, 0, 1)])

            # Codex Round-2 regressions (P1-A..E & P2-A..E):
            from minimax_flow.idea30_kit import paired_stats_full, paths_refer_to_same_target, update_milestone_ladder_file
            ps_out = paired_stats_full([0.0] * 15 + [1.0])
            self.assertLessEqual(float(ps_out["paired_lcb95_conservative"]), 0.0031875)
            ps16 = paired_stats_full([1.0] * 16)
            self.assertLess(float(ps16["paired_lcb95_conservative"]), 0.70)

            xq_meta_fp = td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json"
            xq_meta_4m = {
                "game": "xiangqi", "arm": "XQ_b3c320_r6b_bal_s17", "arch": spec["arch"],
                "d_model": 64, "n_heads": 2, "depth": spec["depth"], "pos_mode": spec["pos_mode"],
                "edge_dist_k": spec["edge_dist_k"], "pass_token_mode": "legacy", "value_bins": 3,
                "loop_mid_iters": spec["loop_mid_iters"], "n_outer_override": spec["n_outer_override"],
                "d_outer_override": spec["d_outer_override"], "d_inner_override": 32,
                "n_heads_override": 2, "ffn_hidden_override": 64,
                "cond_mode": spec["cond_mode"], "cond_start_layer": spec["cond_start_layer"],
                "cond_norm": spec["cond_norm"], "swa_count": 0, "cum_nn_evals": 4096000,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}},
            }
            xq_meta_fp.write_text(json.dumps(xq_meta_4m), encoding="utf-8")

            # P2-B: --pikafish-weights swa with swa_count=0 refuses BEFORE creating ladder_fp
            xq_lad_fp.unlink()
            self.assertNotEqual(subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--pikafish-weights", "swa", "--skip-pikafish", "--device", "cpu",
                 "--out-file", str(td_p / "out_p2b.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)
            self.assertFalse(xq_lad_fp.exists())

            # P2-E: --milestone -1 rejected
            self.assertNotEqual(subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "-1", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_neg.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)

            # P1-C(1): Empty milestone_records={} and cum_nn_evals=0 both reject unrecorded e120
            xq_meta_fp.write_text(json.dumps({**xq_meta_4m, "milestone_records": {}}), encoding="utf-8")
            self.assertNotEqual(subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "120", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_emp.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)
            xq_meta_nomr = {k: v for k, v in xq_meta_4m.items() if k != "milestone_records"}
            xq_meta_nomr["cum_nn_evals"] = 0
            xq_meta_fp.write_text(json.dumps(xq_meta_nomr), encoding="utf-8")
            self.assertNotEqual(subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "120", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_c0.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)
            xq_meta_fp.write_text(json.dumps(xq_meta_4m), encoding="utf-8")

            # Build clean 4m ladder -> check P2-C, P1-B, P1-D, P1-A (suite A->B->A with e1024000.pt deleted), P1-C(2), P2-D, P2-A
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_4m_clean.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            sym_xq = td_p / "ladder_alias.json"
            sym_xq.symlink_to(xq_lad_fp)
            self.assertTrue(paths_refer_to_same_target(sym_xq, xq_lad_fp))
            with self.assertRaises(ValueError):
                update_milestone_ladder_file(xq_lad_fp, [{"player_a": "e4096000", "player_b": "e2048000", "wins_a": 1, "draws": 0, "losses_a": 1}], suite_id=None)

            # P1-D: Eval report JSON at ladder_fp refused without overwriting
            xq_lad_saved = xq_lad_fp.read_text(encoding="utf-8")
            xq_rep_blob = (td_p / "out_4m_clean.json").read_text(encoding="utf-8")
            xq_lad_fp.write_text(xq_rep_blob, encoding="utf-8")
            self.assertNotEqual(subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_sch.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)
            self.assertEqual(xq_lad_fp.read_text(encoding="utf-8"), xq_rep_blob)
            xq_lad_fp.write_text(xq_lad_saved, encoding="utf-8")

            # P1-A: Suite A -> Suite B (2 near-terminal openings, e1024000.pt deleted) -> Suite A preserves e1024000 anchor
            st_4002 = state
            for mv in line[4000:-2]:
                st_4002 = g.step(st_4002, g.uci_to_action(st_4002, mv))
            op_b = td_p / "op_4003_b.json"
            op_b.write_text(json.dumps({"openings": [{"state_hex": st_4003.hex(), "moves": line[:4003]}, {"state_hex": st_4002.hex(), "moves": line[:4002]}]}), encoding="utf-8")
            e1m_fp = td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e1024000.pt"
            e1m_bytes = e1m_fp.read_bytes()
            e1m_fp.unlink()
            out_b = td_p / "out_suite_b.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_b),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_b)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(out_b.read_text(encoding="utf-8"))["ladder"]["anchor_player"], "e2048000")
            out_a_back = td_p / "out_suite_a_back.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_a_back)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(out_a_back.read_text(encoding="utf-8"))["ladder"]["anchor_player"], "e1024000")

            # P1-C(2): Restore e1024000.pt and remove 2048000 from milestone_records -> e2048000 excluded from ratings and archived
            e1m_fp.write_bytes(e1m_bytes)
            xq_meta_fp.write_text(json.dumps({**xq_meta_4m, "milestone_records": {"1024000": {"swa_count": 0}, "4096000": {"swa_count": 0}}}), encoding="utf-8")
            out_no2m = td_p / "out_no2m.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_no2m)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_no2m = json.loads(out_no2m.read_text(encoding="utf-8"))
            self.assertNotIn("e2048000", d_no2m["ladder"]["ratings"])
            self.assertTrue(len(d_no2m["ladder"].get("archived_matches", [])) > 0)

            # P2-D: Disconnected component {e4096000, e8192000} vs {e1024000, e2048000}
            xq_lad_fp.unlink()
            xq_meta_fp.write_text(json.dumps({
                **xq_meta_4m, "cum_nn_evals": 8192000,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}, "8192000": {"swa_count": 0}},
            }), encoding="utf-8")
            torch.save(m_save.state_dict(), td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e8192000.pt")
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "2048000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_2m_only.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            e1m_fp.unlink()
            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt").unlink()
            r_xq_disc = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "8192000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(td_p / "out_8m_disc.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertIn("[disconnected]", r_xq_disc.stdout)
            d_xq_disc = json.loads((td_p / "out_8m_disc.json").read_text(encoding="utf-8"))
            self.assertEqual(d_xq_disc["ladder"]["n_components"], 2)
            lb_xq = {row["player"]: row for row in d_xq_disc["ladder"]["leaderboard"]}
            self.assertIsNone(lb_xq["e4096000"]["delta_vs_prev"])
            self.assertFalse(lb_xq["e4096000"]["connected_to_anchor"])

            # P2-A: Independent raw/SWA naming & single-milestone SWA comparison
            sd_4m = torch.load(td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt", map_location="cpu", weights_only=True)
            sd_4m_diff = {k: (v + 0.05 if v.is_floating_point() and k == next(iter(sd_4m)) else v) for k, v in sd_4m.items()}
            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e8192000.pt").unlink()
            torch.save(sd_4m, td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000_swa.pt")
            torch.save(sd_4m, td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000_swa.pt")
            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt").write_bytes((td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt").read_bytes())
            torch.save(sd_4m_diff, td_p / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            torch.save(sd_4m, td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_swa.pt")
            xq_meta_fp.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 3, "cum_nn_evals": 4098049,
                "milestone_records": {"2048000": {"swa_count": 0}, "4096000": {"swa_count": 3}},
            }), encoding="utf-8")
            xq_lad_fp.unlink()
            out_xq_p2a = td_p / "out_xq_p2a.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_p2a)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_p2a = json.loads(out_xq_p2a.read_text(encoding="utf-8"))
            self.assertIn("e4098049", d_p2a["ladder"]["ratings"])
            self.assertIn("e4096000_swa", d_p2a["ladder"]["ratings"])
            self.assertNotIn("e4098049_swa", d_p2a["ladder"]["ratings"])
            self.assertNotIn("e2048000_swa", d_p2a["ladder"]["ratings"])

            (td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt").unlink()
            torch.save(sd_4m, td_p / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            torch.save(sd_4m_diff, td_p / "xiangqi_XQ_b3c320_r6b_bal_s17_swa.pt")
            xq_meta_fp.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 3, "cum_nn_evals": 4096000,
                "milestone_records": {"4096000": {"swa_count": 3}},
            }), encoding="utf-8")
            out_xq_p2a2 = td_p / "out_xq_p2a2.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(td_p),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_p2a2)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_p2a2 = json.loads(out_xq_p2a2.read_text(encoding="utf-8"))
            self.assertIn("e4096000", d_p2a2["ladder"]["ratings"])
            self.assertIn("e4096000_final_swa", d_p2a2["ladder"]["ratings"])

            # Codex Round-3 closure regressions (R3-1, R3-2, R3-3, R3-5, R3-6) in isolated subdir
            r3_xq = td_p / "r3_sub"
            r3_xq.mkdir(exist_ok=True)
            for mk_x in (1024000, 2048000, 4096000):
                torch.save(sd_4m, r3_xq / f"xiangqi_XQ_b3c320_r6b_bal_s17_e{mk_x}.pt")
            torch.save(sd_4m_diff, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000_swa.pt")
            r3_xq_meta = r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json"
            r3_xq_lad = r3_xq / "ladder_XQ_b3c320_r6b_bal_s17.json"
            r3_xq_meta.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 3, "cum_nn_evals": 4096000,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 3}},
            }), encoding="utf-8")
            suite_xa = json.loads(out_a_back.read_text(encoding="utf-8"))["ladder"]["suite_id"]
            suite_xb = json.loads(out_b.read_text(encoding="utf-8"))["ladder"]["suite_id"]
            r3_xq_lad.write_text(json.dumps({
                "suite_id": suite_xb,
                "anchor_player": "e2048000",
                "anchor_elo": 1000.0,
                "matches": [
                    {"player_a": "e4096000", "player_b": "e2048000", "budget": 64, "suite_id": suite_xb, "wins_a": 1, "draws": 0, "losses_a": 1}
                ],
                "archived_matches": [
                    {
                        "match_id": "e2048000__vs__e1024000__m64", "player_a": "e2048000", "player_b": "e1024000",
                        "budget": 64, "suite_id": suite_xa, "wins_a": 32, "draws": 0, "losses_a": 0, "pairs": 16,
                        "paired_lcb95_conservative": 0.8292502770,
                    },
                    {
                        "match_id": "e4096000__vs__e2048000__m64", "player_a": "e4096000", "player_b": "e2048000",
                        "budget": 64, "suite_id": suite_xa, "wins_a": 2, "draws": 0, "losses_a": 30, "pairs": 16,
                        "paired_lcb95_conservative": 0.0032006977,
                    },
                ],
            }), encoding="utf-8")
            (r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e1024000.pt").unlink()
            out_xq_r3_1 = r3_xq / "out_r3_1.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r3_xq),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_r3_1)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_xq_r3_1 = json.loads(out_xq_r3_1.read_text(encoding="utf-8"))
            self.assertEqual(d_xq_r3_1["ladder"]["anchor_player"], "e1024000")
            xm_by_id = {r["match_id"]: r for r in d_xq_r3_1["ladder"]["matches"]}
            self.assertLess(float(xm_by_id["e2048000__vs__e1024000__m64"]["paired_lcb95_conservative"]), 0.70)
            self.assertEqual(float(xm_by_id["e4096000__vs__e2048000__m64"]["paired_lcb95_conservative"]), 0.0)

            # R3-5: remove e4096000.pt while keeping e4096000_swa.pt -> final_swa==e4096000_swa at cum=4098049
            (r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt").unlink()
            torch.save(sd_4m, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            torch.save(sd_4m_diff, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_swa.pt")
            r3_xq_meta.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 3, "cum_nn_evals": 4098049,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 3}},
            }), encoding="utf-8")
            out_xq_r3_5a = r3_xq / "out_r3_5a.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r3_xq),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_r3_5a)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_xq_5a = json.loads(out_xq_r3_5a.read_text(encoding="utf-8"))
            self.assertIn("e4096000_swa", d_xq_5a["ladder"]["ratings"])
            self.assertNotIn("e4098049_swa", d_xq_5a["ladder"]["ratings"])

            # R3-5 single-milestone: only e4096000 exists, final_raw==e4096000 & final_swa==e4096000_swa (!= e4096000)
            torch.save(sd_4m, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt")
            (r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt").unlink()
            r3_xq_lad.unlink()
            r3_xq_meta.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 3, "cum_nn_evals": 4096000,
                "milestone_records": {"4096000": {"swa_count": 3}},
            }), encoding="utf-8")
            out_xq_r3_5b = r3_xq / "out_r3_5b.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r3_xq),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_r3_5b)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_xq_5b = json.loads(out_xq_r3_5b.read_text(encoding="utf-8"))
            self.assertIn("e4096000", d_xq_5b["ladder"]["ratings"])
            self.assertIn("e4096000_swa", d_xq_5b["ladder"]["ratings"])

            # R3-2 & R3-6
            torch.save(sd_4m, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt")
            r3_xq_meta.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 0, "cum_nn_evals": 4096000,
                "milestone_records": {"2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}},
            }), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r3_xq),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(r3_xq / "out_r3_seed.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            (r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt").unlink()
            r3_xq_meta.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 0, "cum_nn_evals": 4096000,
                "milestone_records": {"4096000": {"swa_count": 0}},
            }), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r3_xq),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(r3_xq / "out_r3_2.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            disk_xq_2 = json.loads(r3_xq_lad.read_text(encoding="utf-8"))
            self.assertEqual(disk_xq_2["ratings"], {})
            self.assertTrue(len(disk_xq_2.get("archived_matches", [])) > 0)

            r3_xq_lad.write_text(json.dumps({
                "suite_id": suite_xa,
                "anchor_player": "e1024000",
                "anchor_elo": 1000.0,
                "matches": [{"player_a": "e2048000", "player_b": "e1024000", "budget": 64, "suite_id": suite_xa, "wins_a": 1, "draws": 0, "losses_a": 1}],
                "archived_matches": [{"match_id": "e4096000__vs__e2048000__m64", "player_a": "e4096000", "player_b": "e2048000", "budget": 64, "suite_id": suite_xa, "wins_a": 2, "draws": 0, "losses_a": 0}],
            }), encoding="utf-8")
            torch.save(sd_4m, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e1024000.pt")
            (r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt").unlink()
            torch.save(sd_4m_diff, r3_xq / "xiangqi_XQ_b3c320_r6b_bal_s17.pt")
            r3_xq_meta.write_text(json.dumps({
                **xq_meta_4m, "swa_count": 0, "cum_nn_evals": 4096000,
                "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}},
            }), encoding="utf-8")
            out_xq_r3_6 = r3_xq / "out_r3_6.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r3_xq),
                 "--milestone", "0", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_r3_6)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            d_xq_6 = json.loads(out_xq_r3_6.read_text(encoding="utf-8"))
            self.assertIn("e4096000_final", d_xq_6["ladder"]["ratings"])
            self.assertNotIn("e4096000", d_xq_6["ladder"]["ratings"])
            self.assertEqual(d_xq_6["ladder"]["ratings"]["e4096000_final"]["games"], 2)
            self.assertEqual(d_xq_6["ladder"]["ratings"]["e2048000"]["games"], 2)

            # Codex Round-4 closure regressions (R4-1a, R4-1b, R4-2)
            from minimax_flow.idea30_kit import compute_file_sha256
            r4_xq = td_p / "r4_sub"
            r4_xq.mkdir(exist_ok=True)
            for mk_x in (2048000, 4096000):
                torch.save(sd_4m, r4_xq / f"xiangqi_XQ_b3c320_r6b_bal_s17_e{mk_x}.pt")
            r4_xmeta = r4_xq / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json"
            r4_xlad = r4_xq / "ladder_XQ_b3c320_r6b_bal_s17.json"
            r4_xmeta.write_text(json.dumps({**xq_meta_4m, "swa_count": 0, "cum_nn_evals": 4096000, "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}}}), encoding="utf-8")
            (r4_xq / "eval_XQ_b3c320_r6b_bal_s11_m4096000.json").write_text(json.dumps({"ladder": {"suite_id": suite_xa, "anchor_player": "e2048000"}}), encoding="utf-8")
            r4_xlad.write_text(json.dumps({
                "suite_id": suite_xb, "anchor_player": "e2048000", "anchor_elo": 1000.0,
                "matches": [{"player_a": "e4096000", "player_b": "e2048000", "budget": 64, "suite_id": suite_xb, "wins_a": 1, "draws": 0, "losses_a": 1}],
                "archived_matches": [{"match_id": "e2048000__vs__e1024000__m64", "player_a": "e2048000", "player_b": "e1024000", "budget": 64, "suite_id": suite_xa, "wins_a": 1, "draws": 0, "losses_a": 1}],
            }), encoding="utf-8")
            out_xq_1a = r4_xq / "out_r4_1a.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r4_xq),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_1a)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(out_xq_1a.read_text(encoding="utf-8"))["ladder"]["anchor_player"], "e1024000")

            # R4-1b: archived Suite A only has e4096000 vs e2048000 (anchor e2048000); supplying e1024000.pt keeps anchor e2048000
            r4_xb = td_p / "r4_b_sub"
            r4_xb.mkdir(exist_ok=True)
            for mk_x in (1024000, 2048000, 4096000):
                torch.save(sd_4m, r4_xb / f"xiangqi_XQ_b3c320_r6b_bal_s17_e{mk_x}.pt")
            (r4_xb / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json").write_text(json.dumps({**xq_meta_4m, "swa_count": 0, "cum_nn_evals": 4096000, "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}}}), encoding="utf-8")
            (r4_xb / "ladder_XQ_b3c320_r6b_bal_s17.json").write_text(json.dumps({
                "suite_id": suite_xb, "anchor_player": "e2048000", "anchor_elo": 1000.0,
                "matches": [{"player_a": "e4096000", "player_b": "e2048000", "budget": 64, "suite_id": suite_xb, "wins_a": 1, "draws": 0, "losses_a": 1}],
                "archived_matches": [{"match_id": "e4096000__vs__e2048000__m64", "player_a": "e4096000", "player_b": "e2048000", "budget": 64, "suite_id": suite_xa, "wins_a": 1, "draws": 0, "losses_a": 1}],
            }), encoding="utf-8")
            r_xq_1b = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r4_xb),
                 "--milestone", "4096000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(r4_xb / "out_r4_1b.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads((r4_xb / "out_r4_1b.json").read_text(encoding="utf-8"))["ladder"]["anchor_player"], "e2048000")
            self.assertIn("[ladder:notice]", r_xq_1b.stdout)

            # R4-2: Revoke e2048000, swap e2048000.pt weights, re-register e2048000 -> forces replay & updates SHA
            r4_x2 = td_p / "r4_2_sub"
            r4_x2.mkdir(exist_ok=True)
            for mk_x in (1024000, 4096000):
                torch.save(sd_4m, r4_x2 / f"xiangqi_XQ_b3c320_r6b_bal_s17_e{mk_x}.pt")
            torch.save(sd_4m, r4_x2 / "xiangqi_XQ_b3c320_r6b_bal_s17_e8192000.pt")
            e2m_p = r4_x2 / "xiangqi_XQ_b3c320_r6b_bal_s17_e2048000.pt"
            torch.save(sd_4m_diff, e2m_p)
            sha_w2m = compute_file_sha256(e2m_p)
            sha_1m_v = compute_file_sha256(r4_x2 / "xiangqi_XQ_b3c320_r6b_bal_s17_e1024000.pt")
            sha_4m_v = compute_file_sha256(r4_x2 / "xiangqi_XQ_b3c320_r6b_bal_s17_e4096000.pt")
            (r4_x2 / "ladder_XQ_b3c320_r6b_bal_s17.json").write_text(json.dumps({
                "suite_id": suite_xa, "anchor_player": "e1024000", "anchor_elo": 1000.0,
                "matches": [
                    {"match_id": "e2048000__vs__e1024000__m64", "player_a": "e2048000", "player_b": "e1024000", "sha_a": sha_w2m, "sha_b": sha_1m_v, "budget": 64, "suite_id": suite_xa, "wins_a": 0, "draws": 0, "losses_a": 2},
                    {"match_id": "e4096000__vs__e2048000__m64", "player_a": "e4096000", "player_b": "e2048000", "sha_a": sha_4m_v, "sha_b": sha_w2m, "budget": 64, "suite_id": suite_xa, "wins_a": 2, "draws": 0, "losses_a": 0},
                ],
            }), encoding="utf-8")
            r4_x2_m = r4_x2 / "xiangqi_XQ_b3c320_r6b_bal_s17_meta.json"
            r4_x2_m.write_text(json.dumps({**xq_meta_4m, "swa_count": 0, "cum_nn_evals": 8192000, "milestone_records": {"1024000": {"swa_count": 0}, "4096000": {"swa_count": 0}, "8192000": {"swa_count": 0}}}), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r4_x2),
                 "--milestone", "8192000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(r4_x2 / "out_rev.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            torch.save(sd_4m, e2m_p)
            sha_s2m = compute_file_sha256(e2m_p)
            r4_x2_m.write_text(json.dumps({**xq_meta_4m, "swa_count": 0, "cum_nn_evals": 8192000, "milestone_records": {"1024000": {"swa_count": 0}, "2048000": {"swa_count": 0}, "4096000": {"swa_count": 0}, "8192000": {"swa_count": 0}}}), encoding="utf-8")
            out_xq_r2 = r4_x2 / "out_rereg.json"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "run_xiangqi_scale.py"),
                 "--mode", "eval", "--arm", "XQ_b3c320", "--save-dir", str(r4_x2),
                 "--milestone", "8192000", "--eval-openings-file", str(op_4003),
                 "--skip-pikafish", "--device", "cpu", "--out-file", str(out_xq_r2)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            x2_m = {r["match_id"]: r for r in json.loads(out_xq_r2.read_text(encoding="utf-8"))["ladder"]["matches"]}
            self.assertEqual(x2_m["e2048000__vs__e1024000__m64"]["sha_a"], sha_s2m)
            self.assertEqual(x2_m["e2048000__vs__e1024000__m64"]["score_a"], 0.5)
            self.assertEqual(x2_m["e4096000__vs__e2048000__m64"]["sha_b"], sha_s2m)
            self.assertEqual(x2_m["e4096000__vs__e2048000__m64"]["score_a"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
