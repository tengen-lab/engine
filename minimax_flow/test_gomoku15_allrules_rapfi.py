"""Rigorous cross-validation & test gate for Rust full-rule Gomoku + 7 pro opening rules vs Rapfi."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pgrm_core  # noqa: E402
from minimax_flow.external_binaries import engine_binary  # noqa: E402
import minimax_flow.games  # noqa: E402
from minimax_flow.games import GAMES  # noqa: E402
from minimax_flow.gomoku_external import RapfiGomocupPlayer, play_paired_rapfi_multirule  # noqa: E402
from minimax_flow.model import BoardTransformer  # noqa: E402
from minimax_flow.rust_bridge import RustBatchedEnv  # noqa: E402
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_RENJU, RULE_STANDARD, Gomoku15MultiRuleGame  # noqa: E402
from minimax_flow.gomoku_opening import (  # noqa: E402
    GumbelOpeningEvaluator,
    OpeningController,
    OpeningRule,
    canonical_rif_openings,
    make_soosorv_n,
    OpeningSpec,
    PlaceStage,
    SwapStage,
    DeclareNStage,
    MultiOfferStage,
    legal_opening_candidates,
)
from minimax_flow.idea30_kit import build_idea30_model  # noqa: E402
from minimax_flow.pb_bvw import GumbelSearchAgent, PBBVWConfig, PBSearchAgent, train_gumbel_az  # noqa: E402
from scripts.upgrade_gm15_resume_to_multirule import ARM_SPECS, upgrade_checkpoint_dir  # noqa: E402
from minimax_flow.script_runner import run_script

RAPFI_BIN = engine_binary("rapfi")
RAPFI_AVAILABLE = RAPFI_BIN.is_file() and os.access(RAPFI_BIN, os.X_OK)
RAPFI_REQUIRED = "Rapfi executable unavailable; set TENGEN_RAPFI_BIN to run engine comparisons"


# Inputs of the milestone-ladder regressions. test_08 builds them step by step; its round-3 and
# round-4 closure checks run as test_08b and test_08c, which rebuild the same inputs directly so
# the three tests can run in parallel: the tiny GM15 spec, one-opening evaluation suites for the
# three rules, the e128 weights (a fresh network with 0.01 added to its first parameter, as in
# test_08), a copy differing in one tensor, and the suite ids for ladder budgets 2 and 6.
_GM_LADDER_OPENINGS = [[110, 0, 111, 2, 112, 4, 113, 6], [50, 1, 65, 3, 80, 5, 95, 7]]


def _gm_ladder_spec() -> dict:
    return dict(ARM_SPECS["GM15_b3c320"], d_model=64, d_inner_override=32, n_heads=2, n_heads_override=2, ffn_hidden_override=64)


def _write_gm_ladder_data(lad_data: Path) -> None:
    for r_id, r_nm in ((RULE_FREESTYLE, "freestyle"), (RULE_STANDARD, "standard"), (RULE_RENJU, "renju")):
        (lad_data / f"gomoku15_eval_{r_nm}_50.json").write_text(
            json.dumps({"rule": r_id, "openings": [{"rule": r_id, "moves": _GM_LADDER_OPENINGS[0]}]}),
            encoding="utf-8",
        )


def _gm_ladder_suite_id(lad_data: Path, ladder_m: int) -> str:
    """The suite id scripts/run_gomoku15_multirule_scale.py derives from --data-dir and --ladder-eval-m."""
    from minimax_flow.gomoku_multirule import RULE_NAMES
    from minimax_flow.gomoku_recipe import load_rule_eval_moves
    from minimax_flow.idea30_kit import compute_openings_digest

    game = GAMES["gomoku15_multirule"]
    states: list[bytes] = []
    for rule_id in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU):
        path = lad_data / f"gomoku15_eval_{RULE_NAMES[rule_id]}_50.json"
        for mvs in load_rule_eval_moves(path, expected_rule=rule_id)[:16]:
            states.append(game.state_from_moves(rule_id, mvs) if mvs else game.initial_state(rule_id))
    return f"m{ladder_m}_n{len(states)}_{compute_openings_digest(states)}"


def _gm_ladder_closure_inputs(td_p: Path):
    spec_s = _gm_ladder_spec()
    lad_dir, lad_data = td_p / "gm_ladder_cli", td_p / "gm_ladder_data"
    lad_dir.mkdir()
    lad_data.mkdir()
    _write_gm_ladder_data(lad_data)
    m_lad = build_idea30_model(Gomoku15MultiRuleGame(), spec_s, pass_token_mode="legacy", value_bins=3)
    with torch.no_grad():
        for prm in m_lad.parameters():
            prm.add_(0.01)
            break
    sd_128 = {k: v.detach().clone() for k, v in m_lad.state_dict().items()}
    sd_diff = {k: (v + 0.05 if v.is_floating_point() and k == next(iter(sd_128)) else v) for k, v in sd_128.items()}
    return spec_s, lad_dir, lad_data, sd_128, sd_diff, _gm_ladder_suite_id(lad_data, 2), _gm_ladder_suite_id(lad_data, 6)


def _rc(r: int, c: int) -> int:
    return r * 15 + c


def _state_from_bw(rule: int, blacks: list[int], whites: list[int]) -> bytes:
    """Build Gomoku15State where equal number of B and W stones leaves Black to move."""
    assert len(blacks) == len(whites), "Helper expects equal B/W count so sideToMove == BLACK"
    moves: list[int] = []
    for b, w in zip(blacks, whites):
        moves.append(int(b))
        moves.append(int(w))
    return pgrm_core.gomoku15_from_moves(int(rule), moves)


class TestGomoku15AllRulesVsRapfi(unittest.TestCase):
    def test_01_rapfi_adversarial_renju_forbids_and_white_exemption(self) -> None:
        game = GAMES["gomoku15_multirule"]

        # 1) Cross 3-3 forbid + White free on exact same shape
        cases: list[tuple[str, list[int], list[int], set[int]]] = [
            (
                "cross_33",
                [_rc(7, 6), _rc(7, 8), _rc(6, 7), _rc(8, 7)],
                [_rc(0, 0), _rc(0, 1), _rc(0, 2), _rc(0, 3)],
                {_rc(7, 7)},
            ),
            # 2) Jump 3-3 forbid
            (
                "jump_33",
                [_rc(7, 5), _rc(7, 8), _rc(5, 7), _rc(8, 7)],
                [_rc(0, 0), _rc(0, 1), _rc(0, 2), _rc(1, 0)],
                {_rc(7, 7)},
            ),
            # 3) Cross 4-4 forbid (B4 + B4)
            (
                "cross_44_blocked",
                [_rc(7, 4), _rc(7, 5), _rc(7, 6), _rc(4, 7), _rc(5, 7), _rc(6, 7)],
                [_rc(7, 3), _rc(3, 7), _rc(0, 0), _rc(0, 1), _rc(0, 2), _rc(1, 0)],
                {_rc(7, 7)},
            ),
            # 4) In-line 4-4: XXX _ * _ XXX (cols 3,4,5 and 9,10,11; target (7,7))
            (
                "inline_44_symmetric",
                [_rc(7, 3), _rc(7, 4), _rc(7, 5), _rc(7, 9), _rc(7, 10), _rc(7, 11)],
                [_rc(0, 0), _rc(0, 1), _rc(1, 0), _rc(1, 1), _rc(2, 0), _rc(2, 1)],
                {_rc(7, 7)},
            ),
            # 5) Overline (6 in a row): cols 4,5,6, 8,9 -> (7,7) makes 6
            (
                "overline_6",
                [_rc(7, 4), _rc(7, 5), _rc(7, 6), _rc(7, 8), _rc(7, 9)],
                [_rc(0, 0), _rc(0, 1), _rc(1, 0), _rc(1, 1), _rc(2, 0)],
                {_rc(7, 7)},
            ),
            # 6) Exact 5 overrides double-three AND overline!
            (
                "five_overrides_33_and_ol",
                [_rc(7, 5), _rc(7, 6), _rc(7, 8), _rc(7, 9), _rc(6, 7), _rc(8, 7)],
                [_rc(0, 0), _rc(0, 1), _rc(1, 0), _rc(1, 1), _rc(2, 0), _rc(2, 1)],
                set(),
            ),
        ]

        # 7) Classical False 3-3 ("假三三"):
        # Horizontal open three around (7,7) is (7,6),(7,8), whose left F4 point (7,5) is blocked from being F4
        # OR is itself a double-four / overline so ONLY vertical three is real!
        # Put vertical 3 via (6,7),(8,7), horizontal 3 via (7,6),(7,8), AND put an orthogonal 4 at (7,5) or (7,9):
        # At (7,5) col=5 row=7: make (7,5) form a vertical B4/F4? Wait: put vertical stones above/below (7,5) so BOTH (7,5) and (7,9)
        # are forbidden 4-4/3-3/OL when (7,7) is played, making horizontal F3 unable to validly promote to F4!
        false33_b = [
            _rc(7, 6), _rc(7, 8),  # horiz three around (7,7)
            _rc(6, 7), _rc(8, 7),  # vert three around (7,7)
            _rc(4, 5), _rc(5, 5), _rc(6, 5),  # vert threat through (7,5) -> F4+B4/F4=4-4 at (7,5)
            _rc(4, 9), _rc(5, 9), _rc(6, 9),  # vert threat through (7,9) -> F4+B4/F4=4-4 at (7,9)
        ]
        false33_w = [
            _rc(5, 4), _rc(3, 9), _rc(0, 0), _rc(0, 1), _rc(1, 0),
            _rc(1, 1), _rc(2, 0), _rc(2, 1), _rc(14, 0), _rc(14, 1),
        ]
        cases.append(("false_33_blocked_by_44", false33_b, false33_w, set()))

        checks = []
        for name, bs, ws, must_contain in cases:
            st = _state_from_bw(RULE_RENJU, bs, ws)
            rust_forbid = {sq for sq, v in enumerate(game.forbidden_mask(st)) if v}
            checks.append((name, bs, ws, rust_forbid))
            for sq in must_contain:
                self.assertIn(sq, rust_forbid, f"Expected {sq} forbidden in {name}")
            if name == "false_33_blocked_by_44":
                self.assertNotIn(_rc(7, 7), rust_forbid, "False 3-3 at (7,7) must NOT be forbidden")

            # Verify White has 0 forbidden points on the exact same Black shapes (extra Black move leaves White to move)
            # Find any legal black move not at target, play it -> now White to move
            non_win = [a for a in game.legal_actions(st) if game.terminal_value(game.step(st, a)) is None][0]
            st_w = game.step(st, non_win)
            self.assertEqual(int(game.state_to_move(st_w)), 2)
            self.assertEqual(int(np.count_nonzero(game.forbidden_mask(st_w))), 0)

        with self.subTest(engine="Rapfi forbidden moves"):
            if not RAPFI_AVAILABLE:
                self.skipTest(RAPFI_REQUIRED)
            with RapfiGomocupPlayer(binary_path=RAPFI_BIN, rule=4, max_node=16) as rp:
                for name, bs, ws, rust_forbid in checks:
                    self.assertEqual(rust_forbid, rp.yxshowforbid(bs, ws), name)

    @unittest.skipUnless(RAPFI_AVAILABLE, RAPFI_REQUIRED)
    def test_02_rapfi_cross_validation_2200_dense_positions(self) -> None:
        """Exhaustively compare all 225 cells per board against Rapfi YXSHOWFORBID across >=2,200 boards (~495,000 cell checks)."""
        rng = random.Random(20261202)
        game = GAMES["gomoku15_multirule"]
        center_pool = [r * 15 + c for r in range(3, 12) for c in range(3, 12)]
        wide_pool = list(range(225))

        total_boards = 0
        total_forbids_seen = 0
        mismatches = 0

        with RapfiGomocupPlayer(binary_path=RAPFI_BIN, rule=4, max_node=16) as rp:
            for idx in range(2200):
                # Dense 7x7/9x9 clustered positions (75%) + full-board positions (25%) so 3-3/4-4/OL trigger heavily
                n_pairs = rng.randint(4, 24)
                pool = list(center_pool if (idx % 4 != 3) else wide_pool)
                rng.shuffle(pool)
                st = game.initial_state(RULE_RENJU)
                bs: list[int] = []
                ws: list[int] = []
                b_cand_idx = 0
                ok = True
                for _ in range(n_pairs):
                    # Pick legal Black move
                    legal_b = set(game.legal_actions(st))
                    b_mv = None
                    while b_cand_idx < len(pool):
                        cand = pool[b_cand_idx]
                        b_cand_idx += 1
                        if cand in legal_b and game.terminal_value(game.step(st, cand)) is None:
                            b_mv = cand
                            break
                    if b_mv is None:
                        ok = False
                        break
                    st = game.step(st, b_mv)
                    bs.append(b_mv)
                    # Pick legal White move
                    legal_w = set(game.legal_actions(st))
                    w_mv = None
                    while b_cand_idx < len(pool):
                        cand = pool[b_cand_idx]
                        b_cand_idx += 1
                        if cand in legal_w and game.terminal_value(game.step(st, cand)) is None:
                            w_mv = cand
                            break
                    if w_mv is None:
                        ok = False
                        break
                    st = game.step(st, w_mv)
                    ws.append(w_mv)

                if not ok:
                    continue

                rust_forbid = {sq for sq, v in enumerate(game.forbidden_mask(st)) if v}
                rapfi_forbid = rp.yxshowforbid(bs, ws)
                total_boards += 1
                total_forbids_seen += len(rapfi_forbid)
                if rust_forbid != rapfi_forbid:
                    mismatches += 1
                    self.fail(
                        f"Mismatch at board idx={idx} bs={bs} ws={ws}: "
                        f"rust-rapfi={sorted(rust_forbid - rapfi_forbid)}, rapfi-rust={sorted(rapfi_forbid - rust_forbid)}"
                    )

        self.assertGreaterEqual(total_boards, 2000)
        self.assertGreater(total_forbids_seen, 150)
        self.assertEqual(mismatches, 0)
        print(
            f"[test_rapfi_crossval] PASSED {total_boards} dense Renju boards "
            f"({total_boards * 225:,} cell checks), {total_forbids_seen} forbidden squares matched 100%, mismatches=0",
            flush=True,
        )

    def test_03_standard_freestyle_and_1ply_gumbel_proof(self) -> None:
        game = GAMES["gomoku15_multirule"]
        # Standard rule: 6 in a row does NOT win
        b_ol = [_rc(7, 3), _rc(7, 4), _rc(7, 5), _rc(7, 7), _rc(7, 8)]
        w_ol = [_rc(0, 0), _rc(0, 1), _rc(1, 0), _rc(1, 1), _rc(2, 0)]
        st_std = _state_from_bw(RULE_STANDARD, b_ol, w_ol)
        self.assertIsNone(game.immediate_win(st_std))  # playing (7,6) makes 6, not 5!
        nxt_std = game.step(st_std, _rc(7, 6))
        self.assertIsNone(game.terminal_value(nxt_std))

        # Exact 5 in Standard DOES win and immediate_win detects it
        b_ex = [_rc(7, 4), _rc(7, 5), _rc(7, 7), _rc(7, 8)]
        w_ex = [_rc(0, 0), _rc(0, 1), _rc(1, 0), _rc(1, 1)]
        st_std2 = _state_from_bw(RULE_STANDARD, b_ex, w_ex)
        self.assertEqual(game.immediate_win(st_std2), _rc(7, 6))
        self.assertEqual(game.terminal_value(game.step(st_std2, _rc(7, 6))), -1.0)

        # In Freestyle, 6-in-a-row DOES win immediately
        st_fs = _state_from_bw(RULE_FREESTYLE, b_ol, w_ol)
        self.assertEqual(game.immediate_win(st_fs), _rc(7, 6))
        self.assertEqual(game.terminal_value(game.step(st_fs, _rc(7, 6))), -1.0)

        # Token offset check: modes 0, 1, 2, 3
        self.assertTrue(np.all(game.encode_tokens(st_fs) < 3))
        self.assertTrue(np.all((game.encode_tokens(st_std2) >= 3) & (game.encode_tokens(st_std2) < 6)))
        st_rj_b = _state_from_bw(RULE_RENJU, b_ex, w_ex)
        self.assertTrue(np.all((game.encode_tokens(st_rj_b) >= 6) & (game.encode_tokens(st_rj_b) < 9)))
        st_rj_w = game.step(st_rj_b, _rc(14, 14))
        self.assertTrue(np.all((game.encode_tokens(st_rj_w) >= 9) & (game.encode_tokens(st_rj_w) < 12)))
        # terminal_field_tokens stays strictly in {0, 1, 2}
        self.assertLessEqual(int(game.terminal_field_tokens(st_rj_w).max()), 2)

        # Verify Rust GumbelSearchForest proves 1-ply win with 0 leaf evals on Standard
        logits = np.zeros((1, 225), dtype=np.float32)
        logits[0, _rc(0, 10)] = 9.0  # bogus highest prior!
        forest = pgrm_core.GumbelSearchForest(
            "gomoku15", [], [list(st_std2)], [], logits.tobytes(), np.zeros(1, dtype=np.float32).tobytes(),
            max_moves=225, n_evals_per_root=16, max_considered_actions=16,
            add_gumbel=False, use_proof_bounds=True, seed=17, use_dag=False,
        )
        self.assertIsNone(forest.next_pending_batch())
        best, pi_b, vmix, evals = forest.finish()
        pi = np.frombuffer(pi_b, dtype=np.float64)
        self.assertEqual(best[0], _rc(7, 6))
        self.assertAlmostEqual(float(vmix[0]), 1.0, places=5)
        self.assertAlmostEqual(float(pi[_rc(7, 6)]), 1.0, places=5)
        self.assertEqual(evals, 1)

    def _make_opening_test_context(self):
        game = GAMES["gomoku15_multirule"]
        dev = torch.device("cpu")
        model = build_idea30_model(game, ARM_SPECS["GM15_b3c320"], pass_token_mode="legacy", value_bins=3).to(dev).eval()
        agent = GumbelSearchAgent(game, model, dev, budget_evals=1, use_proof_bounds=True)
        ev = GumbelOpeningEvaluator(agent, budget_evals=1)
        ctrl = OpeningController(game)
        return game, ev, ctrl

    def _assert_opening_rules_valid(self, op_rules) -> None:
        game, ev, ctrl = self._make_opening_test_context()
        rng = np.random.default_rng(77)
        for op_rule in op_rules:
            st, black_holder, moves, info = ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=op_rule,
                eval_p1=ev,
                eval_p2=ev,
                yamaguchi_n=5,
                rng=rng,
            )
            self.assertIn(black_holder, (1, 2))
            self.assertIsNone(game.terminal_value(st), f"Opening {op_rule} ended prematurely")
            if op_rule == OpeningRule.FREEOPEN:
                self.assertEqual(len(moves), 0)
            elif op_rule == OpeningRule.SWAP1:
                self.assertEqual(len(moves), 3)
            elif op_rule == OpeningRule.SWAP2:
                self.assertIn(len(moves), (3, 5))
            else:
                self.assertEqual(len(moves), 5)
            # In Renju, ensure no opening step accidentally made a forbidden move
            st_chk = game.state_from_moves(RULE_RENJU, moves)
            self.assertIsNone(game.terminal_value(st_chk))

    def test_04_all_7_opening_rules_core(self) -> None:
        game = GAMES["gomoku15_multirule"]
        rif = canonical_rif_openings()
        self.assertEqual(len(rif), 26)
        s0 = game.initial_state(RULE_RENJU)
        self.assertEqual(len(game.filter_symmetry_moves(s0, list(range(225)))), 36)
        self._assert_opening_rules_valid((
            OpeningRule.FREEOPEN,
            OpeningRule.SWAP1,
            OpeningRule.SWAP2,
            OpeningRule.RIF,
            OpeningRule.YAMAGUCHI,
        ))

    def test_04_all_7_opening_rules_soosorv_taraguchi_and_swap2board(self) -> None:
        self._assert_opening_rules_valid((
            OpeningRule.SOOSORV8,
            OpeningRule.TARAGUCHI10,
        ))
        game, ev, ctrl = self._make_opening_test_context()
        rng = np.random.default_rng(77)

        # Also test generalized Soosorv-6 and arbitrary custom OpeningSpec compositions (not hardcoded 7!)
        for custom_spec in (
            make_soosorv_n(6),
            OpeningSpec(
                name="custom_3_swap_offer4",
                steps=(
                    PlaceStage(count=1, box_radius=0),
                    PlaceStage(count=2, box_radius=2, balance_for_swap=True),
                    SwapStage(allow_add2=False),
                    DeclareNStage(min_n=2, max_n=6),
                    MultiOfferStage(),
                ),
            ),
        ):
            stc, bhc, mvc, infc = ctrl.run_opening(rule=RULE_RENJU, op_rule=custom_spec, eval_p1=ev, eval_p2=ev, rng=rng)
            self.assertIn(bhc, (1, 2))
            self.assertIsNone(game.terminal_value(stc))
            self.assertGreaterEqual(len(mvc), 3)
            self.assertIn("declared_n", infc)

        # Test Rapfi SWAP2BOARD protocol on 0-stone and 3-stone positions
        with self.subTest(engine="Rapfi SWAP2BOARD"):
            if not RAPFI_AVAILABLE:
                self.skipTest(RAPFI_REQUIRED)
            with RapfiGomocupPlayer(binary_path=RAPFI_BIN, rule=6, max_node=64) as rp:
                kind0, mvs0 = rp.swap2board([])
                self.assertEqual(kind0, "OPEN3")
                self.assertEqual(len(mvs0), 3)
                kind3, mvs3 = rp.swap2board([_rc(7, 7), _rc(7, 8), _rc(6, 7)])
                self.assertIn(kind3, ("SWAP", "MOVE", "ADD2"))

    def test_05_rust_throughput_benchmark(self) -> None:
        for rule, label in ((RULE_FREESTYLE, "freestyle"), (RULE_STANDARD, "standard"), (RULE_RENJU, "renju")):
            t0 = perf_counter()
            n_g, n_mv = pgrm_core.gomoku15_bench_random_playouts(rule, 400, 17)
            dt = perf_counter() - t0
            print(
                f"[rust_bench:{label}] {n_g} games, {n_mv:,} legal_mask+step plies in {dt*1000:.1f} ms "
                f"({n_mv / max(1e-9, dt):,.0f} moves/s)",
                flush=True,
            )
            self.assertGreater(n_mv, 10000)

    def test_06_zero_init_hot_reload_and_resume_equivalence(self) -> None:
        dev = torch.device("cpu")
        spec = ARM_SPECS["GM15_b3c320"]
        arm_src = "GM15_b3c320_r6b_bal_s17"
        arm_dst = "GM15_b3c320_allrules_s17"
        old_game = GAMES["gomoku15"]
        new_game = GAMES["gomoku15_multirule"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_dir = tmp_p / "src"
            dst_dir = tmp_p / "dst"
            cfg = PBBVWConfig(
                arch=spec["arch"],
                d_model=spec["d_model"],
                n_heads=spec["n_heads"],
                depth=spec["depth"],
                pos_mode=spec["pos_mode"],
                edge_dist_k=spec["edge_dist_k"],
                loop_mid_iters=spec["loop_mid_iters"],
                d_inner_override=spec["d_inner_override"],
                n_outer_override=spec["n_outer_override"],
                ffn_hidden_override=spec["ffn_hidden_override"],
                cond_mode=spec["cond_mode"],
                cond_start_layer=spec["cond_start_layer"],
                cond_norm=spec["cond_norm"],
                lr=spec["lr"],
                lr_schedule="cosine",
                lr_min_ratio=0.1,
                lr_warmup_rounds=2,
                lr_total_rounds=4,
                swa_scale=4,
                swa_every=1,
                swa_start_round=1,
                n_evals_full=4,
                n_evals_fast=1,
                intra_tree_policy=True,
                two_fold_replay=True,
                value_target_mode="mix50",
                field_balance_mode="interface_fixed",
                ownership_mode="stones",
                node_batch_size=16,
                td_batch_size=16,
                td_batch_trajs=2,
                n_parallel_sp=8,
                root_buf_cap=1000,
                use_d4=True,
                use_proof_bounds=True,
                value_bins=3,
                pass_token_mode="legacy",
                compile_eval=False,
                compile_train=False,
                use_grad_checkpoint=False,
            )
            # Pre-tactical Freestyle starts so self-play finishes games in 1..2 moves, filling buffer, AdamW state, and SWA!
            st_fs = old_game.initial_state()
            opening = (_rc(7, 3), _rc(0, 0), _rc(7, 4), _rc(0, 1), _rc(7, 5), _rc(1, 0), _rc(7, 6), _rc(1, 1))
            for mv_fs in opening:
                st_fs = old_game.step(st_fs, mv_fs)
            near_win_fs = [(st_fs, opening)]
            train_gumbel_az(
                old_game,
                cfg,
                seed=17,
                rounds=2,
                evals_per_round=64,
                train_steps_per_round=2,
                device=dev,
                save_dir=src_dir,
                arm_name=arm_src,
                checkpoint_every=1,
                resume=False,
                external_restart_states=near_win_fs,
                external_restart_prob=1.0,
            )
            # Inject a legacy (int, int) rgsc_pool entry into src resume ckpt to verify P1-07 cleanup
            src_res_fp = src_dir / f"gomoku15_{arm_src}_resume.pt"
            src_ck_inject = torch.load(src_res_fp, map_location="cpu", weights_only=False)
            src_ck_inject["rgsc_pool"] = {"max_size": 64, "entries": [((1, 2), 4, 0.9)] * 40, "cursor": 0}
            torch.save(src_ck_inject, src_res_fp)

            # Verify zero-init equivalence BEFORE any additional training step
            summary = upgrade_checkpoint_dir(
                src_dir=src_dir,
                src_arm_tag=arm_src,
                dst_dir=dst_dir,
                dst_arm_tag=arm_dst,
                arm="GM15_b3c320",
            )
            self.assertEqual(summary["round"], 2)
            self.assertGreater(summary["cum_nn_evals"], 0)
            self.assertGreater(summary["buf_size"], 0)
            self.assertGreaterEqual(summary["swa_count"], 1)
            old_ck_check = torch.load(src_res_fp, map_location="cpu", weights_only=False)
            new_ck_check = torch.load(dst_dir / f"gomoku15_multirule_{arm_dst}_resume.pt", map_location="cpu", weights_only=False)
            self.assertNotIn("rgsc_pool", new_ck_check)
            self.assertGreater(len(old_ck_check["optimizer"]["state"]), 20)
            self.assertEqual(len(old_ck_check["optimizer"]["state"]), len(new_ck_check["optimizer"]["state"]))
            old_m = build_idea30_model(old_game, spec, pass_token_mode="legacy", value_bins=3).eval()
            new_m = build_idea30_model(new_game, spec, pass_token_mode="legacy", value_bins=3).eval()
            old_m.load_state_dict(torch.load(src_dir / f"gomoku15_{arm_src}.pt", map_location=dev, weights_only=True))
            new_m.load_state_dict(torch.load(dst_dir / f"gomoku15_multirule_{arm_dst}.pt", map_location=dev, weights_only=True))

            # Build Freestyle test boards: outputs under rule_mode=0 MUST match with max_abs_diff == 0.0!
            fs_states = [
                new_game.initial_state(RULE_FREESTYLE),
                new_game.state_from_moves(RULE_FREESTYLE, [_rc(7, 7), _rc(7, 8), _rc(6, 7), _rc(8, 8)]),
            ]
            toks = torch.from_numpy(np.stack([new_game.encode_tokens(s) for s in fs_states], axis=0))
            msks = torch.from_numpy(np.stack([new_game.legal_mask(s) for s in fs_states], axis=0))
            with torch.no_grad():
                o1 = old_m(toks, msks, tau=1.0)
                o2 = new_m(toks, msks, tau=1.0)
            for k in ("v", "log_pi", "field_logits"):
                diff = float((o1[k] - o2[k]).abs().max().item())
                self.assertEqual(diff, 0.0, f"Zero-init equivalence broken on {k}: diff={diff}")

            # Resume into mixed 3-rule training for rounds 3..4!
            ext_states = [
                (new_game.initial_state(r), ()) for r in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU)
            ]
            res = train_gumbel_az(
                new_game,
                cfg,
                seed=17,
                rounds=4,
                evals_per_round=64,
                train_steps_per_round=2,
                device=dev,
                save_dir=dst_dir,
                arm_name=arm_dst,
                checkpoint_every=1,
                resume=True,
                external_restart_states=ext_states,
                external_restart_prob=1.0,
            )
            self.assertEqual(int(res["completed_rounds"]), 4)



    def test_07_codex_audit_regressions(self) -> None:
        import json

        game = GAMES["gomoku15_multirule"]

        # P0-01: DAG + proof_bounds exact transposition counterexample
        st_p0 = pgrm_core.gomoku15_from_moves(RULE_RENJU, [80, 0, 100, 1, 130, 2])
        r_logits = np.full((1, 225), -12.0, dtype=np.float32)
        r_logits[0, 51] = 1.0
        r_logits[0, 53] = 1.0
        forest = pgrm_core.GumbelSearchForest(
            "gomoku15_multirule",
            [],
            [list(st_p0)],
            [],
            np.ascontiguousarray(r_logits, dtype=np.float32).tobytes(),
            np.array([-1.0], dtype=np.float32).tobytes(),
            225,
            7.0,
            512,
            2,
            50.0,
            1.0,
            False,
            True,
            17,
            True,
        )
        while True:
            pending = forest.next_pending_batch()
            if pending is None:
                break
            n, toks_b, _ = pending
            toks_arr = np.frombuffer(toks_b, dtype=np.uint8).reshape(n, 225)
            zl = np.full((n, 225), -12.0, dtype=np.float32)
            zv = np.full((n,), -1.0, dtype=np.float32)
            for row_i in range(n):
                if int(toks_arr[row_i, 0]) >= 9:
                    zl[row_i, 3] = 6.0
                else:
                    zl[row_i, 51] = 6.0
                    zl[row_i, 53] = 6.0
                    zl[row_i, 54] = 1.0
            forest.apply_evals(zl.tobytes(), zv.tobytes())
        best, _, _, _, _, dag_hits = forest.finish_with_stats()
        self.assertGreater(dag_hits, 0)
        self.assertEqual(int(best[0]), 51)

        # P2-01, P2-02, P2-03, P2-04: Rust input/boundary hygiene
        with self.assertRaises(ValueError):
            pgrm_core.GumbelSearchForest(
                "gomoku15_multirule", [], [list(st_p0[:71])], [],
                r_logits.tobytes(), np.array([0.0], dtype=np.float32).tobytes(),
                225, 7.0, 4, 2, 50.0, 1.0, False, True, 1, False,
            )
        with self.assertRaises(ValueError):
            pgrm_core.GumbelSearchForest(
                "gomoku15_multirule", [], [[3] * 225], [],
                r_logits.tobytes(), np.array([0.0], dtype=np.float32).tobytes(),
                225, 7.0, 4, 2, 50.0, 1.0, False, True, 1, False,
            )
        bad_bytes = bytearray(game.initial_state(RULE_RENJU))
        bad_bytes[7] = 224
        with self.assertRaises(ValueError):
            game.legal_actions(bytes(bad_bytes))

        # P1-06 & P2-03: RustBatchedEnv rule propagation & overwrite protection
        env_renju = RustBatchedEnv(Gomoku15MultiRuleGame(default_rule=RULE_RENJU), 2)
        t_b, _ = env_renju._env.encode_batch(2)
        t_arr = np.frombuffer(t_b, dtype=np.uint8)
        self.assertTrue(np.all(t_arr == 6), "RustBatchedEnv discarded default_rule=RULE_RENJU")
        env_fs = RustBatchedEnv(Gomoku15MultiRuleGame(default_rule=RULE_FREESTYLE), 1)
        _ = env_fs._env.encode_batch(1)
        env_fs._env.step_batch([112])
        _ = env_fs._env.encode_batch(1)
        with self.assertRaises(ValueError):
            env_fs._env.step_batch([112])

        # P1-01: Swap1 & Swap2 P1 proposes all 3 opening stones without calling P2
        class _PreferEval:
            def __init__(self, prefer_high: bool) -> None:
                self.prefer_high = prefer_high
                self.calls = 0
                self.plies_seen: list[int] = []

            def evaluate(self, state: bytes) -> tuple[float, list[tuple[int, float]]]:
                self.calls += 1
                self.plies_seen.append(game.piece_count(state))
                legal = list(game.legal_actions(state))
                ranked = sorted(((a, float(a if self.prefer_high else -a)) for a in legal), key=lambda x: -x[1])
                return 0.0, ranked

        ctrl = OpeningController(game)
        for op_r in (OpeningRule.SWAP1, OpeningRule.SWAP2):
            p1 = _PreferEval(prefer_high=False)
            p2 = _PreferEval(prefer_high=True)
            _, _, mvs, _ = ctrl.run_opening(rule=RULE_RENJU, op_rule=op_r, eval_p1=p1, eval_p2=p2)
            self.assertEqual(mvs[:3], [0, 1, 2])
            self.assertTrue(all(pl >= 3 for pl in p2.plies_seen), f"{op_r} p2 called before 3 stones: {p2.plies_seen}")
            if op_r == OpeningRule.SWAP1:
                self.assertEqual(p2.calls, 1)
                self.assertEqual(p2.plies_seen, [3])

        # P1-02 & P2-10: Yamaguchi & Soosorv8 declarer identity + yamaguchi_n=11
        declarers_seen: list[object] = []
        orig_declare = ctrl.declare_n

        def _spy_declare(eval_declarer, state_now, min_n, max_n, **kw):
            declarers_seen.append(eval_declarer)
            return orig_declare(eval_declarer, state_now, min_n, max_n, **kw)

        ctrl.declare_n = _spy_declare  # type: ignore[method-assign]
        try:
            p1_tag, p2_tag = _PreferEval(False), _PreferEval(True)
            ctrl.run_opening(rule=RULE_RENJU, op_rule=OpeningRule.YAMAGUCHI, eval_p1=p1_tag, eval_p2=p2_tag)
            self.assertIs(declarers_seen[-1], p1_tag)

            ctrl.run_opening(rule=RULE_RENJU, op_rule=OpeningRule.SOOSORV8, eval_p1=p1_tag, eval_p2=p2_tag)
            self.assertIs(declarers_seen[-1], p2_tag)
        finally:
            ctrl.declare_n = orig_declare  # type: ignore[method-assign]

        _, _, mvs_y11, info_y11 = ctrl.run_opening(
            rule=RULE_RENJU,
            op_rule="yamaguchi",
            eval_p1=_PreferEval(False),
            eval_p2=_PreferEval(False),
            yamaguchi_n=11,
        )
        self.assertEqual(info_y11["op_rule"], "yamaguchi_11")
        self.assertEqual(info_y11["declared_n"], 11)
        self.assertEqual(info_y11["fifth_options"], 11)
        self.assertEqual(len(mvs_y11), 5)

        # P1-03: Declared N propagates cleanly to SwapStage & Yamaguchi declarer inspects W4+B5
        s3_fixed = game.state_from_moves(RULE_RENJU, [112, 97, 82])
        w4_choice = 0
        s4_fixed = game.step(s3_fixed, w4_choice)
        b5_first, b5_second = 1, 2
        s5_first = game.step(s4_fixed, b5_first)
        s5_second = game.step(s4_fixed, b5_second)
        s4_fixed_other_s5 = {
            game.step(s4_fixed, a)
            for a in game.legal_actions(s4_fixed)
            if a not in (b5_first, b5_second)
        }

        class _CounterexampleP103Eval:
            def __init__(self) -> None:
                self.swap_saw_bytes: list[bytes] = []

            def evaluate(self, state: bytes) -> tuple[float, list[tuple[int, float]]]:
                legal = list(game.legal_actions(state))
                if state == s3_fixed:
                    self.swap_saw_bytes.append(state)
                    ranked = [(w4_choice, 10.0)] + [(a, -float(a)) for a in legal if a != w4_choice]
                    return 0.0, ranked
                if state == s4_fixed:
                    ranked = [(b5_first, 20.0), (b5_second, 10.0)] + [(a, -100.0 - a) for a in legal if a not in (b5_first, b5_second)]
                    return 0.0, ranked
                if state == s5_first:
                    return -0.8, [(a, 0.0) for a in legal]
                if state == s5_second:
                    return 0.2, [(a, 0.0) for a in legal]
                if state in s4_fixed_other_s5:
                    return 0.9, [(a, 0.0) for a in legal]
                return -0.9, [(a, 0.0) for a in legal]

        ev_103 = _CounterexampleP103Eval()
        # Direct N-series check on s3_fixed
        series_103 = ctrl._eval_n_conditioned_series(ev_103, s3_fixed, 2, top_w4=1)
        self.assertAlmostEqual(series_103[0], -0.8, places=5)
        self.assertAlmostEqual(series_103[1], 0.2, places=5)
        self.assertEqual(ctrl.declare_n(ev_103, s3_fixed, 1, 2), 2)

        spec_n1 = OpeningSpec("y_n1", (PlaceStage(3, box_radius=0, strict_box=False),))  # bypass place via direct s3 helper
        del spec_n1
        # Test SwapStage reading declared_n=1 (swap) vs declared_n=2 (stay) at s3_fixed
        for n_fixed, exp_branch in ((1, "swap"), (2, "stay")):
            # Reuse DeclareNStage + SwapStage directly from custom 0-stone -> step to s3 via fixed-move spec
            sp_n = OpeningSpec(
                f"test_n{n_fixed}",
                (
                    DeclareNStage(min_n=n_fixed, max_n=n_fixed, declarer_role="black"),
                    SwapStage(),
                ),
            )
            # Run equivalent logic on prebuilt s3 via Monkeypatch of initial_state for this check
            orig_init = game.initial_state
            game.initial_state = lambda r=None: s3_fixed  # type: ignore[method-assign]
            try:
                _, _, _, inf_n = ctrl.run_opening(rule=RULE_RENJU, op_rule=sp_n, eval_p1=ev_103, eval_p2=ev_103)
            finally:
                game.initial_state = orig_init  # type: ignore[method-assign]
            self.assertEqual(inf_n["swap_branch"], exp_branch)

        # P1-04: Taraguchi-10 full-board square 0 AND single 9x9 + final swap branch
        st_t4 = game.state_from_moves(RULE_RENJU, [112, 97, 80, 160])
        cands_t4 = legal_opening_candidates(st_t4, OpeningRule.TARAGUCHI10, dedup_sym=False)
        self.assertIn(0, cands_t4)

        class _TaraguchiSingleBranchEval:
            def evaluate(self, state: bytes) -> tuple[float, list[tuple[int, float]]]:
                legal = list(game.legal_actions(state))
                ply = game.piece_count(state)
                if ply < 5:
                    return 0.0, [(a, -float(a)) for a in legal]
                # Square 48=(3,3) is top-left of 9x9 (radius=4); score it -0.05 (triggers final swap), others +0.6
                if 48 not in legal:
                    return -0.05, [(a, 0.0) for a in legal]
                return 0.6, [(a, 0.0) for a in legal]

        _, _, mvs_ts, info_ts = ctrl.run_opening(
            rule=RULE_RENJU,
            op_rule=OpeningRule.TARAGUCHI10,
            eval_p1=_TaraguchiSingleBranchEval(),
            eval_p2=_TaraguchiSingleBranchEval(),
        )
        self.assertEqual(info_ts["taraguchi_branch"], "single_9x9_swap")
        self.assertEqual(info_ts["fifth_options"], 1)
        self.assertEqual(len(mvs_ts), 5)

        # P1-05: Budget=1 GumbelSearchAgent + GumbelOpeningEvaluator honors immediate win
        class _BaitModel(torch.nn.Module):
            adaptive_loop_root_iters = None

            def forward(self, tokens, mask, tau=1.0, **kw):
                bsz = tokens.shape[0]
                lp = torch.full((bsz, 225), -20.0, dtype=torch.float32)
                lp[:, 5] = 0.0
                lp[~mask] = -1e9
                return {"v": torch.zeros(bsz), "log_pi": lp, "pi": torch.softmax(lp, dim=-1)}

        st_w1 = game.state_from_moves(RULE_RENJU, [110, 0, 111, 1, 112, 2, 113, 3])
        ag1 = GumbelSearchAgent(game, _BaitModel(), torch.device("cpu"), budget_evals=1, use_proof_bounds=True)
        self.assertIn(ag1.select_action(st_w1), (109, 114))
        self.assertIn(ag1.select_actions_batch([st_w1])[0], (109, 114))
        v_ev1, ranked_ev1 = GumbelOpeningEvaluator(ag1, budget_evals=1).evaluate(st_w1)
        self.assertEqual(v_ev1, 1.0)
        self.assertIn(ranked_ev1[0][0], (109, 114))

        # P1-08: Fresh subprocess direct import without circular ImportError
        sub_imp = run_script(
            [sys.executable, "-c", "from minimax_flow.gomoku_multirule import Gomoku15MultiRuleGame; print(Gomoku15MultiRuleGame().name)"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(sub_imp.stdout.strip(), "gomoku15_multirule")

        # P2-07: flip_tokens preserves rule semantics for Standard and swaps Renju mover mode 2<->3
        st_std = game.state_from_moves(RULE_STANDARD, [112])
        fl_std = game.flip_tokens(game.encode_tokens(st_std))
        self.assertEqual(int(fl_std[112]), 4)
        st_rnj = game.state_from_moves(RULE_RENJU, [112])
        fl_rnj = game.flip_tokens(game.encode_tokens(st_rnj))
        self.assertEqual(int(fl_rnj[112]), 7)

        # P2-05, P2-06, P2-12: direct BoardTransformer construction + legacy valid_cell_mask & manual_8bucket
        m_direct = BoardTransformer(game, d_model=32, depth=1)
        self.assertEqual(m_direct.rule_cond_modes, 4)
        tok_r = torch.from_numpy(game.encode_tokens(game.initial_state(RULE_RENJU))).unsqueeze(0)
        msk_r = torch.from_numpy(game.legal_mask(game.initial_state(RULE_RENJU))).unsqueeze(0)
        with torch.no_grad():
            _ = m_direct(tok_r, msk_r, tau=1.0)

        m_leg = BoardTransformer(game, d_model=32, depth=1, n_heads=4, arch="hybrid", cond_mode="manual_8bucket")
        st_std30 = game.state_from_moves(
            RULE_STANDARD,
            [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15, 17, 16, 18, 19, 21, 20, 22, 23, 25, 24, 26, 27, 29, 28],
        )
        tok_std30 = torch.from_numpy(game.encode_tokens(st_std30)).unsqueeze(0)
        msk_std30 = torch.from_numpy(game.legal_mask(st_std30)).unsqueeze(0)
        tok_masked = tok_r.clone()
        tok_masked[0, 0] = 0
        vmask = torch.ones((1, 225), dtype=torch.bool)
        vmask[0, 0] = False
        with torch.no_grad():
            m_leg.rule_cls_emb.weight.copy_(torch.arange(4 * 32, dtype=torch.float32).reshape(4, 32) * 0.1)
            m_leg.v_head.weight.fill_(0.05)
            out_m = m_leg(tok_masked, msk_r, valid_cell_mask=vmask)
            out_full = m_leg(tok_r, msk_r, valid_cell_mask=vmask)
            out_r0 = m_leg(tok_masked % 3, msk_r, valid_cell_mask=vmask)
            self.assertAlmostEqual(float(out_m["v"].item()), float(out_full["v"].item()), places=5)
            self.assertNotAlmostEqual(float(out_m["v"].item()), float(out_r0["v"].item()), places=5)

            # P2-06: isolate manual_8bucket by zeroing rule_cls_emb and giving bucket_v_head distinct per-bucket biases
            m_leg.rule_cls_emb.weight.zero_()
            m_leg.v_head.weight.zero_()
            m_leg.v_head.bias.zero_()
            m_leg.bucket_v_head.bias.copy_(torch.arange(8, dtype=torch.float32).view_as(m_leg.bucket_v_head.bias))
            out_std = m_leg(tok_std30, msk_std30)
            out_std_base = m_leg(tok_std30 % 3, msk_std30)
            self.assertAlmostEqual(float(out_std["v"].item()), 1.0, places=5)
            self.assertAlmostEqual(float(out_std_base["v"].item()), 1.0, places=5)

        # P2-09: strict box & strict count in OpeningController
        with self.assertRaises(ValueError):
            ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec("bad_box", (PlaceStage(count=2, box_radius=0),)),
                eval_p1=_PreferEval(False),
                eval_p2=_PreferEval(False),
            )
        with self.assertRaises(ValueError):
            ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec("bad_offer", (PlaceStage(count=1, box_radius=0), MultiOfferStage(fixed_n=10, box_radius=1))),
                eval_p1=_PreferEval(False),
                eval_p2=_PreferEval(False),
            )

        # P1-09, P1-10, P1-11, P1-12: eval failure guards, terminated opening guard, PBSearchAgent reset_stats guard
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ck_p = td_p / "gomoku15_multirule_GM15_b3c320_allrules_s17_resume.pt"
            m_save = build_idea30_model(game, ARM_SPECS["GM15_b3c320"], pass_token_mode="legacy", value_bins=3)
            torch.save({"model": m_save.state_dict(), "round": 7}, ck_p)

            # P1-09: missing milestone must fail instead of falling back to resume_r7
            res_m = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(td_p),
                 "--milestone", "1234", "--rapfi-weights", "swa", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(res_m.returncode, 0)

            # P1-10: missing rapfi binary without --skip-rapfi must fail
            res_r = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(td_p),
                 "--rapfi-bin", str(td_p / "no_such_rapfi"), "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(res_r.returncode, 0)

            # P1-11: terminated train/eval opening file raises ValueError
            bad_op_fp = td_p / "bad_open.json"
            bad_op_fp.write_text(json.dumps({"openings": [{"rule": 2, "moves": [110, 0, 111, 1, 112, 2, 113, 3, 114]}]}), encoding="utf-8")
            from scripts.run_gomoku15_multirule_scale import load_multirule_train_restarts, load_rule_eval_moves
            with self.assertRaises(ValueError):
                load_multirule_train_restarts(bad_op_fp)
            with self.assertRaises(ValueError):
                load_rule_eval_moves(bad_op_fp)

            # P1-12: PBSearchAgent doesn't raise AttributeError on reset_stats inside paired match (terminated opening checked first or mock rp)
            pb_ag = PBSearchAgent(game, m_save, torch.device("cpu"), budget_evals=2)
            with self.subTest(engine="Rapfi Renju pairs"):
                if not RAPFI_AVAILABLE:
                    self.skipTest(RAPFI_REQUIRED)
                with RapfiGomocupPlayer(binary_path=RAPFI_BIN, rule=4, max_node=16) as rp:
                    res_empty = play_paired_rapfi_multirule(pb_ag, rp, rule=RULE_RENJU, openings_moves=[])
                    self.assertEqual(res_empty["games"], 0)
                    with self.assertRaises(ValueError):
                        play_paired_rapfi_multirule(pb_ag, rp, rule=RULE_RENJU, openings_moves=[[110, 0, 111, 1, 112, 2, 113, 3, 114]])


    def test_08_round2_audit_regressions(self) -> None:
        import pgrm_core
        from minimax_flow.games import GAMES
        from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_RENJU, RULE_NAMES
        from minimax_flow.gomoku_opening import (
            GumbelOpeningEvaluator,
            OpeningController,
            OpeningRule,
            OpeningSpec,
            PlaceStage,
        )
        from minimax_flow.pb_bvw import GumbelSearchAgent
        from minimax_flow.gomoku_external import RapfiGomocupPlayer, play_paired_rapfi_multirule
        from scripts.upgrade_gm15_resume_to_multirule import upgrade_checkpoint_dir

        game = Gomoku15MultiRuleGame()
        ctrl = OpeningController(game)

        def replay_moves_r2(edited: bool) -> list[int]:
            color = [1 + (r + c // 2) % 2 for r in range(15) for c in range(15)]
            last = 109 if edited else 0
            if edited:
                color[109] = color[110] = 1
                color[145] = color[151] = 2
            black = [i for i in range(225) if color[i] == 1 and i != last]
            white = [i for i in range(225) if color[i] == 2]
            rng = random.Random(0)
            rng.shuffle(black)
            rng.shuffle(white)
            return [a for pair in zip(black, white) for a in pair]

        class _AscZeroEval:
            def __init__(self, fn) -> None:
                self.fn = fn

            def evaluate(self, st: bytes) -> tuple[float, list[tuple[int, float]]]:
                legal = list(game.legal_actions(st))
                return float(self.fn(st)), [(int(a), -float(i)) for i, a in enumerate(legal)]

            def batch_values(self, sts: list[bytes]) -> list[float]:
                return [float(self.fn(s)) for s in sts]

        # P1-01: Taraguchi-10 move-4 swap forbids ten_offer and forces single_9x9_swap
        ev_tara_swap = _AscZeroEval(
            lambda s: -0.5 if game.piece_count(s) == 4 else (-0.8 if game.piece_count(s) == 5 else 0.0)
        )
        _, b_ts, mvs_ts, info_ts = ctrl.run_opening(
            rule=RULE_RENJU,
            op_rule=OpeningRule.TARAGUCHI10,
            eval_p1=ev_tara_swap,
            eval_p2=ev_tara_swap,
        )
        self.assertEqual(info_ts["swap_branch"], "swap")
        self.assertEqual(info_ts["taraguchi_branch"], "single_9x9_swap")
        self.assertEqual(info_ts["fifth_options"], 1)
        self.assertEqual(b_ts, 1)  # P1 swapped at move 4 -> W, then swapped back at final swap (v_5=-0.8 < 0)

        # Control when v_4 == 0.0: stays Black, compares single_9x9_swap vs ten_offer
        ev_tara_zero = _AscZeroEval(lambda s: 0.0)
        _, _, mvs_tz, info_tz = ctrl.run_opening(
            rule=RULE_RENJU,
            op_rule=OpeningRule.TARAGUCHI10,
            eval_p1=ev_tara_zero,
            eval_p2=ev_tara_zero,
        )
        self.assertEqual(info_tz["taraguchi_branch"], "ten_offer")
        self.assertEqual(mvs_tz[-1], 0)

        # P1-02: Yamaguchi stays White when declared N=2 gives best W4=+0.8 and places W4=1
        def _yama_fn(s: bytes) -> float:
            if game.piece_count(s) < 5:
                return 0.0
            st_4 = game.to_board_bytes_with_rule if False else None
            del st_4
            # Check occupied squares via encode_tokens % 3
            tok = game.encode_tokens(s) % 3
            w4_at_0 = int(tok[0]) != 0
            w4_at_1 = int(tok[1]) != 0
            if w4_at_0:
                return -0.4
            if w4_at_1:
                return -0.9 if int(tok[0]) != 0 else 0.8
            return -0.95

        ev_yama = _AscZeroEval(_yama_fn)
        _, b_ym, mvs_ym, info_ym = ctrl.run_opening(
            rule=RULE_RENJU,
            op_rule=OpeningRule.YAMAGUCHI,
            yamaguchi_n=2,
            eval_p1=ev_yama,
            eval_p2=ev_yama,
        )
        self.assertEqual(info_ym["swap_branch"], "stay")
        self.assertEqual(mvs_ym[3], 1)
        self.assertEqual(b_ym, 1)

        # P1-03: Soosorv-8 unified candidate horizon between SwapStage and propose_fifth_options
        def _soo_fn(s: bytes) -> float:
            if game.piece_count(s) < 5:
                return 0.0
            tok = game.encode_tokens(s) % 3
            return -0.8 if int(tok[9]) != 0 else 0.8

        ev_soo = _AscZeroEval(_soo_fn)
        _, b_so, mvs_so, info_so = ctrl.run_opening(
            rule=RULE_RENJU,
            op_rule=OpeningRule.SOOSORV8,
            eval_p1=ev_soo,
            eval_p2=ev_soo,
        )
        self.assertEqual(info_so["declared_n"], 1)
        self.assertEqual(info_so["swap_branch"], "stay")
        self.assertEqual(mvs_so[-1], 9)

        # P1-04: GAMES["gomoku15"] immediate_win at budget_evals=1 (single & batch)
        old_g = GAMES["gomoku15"]
        s_old = old_g.initial_state()
        for mv in [110, 0, 111, 1, 112, 2, 113, 3]:
            s_old = old_g.step(s_old, mv)
        self.assertIn(old_g.immediate_win(s_old), (109, 114))

        class _Logit20Net(torch.nn.Module):
            adaptive_loop_root_iters = None
            adaptive_loop_leaf_iters = None

            def __init__(self, target_sq: int = 5) -> None:
                super().__init__()
                self.target_sq = target_sq
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, tokens, legal_mask, tau=1.0, n_iters=None):
                b = tokens.shape[0]
                raw = torch.zeros((b, 225), dtype=torch.float32, device=tokens.device)
                raw[:, self.target_sq] = 20.0
                raw = raw.masked_fill(legal_mask <= 0, -1e9)
                lp = torch.log_softmax(raw, dim=-1)
                return {"log_pi": lp, "v": torch.zeros(b, dtype=torch.float32, device=tokens.device)}

        ag_old1 = GumbelSearchAgent(old_g, _Logit20Net(5), torch.device("cpu"), budget_evals=1, use_proof_bounds=True)
        self.assertIn(ag_old1.select_action(s_old), (109, 114))
        ag_old2 = GumbelSearchAgent(old_g, _Logit20Net(5), torch.device("cpu"), budget_evals=1, use_proof_bounds=True)
        self.assertIn(ag_old2.select_actions_batch([s_old])[0], (109, 114))

        # P2-01 & P2-02: Renju ply-223 trapped-Black 1-ply win + FE/OpeningEval ply-224 forced draw at budget=1
        st_223 = game.state_from_moves(RULE_RENJU, replay_moves_r2(True)[:-1])
        self.assertEqual(list(game.legal_actions(st_223)), [109, 118])
        self.assertEqual(game.immediate_win(st_223), 118)

        class _Bias109Net(torch.nn.Module):
            adaptive_loop_root_iters = None
            adaptive_loop_leaf_iters = None

            def forward(self, tokens, legal_mask, tau=1.0, n_iters=None):
                b = tokens.shape[0]
                raw = torch.zeros((b, 225), dtype=torch.float32, device=tokens.device)
                raw[:, 109] = 8.0
                raw = raw.masked_fill(legal_mask <= 0, -1e9)
                lp = torch.log_softmax(raw, dim=-1)
                return {"log_pi": lp, "v": torch.full((b,), 0.75, dtype=torch.float32, device=tokens.device)}

        ag_223 = GumbelSearchAgent(game, _Bias109Net(), torch.device("cpu"), budget_evals=1, use_proof_bounds=True)
        self.assertEqual(ag_223.select_action(st_223), 118)
        ag_223b = GumbelSearchAgent(game, _Bias109Net(), torch.device("cpu"), budget_evals=1, use_proof_bounds=True)
        self.assertEqual(ag_223b.select_actions_batch([st_223])[0], 118)
        ev_223 = GumbelOpeningEvaluator(ag_223b, budget_evals=1)
        v_223, r_223 = ev_223.evaluate(st_223)
        self.assertAlmostEqual(v_223, 1.0, places=5)
        self.assertEqual(r_223[0][0], 118)

        st_224 = game.state_from_moves(RULE_RENJU, replay_moves_r2(False))
        self.assertEqual(list(game.legal_actions(st_224)), [0])
        fe_224 = pgrm_core.FESearchForest(
            "gomoku15_multirule", [], [list(st_224)], [],
            np.full((1, 225), 0.75, dtype=np.float32).tobytes(),
            np.array([0.25], dtype=np.float32).tobytes(),
            0, 0.0, 1, 1, 0.1, 0.1, 1e-4, None,
        )
        _, fs_224, evals_224 = fe_224.finish()
        self.assertEqual(evals_224, 1)
        self.assertAlmostEqual(float(fs_224[0]), 0.0, places=5)
        v_224, r_224 = ev_223.evaluate(st_224)
        self.assertAlmostEqual(v_224, 0.0, places=5)
        self.assertEqual(r_224[0][0], 0)

        # P2-06: PlaceStage(count=3, box_radius=1, use_rif_db=True) obeys box_radius
        m3_rif_3x3 = ctrl.propose_initial_three(
            ev_tara_zero,
            RULE_RENJU,
            OpeningSpec("rif-3x3", (PlaceStage(count=3, box_radius=1, use_rif_db=True),)),
        )
        self.assertTrue(all(abs(sq // 15 - 7) <= 1 and abs(sq % 15 - 7) <= 1 for sq in m3_rif_3x3))

        # P1-05, P2-03, P2-04, P2-05: CLI / upgrade / empty-eval guards
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_r2 = td_p / "src_r2"
            src_r1 = td_p / "src_r1"
            dst_up = td_p / "dst_up"
            src_r2.mkdir()
            src_r1.mkdir()
            dst_up.mkdir()
            spec_s = _gm_ladder_spec()
            m_old = build_idea30_model(old_g, spec_s, pass_token_mode="legacy", value_bins=3)
            opt_old = torch.optim.AdamW(m_old.parameters(), lr=1e-4)
            swa_old = [p.detach().clone() for p in m_old.parameters()]

            # Round 2 source with _e64 and _swa
            ck2 = {"model": m_old.state_dict(), "optimizer": opt_old.state_dict(), "opt_group_param_counts": [sum(p.numel() for p in g["params"]) for g in opt_old.param_groups], "swa_params": swa_old, "swa_count": 3, "round": 2, "cum_evals": 64, "buf": {"size": 10}}
            torch.save(ck2, src_r2 / "gomoku15_t_resume.pt")
            torch.save(m_old.state_dict(), src_r2 / "gomoku15_t.pt")
            torch.save(m_old.state_dict(), src_r2 / "gomoku15_t_e64.pt")
            torch.save(m_old.state_dict(), src_r2 / "gomoku15_t_e64_swa.pt")
            (src_r2 / "gomoku15_t_meta.json").write_text(json.dumps({**spec_s, "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 3, "cum_nn_evals": 64, "milestone_records": {"64": {"swa_count": 3}}}), encoding="utf-8")

            # Round 1 source without _e64 or _swa
            ck1 = {"model": m_old.state_dict(), "optimizer": opt_old.state_dict(), "opt_group_param_counts": [sum(p.numel() for p in g["params"]) for g in opt_old.param_groups], "swa_count": 0, "round": 1, "cum_evals": 32, "buf": {"size": 5}}
            torch.save(ck1, src_r1 / "gomoku15_t_resume.pt")
            torch.save(m_old.state_dict(), src_r1 / "gomoku15_t.pt")
            torch.save(m_old.state_dict(), src_r1 / "gomoku15_t_e32.pt")
            (src_r1 / "gomoku15_t_meta.json").write_text(json.dumps({**spec_s, "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 32, "milestone_records": {"32": {"swa_count": 0}}}), encoding="utf-8")

            upgrade_checkpoint_dir(src_dir=src_r2, src_arm_tag="t", dst_dir=dst_up, dst_arm_tag="GM15_b3c320_allrules_s17", arm="GM15_b3c320")
            upgrade_checkpoint_dir(src_dir=src_r1, src_arm_tag="t", dst_dir=dst_up, dst_arm_tag="GM15_b3c320_allrules_s17", arm="GM15_b3c320")
            self.assertFalse((dst_up / "gomoku15_multirule_GM15_b3c320_allrules_s17_e64_swa.pt").exists())
            r_stale = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(dst_up),
                 "--milestone", "64", "--rapfi-weights", "swa", "--skip-rapfi", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_stale.returncode, 0)

            empty_eval = td_p / "empty_eval.json"
            empty_eval.write_text(json.dumps({"openings": []}), encoding="utf-8")
            from scripts.run_gomoku15_multirule_scale import load_rule_eval_moves
            with self.assertRaises(ValueError):
                load_rule_eval_moves(empty_eval)

            pb_ag = GumbelSearchAgent(game, build_idea30_model(game, ARM_SPECS["GM15_b3c320"], pass_token_mode="legacy", value_bins=3), torch.device("cpu"), budget_evals=1)
            with self.subTest(engine="Rapfi freestyle pairs"):
                if not RAPFI_AVAILABLE:
                    self.skipTest(RAPFI_REQUIRED)
                with RapfiGomocupPlayer(binary_path=RAPFI_BIN, rule=0, max_node=16) as rp:
                    res0 = play_paired_rapfi_multirule(pb_ag, rp, rule=RULE_FREESTYLE, openings_moves=[])
                    self.assertEqual(res0["elo_diff"], 0.0)

            # P2-04: relative --rapfi-bin resolves before running subprocess in parent dir
            rel_dir = td_p / "rel_rapfi"
            rel_dir.mkdir()
            mock_bin = rel_dir / "mock_rapfi"
            mock_bin.write_text("#!/bin/sh\nexit 42\n", encoding="utf-8")
            mock_bin.chmod(0o755)
            r_rel = run_script(
                [sys.executable, str(REPO / "scripts" / "gen_gomoku15_multirule_openings.py"),
                 "--rapfi-bin", "rel_rapfi/mock_rapfi"],
                cwd=str(td_p), capture_output=True, text=True,
            )
            self.assertNotEqual(r_rel.returncode, 0)
            self.assertNotIn("No such file or directory", r_rel.stderr + r_rel.stdout)
            self.assertIn("exit status 42", r_rel.stderr + r_rel.stdout)

            # P2-05: completed check must not swallow retroactive --milestones
            tiny_train_ops = td_p / "train_ops.json"
            tiny_train_ops.write_text(json.dumps({"openings": [{"rule": 2, "moves": [110, 0, 111, 1, 112, 2, 113, 3]}]}), encoding="utf-8")
            tdir = td_p / "train_ms"
            r_tr1 = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "train", "--arm", "GM15_b3c320", "--save-dir", str(tdir),
                 "--train-openings-file", str(tiny_train_ops), "--rounds", "1", "--stop-after-round", "1",
                 "--lr-total-rounds", "1", "--evals-per-round", "16", "--train-steps", "1", "--n-parallel-sp", "2",
                 "--n-evals-full", "2", "--eval-every", "1", "--checkpoint-every", "1", "--milestones", "8",
                 "--compile-eval", "off", "--compile-train", "off", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            del r_tr1
            r_tr2 = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "train", "--arm", "GM15_b3c320", "--save-dir", str(tdir),
                 "--train-openings-file", str(tiny_train_ops), "--rounds", "1", "--stop-after-round", "1",
                 "--lr-total-rounds", "1", "--evals-per-round", "16", "--train-steps", "1", "--n-parallel-sp", "2",
                 "--n-evals-full", "2", "--eval-every", "1", "--checkpoint-every", "1", "--milestones", "4",
                 "--compile-eval", "off", "--compile-train", "off", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_tr2.returncode, 0)
            self.assertIn("retroactively", (r_tr2.stderr + r_tr2.stdout).lower())

            # Recorded archived/deleted _e8.pt on completed directory skips cleanly via milestone_records (retroactive unrecorded still raises above)
            (tdir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e8.pt").unlink()
            r_tr3 = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "train", "--arm", "GM15_b3c320", "--save-dir", str(tdir),
                 "--train-openings-file", str(tiny_train_ops), "--rounds", "1", "--stop-after-round", "1",
                 "--lr-total-rounds", "1", "--evals-per-round", "16", "--train-steps", "1", "--n-parallel-sp", "2",
                 "--n-evals-full", "2", "--eval-every", "1", "--checkpoint-every", "1", "--milestones", "8",
                 "--compile-eval", "off", "--compile-train", "off", "--device", "cpu"],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertEqual(r_tr3.returncode, 0)
            self.assertIn("skipping completed", r_tr3.stdout)

            # R3-P1-01: upgrading baseline into dir containing baseline_exp preserves baseline_exp artifacts
            shared_dst = td_p / "shared_prefix"
            shared_dst.mkdir()
            upgrade_checkpoint_dir(src_dir=src_r2, src_arm_tag="t", dst_dir=shared_dst, dst_arm_tag="baseline_exp", arm="GM15_b3c320")
            upgrade_checkpoint_dir(src_dir=src_r1, src_arm_tag="t", dst_dir=shared_dst, dst_arm_tag="baseline", arm="GM15_b3c320")
            self.assertTrue((shared_dst / "gomoku15_multirule_baseline_exp_resume.pt").exists())
            self.assertTrue((shared_dst / "gomoku15_multirule_baseline_exp_e64_swa.pt").exists())

            # R3-P2-01: SwapStage & DeclareNStage respect downstream PlaceStage(box_radius) / MultiOfferStage(box_radius)
            ev_box_w4 = _AscZeroEval(lambda s: 0.8 if (game.piece_count(s) >= 5 and int((game.encode_tokens(s) % 3)[0]) != 0) else (-0.8 if game.piece_count(s) >= 5 else 0.0))
            _, _, mvs_bw4, info_bw4 = ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec("yama_box_w4", (PlaceStage(count=3, use_rif_db=True), DeclareNStage(min_n=2, max_n=2, declarer_role="prev_mover"), SwapStage(), PlaceStage(count=1, box_radius=1), MultiOfferStage())),
                eval_p1=ev_box_w4,
                eval_p2=ev_box_w4,
            )
            self.assertEqual(info_bw4["swap_branch"], "swap")
            self.assertTrue(abs(mvs_bw4[3] // 15 - 7) <= 1 and abs(mvs_bw4[3] % 15 - 7) <= 1)

            ev_box_b5 = _AscZeroEval(lambda s: 0.0 if game.piece_count(s) < 5 else (-0.8 if int((game.encode_tokens(s) % 3)[9]) != 0 else 0.8))
            _, _, mvs_bb5, info_bb5 = ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec("soo_box_b5", (PlaceStage(count=3, use_rif_db=True), SwapStage(), PlaceStage(count=1, balance_for_swap=True), DeclareNStage(min_n=1, max_n=8, declarer_role="prev_mover"), SwapStage(), MultiOfferStage(box_radius=2))),
                eval_p1=ev_box_b5,
                eval_p2=ev_box_b5,
            )
            self.assertEqual(info_bb5["swap_branch"], "swap")
            self.assertTrue(abs(mvs_bb5[-1] // 15 - 7) <= 2 and abs(mvs_bb5[-1] % 15 - 7) <= 2)

            # R3-P3-01: failed Rapfi startup cleans up stderr temp file
            orig_td = tempfile.tempdir
            tmp_log_dir = td_p / "rapfi_logs"
            tmp_log_dir.mkdir()
            tempfile.tempdir = str(tmp_log_dir)
            try:
                with self.assertRaises(FileNotFoundError):
                    RapfiGomocupPlayer(binary_path=td_p / "nonexistent_rapfi")
            finally:
                tempfile.tempdir = orig_td
            self.assertEqual(list(tmp_log_dir.glob("rapfi_err_*.log")), [])

            # R4-P2-01: MultiOfferStage.box_radius wins over wider DeclareNStage.offer_box_radius
            ev_conflict = _AscZeroEval(
                lambda s: 0.0
                if game.piece_count(s) < 5
                else (-0.9 if int((game.encode_tokens(s) % 3)[64]) != 0 else (-0.1 if int((game.encode_tokens(s) % 3)[65]) != 0 else 0.8))
            )
            _, _, mvs_cf, info_cf = ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec(
                    "soo_conflict_box",
                    (
                        PlaceStage(count=3, use_rif_db=True),
                        SwapStage(),
                        PlaceStage(count=1, balance_for_swap=True),
                        DeclareNStage(min_n=1, max_n=8, declarer_role="prev_mover", offer_box_radius=3),
                        SwapStage(),
                        MultiOfferStage(box_radius=2),
                    ),
                ),
                eval_p1=ev_conflict,
                eval_p2=ev_conflict,
            )
            self.assertEqual(info_cf["declared_n"], 1)
            self.assertEqual(info_cf["swap_branch"], "swap")
            self.assertTrue(abs(mvs_cf[-1] // 15 - 7) <= 2 and abs(mvs_cf[-1] % 15 - 7) <= 2)

            # R4-P2-02: strict_box=False falls back cleanly inside lookahead
            _, _, mvs_ns1, _ = ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec("yama_nonstrict", (PlaceStage(count=3, use_rif_db=True), DeclareNStage(min_n=2, max_n=2, declarer_role="prev_mover"), SwapStage(), PlaceStage(count=1, box_radius=0, strict_box=False), MultiOfferStage())),
                eval_p1=ev_tara_zero,
                eval_p2=ev_tara_zero,
            )
            self.assertEqual(len(mvs_ns1), 5)
            _, _, mvs_ns2, _ = ctrl.run_opening(
                rule=RULE_RENJU,
                op_rule=OpeningSpec("soo_nonstrict", (PlaceStage(count=3, use_rif_db=True), SwapStage(), PlaceStage(count=1, balance_for_swap=True), DeclareNStage(min_n=1, max_n=8, declarer_role="prev_mover"), SwapStage(), MultiOfferStage(box_radius=0, strict_box=False))),
                eval_p1=ev_tara_zero,
                eval_p2=ev_tara_zero,
            )
            self.assertEqual(len(mvs_ns2), 5)

            # Bradley-Terry global Elo ladder regression (synthetic 3-tier chain + sweep regularization + live multi-rule eval)
            from minimax_flow.idea30_kit import fit_bradley_terry_elo, update_milestone_ladder_file
            bt = fit_bradley_terry_elo(
                [
                    {"player_a": "e200", "player_b": "e100", "wins_a": 71, "draws": 0, "losses_a": 29},
                    {"player_a": "e300", "player_b": "e200", "wins_a": 71, "draws": 0, "losses_a": 29},
                    {"player_a": "e400", "player_b": "e300", "wins_a": 100, "draws": 0, "losses_a": 0},
                ],
                anchor_player="e100",
                anchor_elo=1000.0,
            )
            self.assertAlmostEqual(bt["e100"]["elo"], 1000.0, places=2)
            self.assertGreater(bt["e200"]["elo"], 1140.0)
            self.assertGreater(bt["e300"]["elo"], bt["e200"]["elo"] + 140.0)
            self.assertTrue(1400.0 < bt["e400"]["elo"] < 3000.0)

    def test_08_round2_audit_ladder_cli(self) -> None:
        from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_RENJU
        from minimax_flow.gomoku_external import play_paired_rapfi_multirule
        from minimax_flow.idea30_kit import fit_bradley_terry_elo

        game = Gomoku15MultiRuleGame()
        spec_s = _gm_ladder_spec()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lad_dir = td_p / "gm_ladder_cli"
            lad_data = td_p / "gm_ladder_data"
            lad_dir.mkdir()
            lad_data.mkdir()
            # Paired colors and real search exercise ladder bookkeeping with short, decisive games.
            ladder_openings = _GM_LADDER_OPENINGS
            _write_gm_ladder_data(lad_data)
            m_lad = build_idea30_model(game, spec_s, pass_token_mode="legacy", value_bins=3)
            for ms_val in (32, 64, 96):
                torch.save(m_lad.state_dict(), lad_dir / f"gomoku15_multirule_GM15_b3c320_allrules_s17_e{ms_val}.pt")
            (lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json").write_text(
                json.dumps({
                    **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 96,
                    "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}},
                }),
                encoding="utf-8",
            )
            out_lad = lad_dir / "eval_e96.json"
            r_lad = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "96", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_lad)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertIn("Multi-rule Bradley-Terry Elo", r_lad.stdout)
            ev96 = json.loads(out_lad.read_text(encoding="utf-8"))
            self.assertIn("e64", ev96["ladder"]["ratings"])
            self.assertIn("e96", ev96["ladder"]["ratings"])
            self.assertGreater(ev96["ladder"]["ratings"]["e96"]["elo_se"], 0.0)
            self.assertEqual(ev96["ladder"]["ratings"]["e32"]["elo_se"], 0.0)
            self.assertEqual(set(ev96["ladder"]["by_rule"].keys()), {"freestyle", "standard", "renju"})

            # First-principles checks: Newman BT dominance monotonicity, Idea30Arena ops hash isolation,
            # external paired_lcb95, per-rule paired stats with >=2 openings, and --milestone 0 auto-ladder.
            chain16 = [{"player_a": f"e{i+1}", "player_b": f"e{i}", "wins_a": 71, "draws": 0, "losses_a": 29} for i in range(1, 16)]
            bt0 = fit_bradley_terry_elo(chain16, anchor_player="e1", anchor_elo=1000.0)
            bt1 = fit_bradley_terry_elo(
                chain16 + [{"player_a": "e16", "player_b": "e1", "wins_a": 100, "draws": 0, "losses_a": 0}],
                anchor_player="e1",
                anchor_elo=1000.0,
            )
            self.assertGreaterEqual(bt1["e16"]["elo"], bt0["e16"]["elo"])
            self.assertEqual(bt1["e1"]["elo_se"], 0.0)
            self.assertGreater(bt1["e16"]["elo_se"], 0.0)

            from minimax_flow.idea30_kit import Idea30Arena
            arena_h = Idea30Arena(game, {"m": (m_lad, None), "r": (m_lad, None)}, torch.device("cpu"), arena_batch_size=4)
            k_f, rec_f, hit_f = arena_h.play_cached(
                "m", 2, "r", 2, [game.state_from_moves(RULE_FREESTYLE, [112, 97, 82, 0])], opening_seed=9501, max_considered_actions=16
            )
            k_r, rec_r, hit_r = arena_h.play_cached(
                "m", 2, "r", 2, [game.state_from_moves(RULE_RENJU, [112, 97, 82, 0])], opening_seed=9501, max_considered_actions=16
            )
            self.assertFalse(hit_f)
            self.assertFalse(hit_r)
            self.assertNotEqual(k_f, k_r)
            self.assertIn(k_f, arena_h.results)
            self.assertIn(k_r, arena_h.results)

            for r_id, r_nm in ((RULE_FREESTYLE, "freestyle"), (RULE_STANDARD, "standard"), (RULE_RENJU, "renju")):
                (lad_data / f"gomoku15_eval_{r_nm}_50.json").write_text(
                    json.dumps({"rule": r_id, "openings": [{"rule": r_id, "moves": moves} for moves in ladder_openings]}),
                    encoding="utf-8",
                )
            torch.save(m_lad.state_dict(), lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17.pt")
            out_m0 = lad_dir / "eval_m0.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_m0)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_m0 = json.loads(out_m0.read_text(encoding="utf-8"))
            self.assertEqual(ev_m0["eff_milestone"], 96)
            self.assertIn("paired_lcb95_vs_e64_renju", ev_m0["h2h_summary"]["cand_raw"])
            self.assertIn("renju", ev_m0["ladder"]["by_rule"])

            # Overshoot cum_nn_evals (99 > 96) with identical final weights deduplicates to eff_milestone=96 (no self-match)
            lad_json = lad_dir / "ladder_GM15_b3c320_allrules_s17.json"
            lad_before = lad_json.read_text(encoding="utf-8")
            (lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json").write_text(
                json.dumps({
                    **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 99,
                    "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}},
                }),
                encoding="utf-8",
            )
            out_m0_ov = lad_dir / "eval_m0_ov.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_m0_ov)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_ov = json.loads(out_m0_ov.read_text(encoding="utf-8"))
            self.assertEqual(ev_ov["eff_milestone"], 96)
            self.assertNotIn("vs_e96_m2", ev_ov["h2h_summary"]["cand_raw"])
            self.assertEqual(lad_json.read_text(encoding="utf-8"), lad_before)

            # Distinct final weights with --milestone 0 evaluate e99 without polluting ladder_*.json on disk
            with torch.no_grad():
                for prm in m_lad.parameters():
                    prm.add_(0.01)
                    break
            torch.save(m_lad.state_dict(), lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17.pt")
            out_m0_dist = lad_dir / "eval_m0_dist.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_m0_dist)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_dist = json.loads(out_m0_dist.read_text(encoding="utf-8"))
            self.assertEqual(ev_dist["eff_milestone"], 99)
            self.assertIn("e99", ev_dist["ladder"]["ratings"])
            self.assertEqual(lad_json.read_text(encoding="utf-8"), lad_before)
            self.assertNotIn("e99", json.loads(lad_json.read_text(encoding="utf-8"))["ratings"])

            class _FakeRapfi:
                rule = 0
                def new_game(self): self.used = set()
                def play_board_openings(self, moves):
                    self.used = set(moves)
                    for a in range(225):
                        if a not in self.used:
                            self.used.add(a)
                            return a
                    return 0
                def turn(self, mv):
                    self.used.add(mv)
                    for a in range(225):
                        if a not in self.used:
                            self.used.add(a)
                            return a
                    return 0
            # Verify external wrapper keys cleanly without needing subprocess binary
            res_ext = play_paired_rapfi_multirule(type("_A", (), {"select_action": lambda self, st: int(game.legal_actions(st)[0])})(), _FakeRapfi(), rule=RULE_FREESTYLE, openings_moves=[[112, 97, 82, 10], [112, 97, 82, 11]])
            self.assertEqual(len(res_ext["opening_scores"]), 2)
            self.assertIn("paired_se", res_ext)
            self.assertEqual(res_ext["pairs"], 2)
            self.assertIn("paired_lcb95", res_ext)
            self.assertIn("paired_lcb95_conservative", res_ext)

            # Codex Round-1 regressions:
            # 1) Small-sample bounded conservative LCB < 0.85 on 16/16 sweep + prior_games <= 0 rejected + exact opening_wdl_a
            from minimax_flow.idea30_kit import paired_stats_full
            ps16 = paired_stats_full([1.0] * 16)
            self.assertLess(float(ps16["paired_lcb95_conservative"]), 0.85)
            with self.assertRaises(ValueError):
                fit_bradley_terry_elo([{"player_a": "a", "player_b": "b", "wins_a": 10, "draws": 0, "losses_a": 0}], prior_games=0.0)

            # 2) First ladder build starting at 4th milestone (e32, e64, e96, e128): e32 stays connected anchor across global & by_rule!
            torch.save(m_lad.state_dict(), lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128.pt")
            # Also drop an unrecorded orphan e120.pt to verify it is ignored
            torch.save(m_lad.state_dict(), lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e120.pt")
            lad_json.unlink()
            (lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json").write_text(
                json.dumps({
                    **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128,
                    "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}},
                }),
                encoding="utf-8",
            )
            out_128 = lad_dir / "eval_e128.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_128)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev128 = json.loads(out_128.read_text(encoding="utf-8"))
            self.assertEqual(ev128["ladder"]["anchor_player"], "e32")
            self.assertEqual(ev128["ladder"]["n_components"], 1)
            self.assertIn("e32", ev128["ladder"]["ratings"])
            self.assertNotIn("e120", ev128["ladder"]["ratings"])
            self.assertEqual(ev128["ladder"]["by_rule"]["renju"]["anchor_player"], "e32")
            self.assertEqual(ev128["ladder"]["by_rule"]["renju"]["n_components"], 1)

            # 3) Switching budget archives old suite matches instead of mixing games
            out_128_b4 = lad_dir / "eval_e128_b4.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "4",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_128_b4)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev128_b4 = json.loads(out_128_b4.read_text(encoding="utf-8"))
            self.assertTrue(len(ev128_b4["ladder"].get("archived_matches", [])) > 0)
            self.assertEqual(ev128_b4["ladder"]["ratings"]["e128"]["games"], ev128["ladder"]["ratings"]["e128"]["games"])

            # 4) --out-file refusing ladder overwrite, swa_count>0 with auto failing, and corrupt ladder JSON failing
            r_ow = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--skip-rapfi",
                 "--device", "cpu", "--out-file", str(lad_json)],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_ow.returncode, 0)
            lad_corrupt = lad_json.with_name(lad_json.name)
            lad_saved = lad_json.read_text(encoding="utf-8")
            lad_corrupt.write_text("{corrupt", encoding="utf-8")
            r_cor = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(lad_dir / "eval_cor.json")],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_cor.returncode, 0)
            self.assertEqual(lad_json.read_text(encoding="utf-8"), "{corrupt")
            lad_json.write_text(lad_saved, encoding="utf-8")

            (lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json").write_text(
                json.dumps({
                    **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 3, "cum_nn_evals": 128,
                    "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 3}},
                }),
                encoding="utf-8",
            )
            r_swa_miss = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--rapfi-weights", "auto",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(lad_dir / "eval_swa_miss.json")],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_swa_miss.returncode, 0)

            # Codex Round-2 regressions (P1-A..E & P2-A..F):
            # P1-E: Distribution-free Hoeffding LCB <= true mean 0.0031875 on Bernoulli(0.051) outlier and < 0.85 on 16/16 sweep
            ps_out = paired_stats_full([0.0] * 15 + [1.0])
            self.assertLessEqual(float(ps_out["paired_lcb95_conservative"]), 0.0031875)
            self.assertLess(float(ps16["paired_lcb95_conservative"]), 0.70)
            self.assertLess(float(ev128["h2h_summary"]["cand_raw"]["paired_lcb95_vs_e96"]), 0.85)

            # Restore swa_count=0 meta and verify P2-E (--milestone -1), P1-C (empty {} & cum=0), P1-B (suite_id=None), P1-D (eval report schema), P2-C (symlink), P2-F (rule mismatch / 6-in-a-row)
            meta_128_0 = {
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128,
                "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}},
            }
            meta_fp_g = lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json"
            meta_fp_g.write_text(json.dumps(meta_128_0), encoding="utf-8")

            r_neg = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "-1", "--skip-rapfi", "--device", "cpu",
                 "--out-file", str(lad_dir / "eval_neg.json")],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_neg.returncode, 0)

            meta_fp_g.write_text(json.dumps({**meta_128_0, "milestone_records": {}}), encoding="utf-8")
            self.assertNotEqual(run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "120", "--skip-rapfi", "--device", "cpu",
                 "--out-file", str(lad_dir / "eval_emp.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)
            meta_no_mr = {k: v for k, v in meta_128_0.items() if k != "milestone_records"}
            meta_no_mr["cum_nn_evals"] = 0
            meta_fp_g.write_text(json.dumps(meta_no_mr), encoding="utf-8")
            self.assertNotEqual(run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "120", "--skip-rapfi", "--device", "cpu",
                 "--out-file", str(lad_dir / "eval_c0.json")],
                cwd=str(REPO), capture_output=True, text=True,
            ).returncode, 0)
            meta_fp_g.write_text(json.dumps(meta_128_0), encoding="utf-8")

            from minimax_flow.idea30_kit import paths_refer_to_same_target, update_milestone_ladder_file
            sym_lad = lad_dir / "ladder_alias.json"
            sym_lad.symlink_to(lad_json)
            self.assertTrue(paths_refer_to_same_target(sym_lad, lad_json))
            with self.assertRaises(ValueError):
                update_milestone_ladder_file(lad_json, [{"player_a": "e128", "player_b": "e96", "wins_a": 1, "draws": 0, "losses_a": 1}], suite_id=None)

            # P1-D: Eval report JSON at ladder_fp rejected without overwriting
            lad_saved2 = lad_json.read_text(encoding="utf-8")
            rep_blob = out_128.read_text(encoding="utf-8")
            lad_json.write_text(rep_blob, encoding="utf-8")
            r_sch = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(lad_dir / "eval_sch.json")],
                cwd=str(REPO), capture_output=True, text=True,
            )
            self.assertNotEqual(r_sch.returncode, 0)
            self.assertEqual(lad_json.read_text(encoding="utf-8"), rep_blob)
            lad_json.write_text(lad_saved2, encoding="utf-8")

            # P2-F: Cross-rule mismatch and Freestyle 6-in-a-row terminal check
            from scripts.run_gomoku15_multirule_scale import load_rule_eval_moves
            bad_rule_fp = lad_dir / "bad_rule.json"
            bad_rule_fp.write_text(json.dumps({"rule": RULE_STANDARD, "openings": [{"rule": RULE_STANDARD, "moves": [110, 0, 111, 2, 112, 4, 114, 6, 115, 8, 113]}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_rule_eval_moves(bad_rule_fp, expected_rule=RULE_FREESTYLE)
            bad_overline_fp = lad_dir / "bad_overline.json"
            bad_overline_fp.write_text(json.dumps({"openings": [{"moves": [110, 0, 111, 2, 112, 4, 114, 6, 115, 8, 113]}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_rule_eval_moves(bad_overline_fp, expected_rule=RULE_FREESTYLE)

            # P1-A: A(m=2) -> B(m=4) after deleting e32.pt -> return to A(m=2) keeps anchor_player=="e32"
            e32_fp = lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e32.pt"
            e32_bytes = e32_fp.read_bytes()
            e32_fp.unlink()
            out_b4_2 = lad_dir / "eval_e128_b4_2.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "6",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_b4_2)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(out_b4_2.read_text(encoding="utf-8"))["ladder"]["anchor_player"], "e64")
            out_a2_back = lad_dir / "eval_e128_a2_back.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_a2_back)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_back = json.loads(out_a2_back.read_text(encoding="utf-8"))
            self.assertEqual(ev_back["ladder"]["anchor_player"], "e32")
            self.assertEqual(ev_back["ladder"]["by_rule"]["renju"]["anchor_player"], "e32")

            # P1-C(2): Removing "64" from milestone_records archives stale e64 rows and removes e64 from ratings
            meta_no64 = {
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128,
                "milestone_records": {"32": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}},
            }
            meta_fp_g.write_text(json.dumps(meta_no64), encoding="utf-8")
            out_no64 = lad_dir / "eval_no64.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_no64)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_no64 = json.loads(out_no64.read_text(encoding="utf-8"))
            self.assertNotIn("e64", ev_no64["ladder"]["ratings"])
            self.assertTrue(len(ev_no64["ladder"].get("archived_matches", [])) > 0)

            # P2-D: Disconnected component {e96, e128} vs {e32, e64} -> n_components==2, delta_vs_prev is None, [disconnected] printed
            e32_fp.write_bytes(e32_bytes)
            lad_json.unlink()
            meta_fp_g.write_text(json.dumps(meta_128_0), encoding="utf-8")
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "64", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(lad_dir / "eval_64_only.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            e32_fp.unlink()
            (lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e64.pt").unlink()
            r_disc = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(lad_dir / "eval_disc.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            self.assertIn("[disconnected]", r_disc.stdout)
            ev_disc = json.loads((lad_dir / "eval_disc.json").read_text(encoding="utf-8"))
            self.assertEqual(ev_disc["ladder"]["n_components"], 2)
            lb_disc = {row["player"]: row for row in ev_disc["ladder"]["leaderboard"]}
            self.assertIsNone(lb_disc["e96"]["delta_vs_prev"])
            self.assertFalse(lb_disc["e96"]["connected_to_anchor"])

            # P2-A: Independent raw/SWA naming & single-milestone SWA comparison
            sd_128 = torch.load(lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128.pt", map_location="cpu", weights_only=True)
            sd_diff = {k: (v + 0.05 if v.is_floating_point() and k == next(iter(sd_128)) else v) for k, v in sd_128.items()}
            # Drop an orphan e96_swa.pt while 96 has swa_count=0; save real e128_swa.pt with swa_count=3
            torch.save(sd_128, lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e96_swa.pt")
            torch.save(sd_128, lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128_swa.pt")
            torch.save(sd_diff, lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17.pt")
            torch.save(sd_128, lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_swa.pt")
            meta_fp_g.write_text(json.dumps({
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 3, "cum_nn_evals": 130,
                "milestone_records": {"96": {"swa_count": 0}, "128": {"swa_count": 3}},
            }), encoding="utf-8")
            lad_json.unlink()
            out_p2a_1 = lad_dir / "eval_p2a_1.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_p2a_1)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_p2a_1 = json.loads(out_p2a_1.read_text(encoding="utf-8"))
            self.assertIn("e130", ev_p2a_1["ladder"]["ratings"])
            self.assertIn("e128_swa", ev_p2a_1["ladder"]["ratings"])
            self.assertNotIn("e130_swa", ev_p2a_1["ladder"]["ratings"])
            self.assertNotIn("e96_swa", ev_p2a_1["ladder"]["ratings"])

            # Single-milestone (e128 only): raw == e128 and swa != e128_swa -> e128_final_swa plays vs e128
            (lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e96.pt").unlink()
            torch.save(sd_128, lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17.pt")
            torch.save(sd_diff, lad_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_swa.pt")
            meta_fp_g.write_text(json.dumps({
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 3, "cum_nn_evals": 128,
                "milestone_records": {"128": {"swa_count": 3}},
            }), encoding="utf-8")
            out_p2a_2 = lad_dir / "eval_p2a_2.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(lad_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_p2a_2)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_p2a_2 = json.loads(out_p2a_2.read_text(encoding="utf-8"))
            self.assertIn("e128", ev_p2a_2["ladder"]["ratings"])
            self.assertIn("e128_final_swa", ev_p2a_2["ladder"]["ratings"])

            # test_08b and test_08c rebuild these inputs on their own; the suite ids they compute
            # must be the ones the real evaluations above reported.
            self.assertEqual(_gm_ladder_suite_id(lad_data, 2), ev_back["ladder"]["suite_id"])
            self.assertEqual(_gm_ladder_suite_id(lad_data, 6), json.loads(out_b4_2.read_text(encoding="utf-8"))["ladder"]["suite_id"])

    def test_08b_round3_closure_regressions(self) -> None:
        """Codex round-3 closure regressions (R3-1..R3-6) of the milestone ladder, from the inputs test_08 ends with."""
        with tempfile.TemporaryDirectory() as td:
            spec_s, lad_dir, lad_data, sd_128, sd_diff, suite_a_id, suite_b_id = _gm_ladder_closure_inputs(Path(td))
            # Codex Round-3 closure regressions (R3-1..R3-6) in isolated subdir
            r3_dir = lad_dir / "r3_sub"
            r3_dir.mkdir(exist_ok=True)
            for m_k in (32, 64, 96, 128):
                torch.save(sd_128, r3_dir / f"gomoku15_multirule_GM15_b3c320_allrules_s17_e{m_k}.pt")
            torch.save(sd_diff, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128_swa.pt")
            r3_meta = r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json"
            r3_lad = r3_dir / "ladder_GM15_b3c320_allrules_s17.json"
            meta_r3_all = {
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 3, "cum_nn_evals": 128,
                "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 3}},
            }
            r3_meta.write_text(json.dumps(meta_r3_all), encoding="utf-8")

            # Seed legacy v2 ledger with archived Suite A (anchor e32) + Clopper-Pearson values + active Suite B (anchor e64)
            r3_lad.write_text(json.dumps({
                "suite_id": suite_b_id,
                "anchor_player": "e64",
                "anchor_elo": 1000.0,
                "matches": [
                    {
                        "player_a": "e128", "player_b": "e64", "budget": 6, "suite_id": suite_b_id,
                        "wins_a": 1, "draws": 0, "losses_a": 1,
                        "by_rule": {"freestyle": {"wins_a": 1, "draws": 0, "losses_a": 1}},
                    }
                ],
                "archived_matches": [
                    {
                        "match_id": "e64__vs__e32__m2", "player_a": "e64", "player_b": "e32",
                        "budget": 2, "suite_id": suite_a_id,
                        "wins_a": 32, "draws": 0, "losses_a": 0, "pairs": 16,
                        "paired_lcb95_conservative": 0.8292502770,
                        "by_rule": {"renju": {"wins_a": 32, "draws": 0, "losses_a": 0, "paired_lcb95_conservative": 0.8292502770}},
                    },
                    {
                        "match_id": "e96__vs__e64__m2", "player_a": "e96", "player_b": "e64",
                        "budget": 2, "suite_id": suite_a_id,
                        "wins_a": 2, "draws": 0, "losses_a": 30, "pairs": 16,
                        "paired_lcb95_conservative": 0.0032006977,
                        "by_rule": {"renju": {"wins_a": 2, "draws": 0, "losses_a": 30, "paired_lcb95_conservative": 0.0032006977}},
                    },
                ],
            }), encoding="utf-8")

            # R3-1 & R3-3: delete e32.pt and run Suite A -> anchor stays e32 (global & by_rule) + legacy rows recomputed to Hoeffding!
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e32.pt").unlink()
            out_r3_1 = r3_dir / "eval_r3_1.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r3_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_r3_1)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r3_1 = json.loads(out_r3_1.read_text(encoding="utf-8"))
            self.assertEqual(ev_r3_1["ladder"]["anchor_player"], "e32")
            self.assertEqual(ev_r3_1["ladder"]["by_rule"]["renju"]["anchor_player"], "e32")
            rm_by_id = {r["match_id"]: r for r in ev_r3_1["ladder"]["matches"]}
            self.assertLess(float(rm_by_id["e64__vs__e32__m2"]["paired_lcb95_conservative"]), 0.70)
            self.assertLess(float(rm_by_id["e64__vs__e32__m2"]["by_rule"]["renju"]["paired_lcb95_conservative"]), 0.70)
            self.assertEqual(float(rm_by_id["e96__vs__e64__m2"]["paired_lcb95_conservative"]), 0.0)

            # R3-5: Remove e128.pt while keeping e128_swa.pt -> final_swa == e128_swa at cum=130 resolves to e128_swa (not e130_swa)
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128.pt").unlink()
            torch.save(sd_128, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17.pt")
            torch.save(sd_diff, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_swa.pt")
            r3_meta.write_text(json.dumps({**meta_r3_all, "cum_nn_evals": 130}), encoding="utf-8")
            out_r3_5a = r3_dir / "eval_r3_5a.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r3_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_r3_5a)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r3_5a = json.loads(out_r3_5a.read_text(encoding="utf-8"))
            self.assertIn("e128_swa", ev_r3_5a["ladder"]["ratings"])
            self.assertNotIn("e130_swa", ev_r3_5a["ladder"]["ratings"])

            # R3-5 single-milestone: only e128 exists, final_raw==e128 & final_swa==e128_swa (!= e128) -> evaluates e128_swa vs e128
            torch.save(sd_128, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128.pt")
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e64.pt").unlink()
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e96.pt").unlink()
            r3_lad.unlink()
            r3_meta.write_text(json.dumps({**meta_r3_all, "milestone_records": {"128": {"swa_count": 3}}}), encoding="utf-8")
            out_r3_5b = r3_dir / "eval_r3_5b.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r3_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_r3_5b)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r3_5b = json.loads(out_r3_5b.read_text(encoding="utf-8"))
            self.assertIn("e128", ev_r3_5b["ladder"]["ratings"])
            self.assertIn("e128_swa", ev_r3_5b["ladder"]["ratings"])

            # R3-2 & R3-6: Revoke sole opponent when new_matches==[] cleans disk ladder, and ephemeral m0 at cum=128 never resurrects archived e128/e96
            for mk_r, sd_r in ((32, sd_128), (64, sd_128), (96, sd_128), (128, sd_diff)):
                torch.save(sd_r, r3_dir / f"gomoku15_multirule_GM15_b3c320_allrules_s17_e{mk_r}.pt")
            r3_meta.write_text(json.dumps({
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128,
                "milestone_records": {"64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}},
            }), encoding="utf-8")
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r3_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(r3_dir / "eval_r3_seed.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            # Revoke 64 & 96, keep only 128 in milestone_records, delete 64.pt & 96.pt -> new_matches==[], yet disk ladder cleans e64/e96!
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e64.pt").unlink()
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e96.pt").unlink()
            r3_meta.write_text(json.dumps({
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128,
                "milestone_records": {"128": {"swa_count": 0}},
            }), encoding="utf-8")
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r3_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(r3_dir / "eval_r3_2.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            disk_after_r3_2 = json.loads(r3_lad.read_text(encoding="utf-8"))
            self.assertEqual(disk_after_r3_2["ratings"], {})
            self.assertTrue(len(disk_after_r3_2.get("archived_matches", [])) > 0)

            # Now simulate R3-6: active {32, 64}, archived {e128 vs e96}, remove e96.pt, run --milestone 0 cum=128 with distinct final_raw
            r3_lad.write_text(json.dumps({
                "suite_id": suite_a_id,
                "anchor_player": "e32",
                "anchor_elo": 1000.0,
                "matches": [
                    {
                        "match_id": "e64__vs__e32__m2", "player_a": "e64", "player_b": "e32",
                        "budget": 2, "suite_id": suite_a_id, "wins_a": 1, "draws": 0, "losses_a": 1,
                        "by_rule": {"freestyle": {"wins_a": 1, "draws": 0, "losses_a": 1}},
                    }
                ],
                "archived_matches": [
                    {
                        "match_id": "e128__vs__e96__m2", "player_a": "e128", "player_b": "e96",
                        "budget": 2, "suite_id": suite_a_id, "wins_a": 2, "draws": 0, "losses_a": 0,
                        "by_rule": {"freestyle": {"wins_a": 2, "draws": 0, "losses_a": 0}},
                    }
                ],
            }), encoding="utf-8")
            torch.save(sd_128, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e32.pt")
            torch.save(sd_128, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e64.pt")
            (r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_e128.pt").unlink()
            torch.save(sd_diff, r3_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17.pt")
            r3_meta.write_text(json.dumps({
                **spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128,
                "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}},
            }), encoding="utf-8")
            out_r3_6 = r3_dir / "eval_r3_6.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r3_dir),
                 "--data-dir", str(lad_data), "--milestone", "0", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_r3_6)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r3_6 = json.loads(out_r3_6.read_text(encoding="utf-8"))
            self.assertIn("e128_final", ev_r3_6["ladder"]["ratings"])
            self.assertNotIn("e128", ev_r3_6["ladder"]["ratings"])
            self.assertNotIn("e96", ev_r3_6["ladder"]["ratings"])

    def test_08c_round4_closure_regressions(self) -> None:
        """Codex round-4 closure regressions (R4-1a, R4-1b, R4-2) of the milestone ladder, from the inputs test_08 ends with."""
        with tempfile.TemporaryDirectory() as td:
            spec_s, lad_dir, lad_data, sd_128, sd_diff, suite_a_id, suite_b_id = _gm_ladder_closure_inputs(Path(td))
            # Codex Round-4 closure regressions (R4-1a, R4-1b, R4-2)
            # R4-1a: Foreign seed s11 report in same dir must not override s17's archived anchor e32
            r4_dir = lad_dir / "r4_sub"
            r4_dir.mkdir(exist_ok=True)
            for mk_4 in (64, 96, 128):
                torch.save(sd_128, r4_dir / f"gomoku15_multirule_GM15_b3c320_allrules_s17_e{mk_4}.pt")
            r4_meta = r4_dir / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json"
            r4_lad = r4_dir / "ladder_GM15_b3c320_allrules_s17.json"
            r4_meta.write_text(json.dumps({**spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128, "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}}}), encoding="utf-8")
            (r4_dir / "eval_GM15_b3c320_allrules_s11_m128.json").write_text(json.dumps({"ladder": {"suite_id": suite_a_id, "anchor_player": "e64", "by_rule": {"renju": {"anchor_player": "e64"}}}}), encoding="utf-8")
            r4_lad.write_text(json.dumps({
                "suite_id": suite_b_id, "anchor_player": "e64", "anchor_elo": 1000.0,
                "matches": [{"player_a": "e128", "player_b": "e64", "budget": 6, "suite_id": suite_b_id, "wins_a": 1, "draws": 0, "losses_a": 1, "by_rule": {"renju": {"wins_a": 1, "draws": 0, "losses_a": 1}}}],
                "archived_matches": [
                    {"match_id": "e64__vs__e32__m2", "player_a": "e64", "player_b": "e32", "budget": 2, "suite_id": suite_a_id, "wins_a": 1, "draws": 0, "losses_a": 1, "by_rule": {"renju": {"wins_a": 1, "draws": 0, "losses_a": 1}}},
                    {"match_id": "e96__vs__e64__m2", "player_a": "e96", "player_b": "e64", "budget": 2, "suite_id": suite_a_id, "wins_a": 1, "draws": 0, "losses_a": 1, "by_rule": {"renju": {"wins_a": 1, "draws": 0, "losses_a": 1}}},
                ],
            }), encoding="utf-8")
            out_r4_1a = r4_dir / "eval_GM15_b3c320_allrules_s17_r4_1a.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r4_dir),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_r4_1a)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r4_1a = json.loads(out_r4_1a.read_text(encoding="utf-8"))
            self.assertEqual(ev_r4_1a["ladder"]["anchor_player"], "e32")
            self.assertEqual(ev_r4_1a["ladder"]["by_rule"]["renju"]["anchor_player"], "e32")

            # R4-1b: Archived Suite A only had e96 vs e64 (original anchor e64), no report on disk, newly supplied e32.pt must not shift anchor to e32
            r4_b = lad_dir / "r4_b_sub"
            r4_b.mkdir(exist_ok=True)
            for mk_4 in (32, 64, 96, 128):
                torch.save(sd_128, r4_b / f"gomoku15_multirule_GM15_b3c320_allrules_s17_e{mk_4}.pt")
            (r4_b / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json").write_text(json.dumps({**spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128, "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}}}), encoding="utf-8")
            (r4_b / "ladder_GM15_b3c320_allrules_s17.json").write_text(json.dumps({
                "suite_id": suite_b_id, "anchor_player": "e64", "anchor_elo": 1000.0,
                "matches": [{"player_a": "e128", "player_b": "e64", "budget": 6, "suite_id": suite_b_id, "wins_a": 1, "draws": 0, "losses_a": 1}],
                "archived_matches": [{"match_id": "e96__vs__e64__m2", "player_a": "e96", "player_b": "e64", "budget": 2, "suite_id": suite_a_id, "wins_a": 1, "draws": 0, "losses_a": 1, "by_rule": {"renju": {"wins_a": 1, "draws": 0, "losses_a": 1}}}],
            }), encoding="utf-8")
            r_r4_1b = run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r4_b),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(r4_b / "eval_r4_1b.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r4_1b = json.loads((r4_b / "eval_r4_1b.json").read_text(encoding="utf-8"))
            self.assertEqual(ev_r4_1b["ladder"]["anchor_player"], "e64")
            self.assertEqual(ev_r4_1b["ladder"]["by_rule"]["renju"]["anchor_player"], "e64")
            self.assertIn("[ladder:notice]", r_r4_1b.stdout)

            # R4-2: Revoke e64, swap e64.pt weights, re-register e64 -> stale archived e64 rows are invalidated & replayed matching fresh control
            from minimax_flow.idea30_kit import compute_file_sha256
            r4_2 = lad_dir / "r4_2_sub"
            r4_2.mkdir(exist_ok=True)
            for mk_4 in (32, 96, 128):
                torch.save(sd_128, r4_2 / f"gomoku15_multirule_GM15_b3c320_allrules_s17_e{mk_4}.pt")
            e64_p = r4_2 / "gomoku15_multirule_GM15_b3c320_allrules_s17_e64.pt"
            torch.save(sd_diff, e64_p)
            sha_weak64 = compute_file_sha256(e64_p)
            sha_32_v = compute_file_sha256(r4_2 / "gomoku15_multirule_GM15_b3c320_allrules_s17_e32.pt")
            sha_96_v = compute_file_sha256(r4_2 / "gomoku15_multirule_GM15_b3c320_allrules_s17_e96.pt")
            (r4_2 / "ladder_GM15_b3c320_allrules_s17.json").write_text(json.dumps({
                "suite_id": suite_a_id, "anchor_player": "e32", "anchor_elo": 1000.0,
                "matches": [
                    {"match_id": "e64__vs__e32__m2", "player_a": "e64", "player_b": "e32", "sha_a": sha_weak64, "sha_b": sha_32_v, "budget": 2, "suite_id": suite_a_id, "wins_a": 0, "draws": 0, "losses_a": 12, "by_rule": {"freestyle": {"wins_a": 0, "draws": 0, "losses_a": 4}, "standard": {"wins_a": 0, "draws": 0, "losses_a": 4}, "renju": {"wins_a": 0, "draws": 0, "losses_a": 4}}},
                    {"match_id": "e96__vs__e64__m2", "player_a": "e96", "player_b": "e64", "sha_a": sha_96_v, "sha_b": sha_weak64, "budget": 2, "suite_id": suite_a_id, "wins_a": 12, "draws": 0, "losses_a": 0, "by_rule": {"freestyle": {"wins_a": 4, "draws": 0, "losses_a": 0}, "standard": {"wins_a": 4, "draws": 0, "losses_a": 0}, "renju": {"wins_a": 4, "draws": 0, "losses_a": 0}}},
                ],
            }), encoding="utf-8")
            r4_2_meta = r4_2 / "gomoku15_multirule_GM15_b3c320_allrules_s17_meta.json"
            r4_2_meta.write_text(json.dumps({**spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128, "milestone_records": {"32": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}}}), encoding="utf-8")
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r4_2),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(r4_2 / "eval_rev.json")],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            torch.save(sd_128, e64_p)
            sha_strong64 = compute_file_sha256(e64_p)
            r4_2_meta.write_text(json.dumps({**spec_s, "game": "gomoku15_multirule", "pass_token_mode": "legacy", "value_bins": 3, "swa_count": 0, "cum_nn_evals": 128, "milestone_records": {"32": {"swa_count": 0}, "64": {"swa_count": 0}, "96": {"swa_count": 0}, "128": {"swa_count": 0}}}), encoding="utf-8")
            out_r4_2 = r4_2 / "eval_rereg.json"
            run_script(
                [sys.executable, str(REPO / "scripts" / "run_gomoku15_multirule_scale.py"),
                 "--mode", "eval", "--arm", "GM15_b3c320", "--save-dir", str(r4_2),
                 "--data-dir", str(lad_data), "--milestone", "128", "--ladder-eval-m", "2",
                 "--skip-rapfi", "--device", "cpu", "--out-file", str(out_r4_2)],
                cwd=str(REPO), capture_output=True, text=True, check=True,
            )
            ev_r4_2 = json.loads(out_r4_2.read_text(encoding="utf-8"))
            r4_m = {r["match_id"]: r for r in ev_r4_2["ladder"]["matches"]}
            self.assertEqual(r4_m["e64__vs__e32__m2"]["sha_a"], sha_strong64)
            self.assertEqual(r4_m["e64__vs__e32__m2"]["score_a"], 0.5)
            self.assertEqual(r4_m["e96__vs__e64__m2"]["sha_b"], sha_strong64)
            self.assertEqual(r4_m["e96__vs__e64__m2"]["score_a"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
