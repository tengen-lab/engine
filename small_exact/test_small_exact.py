"""Unit & parity tests for small_exact games, exact minimax solver, and Python Gumbel search mirror."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_LAB_ROOT = Path(__file__).resolve().parents[1]
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from minimax_flow.games import GAMES, Go9Game  # noqa: E402
from minimax_flow.model import BoardTransformer  # noqa: E402
import minimax_flow.pb_bvw as pb_mod  # noqa: E402
from minimax_flow.pb_bvw import PBBVWConfig, gumbel_search_batch, train_gumbel_az  # noqa: E402
from scripts.run_go9_wave_a6 import A6_SPECS, _build_cfg  # noqa: E402
from small_exact.games_small import Go3Game, make_small_game  # noqa: E402
from small_exact.measure_exact import (  # noqa: E402
    evaluate_against_exact,
    measure_fixed_point_gap,
    measure_proactive_pass_grad_loops,
)
from small_exact.py_gumbel import python_gumbel_search_batch  # noqa: E402
from small_exact.run_small_exact import aggregate_results, run_single_job  # noqa: E402
from small_exact.solver import plain_minimax_depth, solve_exact, verify_bellman  # noqa: E402


def test_known_exact_games_and_bellman() -> None:
    expected = [
        ("ttt", 5478, 4520, 0.0),
        ("hexapawn3", None, None, -1.0),
        ("hexapawn4", 13855, 8077, 1.0),
        ("othello4", 58533, 53651, -1.0),
        ("four", 161029, 134289, 0.0),
    ]
    for spec, exp_tot, exp_nonterm, exp_root in expected:
        g = make_small_game(spec)
        sol = solve_exact(g)
        assert sol.root_value == exp_root, f"{spec}: got {sol.root_value}, expected {exp_root}"
        if exp_tot is not None:
            assert sol.total_states == exp_tot, f"{spec}: total {sol.total_states} != {exp_tot}"
        if exp_nonterm is not None:
            assert len(sol.non_term_states) == exp_nonterm
        checked = verify_bellman(g, sol)
        assert checked == sol.total_states


def test_go3_rules_exact_solver_and_independent_oracle() -> None:
    g16 = make_small_game("go3_m16")
    assert isinstance(g16, Go3Game)
    sol16 = solve_exact(g16)
    assert sol16.total_states == 439454
    assert len(sol16.non_term_states) == 335106
    assert sol16.root_value == 1.0
    assert verify_bellman(g16, sol16) == sol16.total_states

    # Voluntary pass helper parity with Go9Game
    s0 = g16.initial_state()
    m0 = g16.legal_mask(s0)
    assert g16.is_voluntary_end_step(s0, g16.pass_action, m0) is True
    assert g16.is_voluntary_end_step(s0, 4, m0) is False

    # Independent plain minimax check on shallow endgame subtrees (depth <= 5)
    tested_shallow = 0
    for st in sol16.non_term_states:
        if sol16.dist[st] <= 4 and tested_shallow < 40:
            v_plain = plain_minimax_depth(g16, st, depth=5)
            if v_plain is not None:
                assert v_plain == sol16.v_star[st]
                tested_shallow += 1
    assert tested_shallow >= 20

    # Under komi=9.0, empty 3x3 board is exact 0.0 draw iff Black plays center (4); corners & pass lose (-1.0)
    gk9 = make_small_game("go3_k9")
    sol9 = solve_exact(gk9)
    assert sol9.root_value == 0.0
    q0 = sol9.q_star[gk9.initial_state()]
    assert float(q0[4]) == 0.0
    assert float(q0[gk9.pass_action]) == -1.0
    for corner in (0, 2, 6, 8):
        assert float(q0[corner]) == -1.0

    # Max moves 18 benchmark check (535,083 states)
    g18 = make_small_game("go3")
    sol18 = solve_exact(g18, one_side_cap=10000)
    assert sol18.total_states == 535083
    assert len(sol18.non_term_states) == 405010
    assert sol18.root_value == 1.0
    assert len(sol18.opt_reachable_nonterm) > 100


def test_small_game_real_train_paths(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    for spec in ("go3_m16", "four"):
        game = make_small_game(spec)
        variants = [
            ("v0", dict(n_evals_fast=1, p_full_search=0.25, value_target_mode="mix50")),
            ("v1_katago", dict(n_evals_fast=4, fast_search_add_gumbel=False, p_full_search=0.25, value_target_mode="mix50")),
            ("v2_trunc", dict(n_evals_fast=1, p_full_search=0.25, value_target_mode="truncate_fast_boot")),
            ("v2_td", dict(n_evals_fast=1, p_full_search=0.25, value_target_mode="td_lambda_full")),
            ("v3_allfull", dict(n_evals_fast=1, p_full_search=1.0, value_target_mode="mix50")),
        ]
        for tag, extra in variants:
            cfg = PBBVWConfig(
                arch="u_auto_gate_v23",
                d_model=32,
                n_heads=2,
                depth=2,
                pos_mode="edge_dist",
                cond_mode="sc_ada",
                cond_start_layer=1,
                d_inner_override=16,
                ffn_hidden_override=32,
                n_evals_full=8,
                max_considered_actions=8,
                n_parallel_sp=4,
                node_batch_size=8,
                td_batch_size=0,
                td_batch_trajs=0,
                value_loss_weight=0.35,
                intra_tree_policy=True,
                two_fold_replay=True,
                value_bins=3,
                pass_token_mode="cls",
                lr=5e-4,
                compile_eval=False,
                compile_train=False,
                **extra,
            )
            sub = tmp_path / f"{spec}_{tag}"
            sub.mkdir(parents=True, exist_ok=True)
            res = train_gumbel_az(
                game,
                cfg,
                seed=7,
                rounds=2,
                evals_per_round=128,
                train_steps_per_round=2,
                device=dev,
                save_dir=sub,
                arm_name=tag,
                eval_every=1,
                checkpoint_every=0,
                resume=False,
            )
            assert res["cum_nn_evals"] >= 128
            assert np.isfinite(res["history"][-1]["train_loss"])


def verify_rust_python_parity(device: torch.device = torch.device("cpu")) -> None:
    """Assert numerical parity between RustGumbelForest and PythonGumbelForest on Othello8 & Go9."""
    assert pb_mod.HAS_RUST and pb_mod.pgrm_core is not None, "pgrm_core Rust extension required for parity test"
    for gname in ("othello8", "go9"):
        game = Go9Game(max_moves=160, komi=7.0) if gname == "go9" else GAMES[gname]
        model = BoardTransformer(
            game,
            d_model=64,
            n_heads=2,
            depth=3,
            arch="u_auto_gate_v23",
            value_bins=3,
            pass_token_mode="cls",
            pos_mode="edge_dist",
            d_outer_override=64,
            d_inner_override=32,
            n_heads_override=2,
            ffn_hidden_override=64,
            cond_mode="sc_ada",
            cond_start_layer=1,
        ).to(device).eval()
        # Generate 6 diverse shallow states
        rng = np.random.default_rng(123)
        roots = [game.initial_state()]
        st = game.initial_state()
        for _ in range(5):
            acts = game.legal_actions(st)
            st = game.step(st, int(rng.choice(acts)))
            roots.append(st)

        for add_g in (True, False):
            for use_pb in (False, True):
                kls_r, kls_p = [], []
                intra_r, intra_p = {}, {}
                best_r, pi_r, vm_r, vr_r, lw_r, ev_r, dh_r = gumbel_search_batch(
                    game,
                    roots,
                    model,
                    device,
                    n_evals_per_root=8,
                    max_considered_actions=8,
                    add_gumbel=add_g,
                    use_proof_bounds=use_pb,
                    use_dag=False,
                    return_stats=True,
                    seed=42,
                    out_kl_surprise=kls_r,
                    out_intra=intra_r,
                    intra_min_visits=1,
                    intra_scale_mode="prop",
                    intra_seed=777,
                )
                best_p, pi_p, vm_p, vr_p, lw_p, ev_p, dh_p = python_gumbel_search_batch(
                    game,
                    roots,
                    model,
                    device,
                    forward_fn=pb_mod._forward_model,
                    n_evals_per_root=8,
                    max_considered_actions=8,
                    add_gumbel=add_g,
                    use_proof_bounds=use_pb,
                    use_dag=False,
                    return_stats=True,
                    seed=42,
                    out_kl_surprise=kls_p,
                    out_intra=intra_p,
                    intra_min_visits=1,
                    intra_scale_mode="prop",
                    intra_seed=777,
                )
                assert best_r == best_p, f"{gname} add_g={add_g} pb={use_pb}: {best_r} != {best_p}"
                assert ev_r == ev_p
                assert dh_r == dh_p == 0
                assert max(abs(a - b) for a, b in zip(vm_r, vm_p)) < 1e-5
                assert max(abs(a - b) for a, b in zip(lw_r, lw_p)) < 1e-5
                assert max(float(np.max(np.abs(a - b))) for a, b in zip(pi_r, pi_p)) < 1e-5
                assert np.array_equal(intra_r["visits"], intra_p["visits"])
                assert np.max(np.abs(intra_r["weights"] - intra_p["weights"])) < 1e-5
                assert np.max(np.abs(intra_r["pis"] - intra_p["pis"])) < 1e-5


def test_exact_measures_runner_and_a6_defaults(tmp_path: Path) -> None:
    """Verify exact metrics, gradient-loop decomposition, fixed-point bias, runner & A6 default CLI hooks."""
    default_cfg = _build_cfg(A6_SPECS["U_auto_v23_wide_sc_16m"], lr_total_rounds=512)
    assert default_cfg.n_evals_fast == 1
    assert default_cfg.fast_search_add_gumbel is False
    assert default_cfg.value_target_mode == "mix50"
    assert default_cfg.promote_voluntary_end_fast is False

    draws = pb_mod._compute_consistent_traj_draws(
        1.0,
        [True, True, True],
        [0.4, 0.3, 0.2],
        mode="truncate_fast_boot",
    )
    assert np.allclose(draws, np.array([0.5, 0.5, 0.5], dtype=np.float32))
    draws_cut = pb_mod._compute_consistent_traj_draws(
        1.0,
        [True, False, True],
        [0.4, 0.25, 0.2],
        mode="truncate_fast_boot",
    )
    assert np.allclose(draws_cut, np.array([0.25, 0.5, 0.5], dtype=np.float32))

    # End-to-end 2-round runner smoke + aggregation on go3_m16 and four
    out_d = tmp_path / "runner_smoke"
    g3 = make_small_game("go3_m16")
    sol3 = solve_exact(g3, one_side_cap=1024)
    for arm in ("arm0_base", "arm1_fast4", "arm2_trunc"):
        fp = run_single_job(
            game_spec="go3_m16",
            arm=arm,
            seed=1,
            out_dir=out_d,
            rounds=2,
            evals_per_round=128,
            train_steps=2,
            n_parallel_sp=8,
            eval_every_rounds=1,
            grad_every_rounds=2,
            n_fp_trajs=12,
            n_uniform_eval=64,
            device_str="cpu",
            sol=sol3,
        )
        assert fp.exists()
    agg3 = aggregate_results(out_d, "go3_m16")
    assert agg3.exists()

    g4 = make_small_game("four")
    sol4 = solve_exact(g4, one_side_cap=1024)
    fp4 = run_single_job(
        game_spec="four",
        arm="arm0_base",
        seed=1,
        out_dir=out_d,
        rounds=2,
        evals_per_round=128,
        train_steps=2,
        n_parallel_sp=8,
        eval_every_rounds=2,
        grad_every_rounds=2,
        n_fp_trajs=12,
        n_uniform_eval=64,
        device_str="cpu",
        sol=sol4,
    )
    assert fp4.exists()
    agg4 = aggregate_results(out_d, "four")
    assert agg4.exists()

    # Direct standalone check on gradient-loop + fixed-point measurement helpers
    from minimax_flow.pb_bvw import RootReplayBuffer

    cfg3 = PBBVWConfig(
        arch="u_auto_gate_v23",
        d_model=32,
        n_heads=2,
        depth=2,
        pos_mode="edge_dist",
        cond_mode="sc_ada",
        cond_start_layer=1,
        d_inner_override=16,
        ffn_hidden_override=32,
        n_evals_full=8,
        max_considered_actions=8,
        value_bins=3,
        pass_token_mode="cls",
        intra_tree_policy=True,
        two_fold_replay=True,
        field_balance_mode="interface_fixed",
        field_grad_target=0.035,
    )
    m3 = BoardTransformer(
        g3, d_model=32, n_heads=2, depth=2, arch="u_auto_gate_v23",
        value_bins=3, pass_token_mode="cls", pos_mode="edge_dist",
        d_outer_override=32, d_inner_override=16, n_heads_override=2,
        ffn_hidden_override=32, cond_mode="sc_ada", cond_start_layer=1,
    )
    ev3 = evaluate_against_exact(
        g3, sol3, m3, cfg3, torch.device("cpu"),
        uniform_states=sol3.sample_uniform(32, seed=1),
        one_side_states=list(sol3.one_side_opt_nonterm[:32]),
        eval_search_evals=4,
    )
    assert "uniform" in ev3 and "subopt_first_pass_pi_prior" in ev3["uniform"]
    fp3 = measure_fixed_point_gap(g3, sol3, m3, cfg3, torch.device("cpu"), n_trajs=6, seed=9)
    assert fp3["fp_n_full_positions"] > 0

    buf = RootReplayBuffer(64, g3.n_cells, g3.n_actions, store_intra=True)
    sts = sol3.sample_uniform(32, seed=2)
    buf.add_batch(
        np.stack([g3.encode_tokens(s) for s in sts], axis=0).astype(np.uint8),
        np.stack([g3.legal_mask(s) for s in sts], axis=0).astype(bool),
        np.full((32, g3.n_actions), 1.0 / g3.n_actions, dtype=np.float32),
        np.zeros((32,), dtype=np.float32),
        np.zeros((32, g3.n_cells), dtype=np.uint8),
        intra_tokens=np.stack([g3.encode_tokens(s) for s in sts], axis=0).astype(np.uint8),
        intra_masks=np.stack([g3.legal_mask(s) for s in sts], axis=0).astype(bool),
        intra_pis=np.full((32, g3.n_actions), 1.0 / g3.n_actions, dtype=np.float32),
        intra_ws=np.ones((32,), dtype=np.float32),
        traj_id=np.arange(1, 33, dtype=np.int64),
    )
    gl3 = measure_proactive_pass_grad_loops(
        g3, sol3, m3, buf, cfg3, torch.device("cpu"), probe_states=sts, n_batches=2, batch_size=16, seed=3
    )
    assert gl3["supported"] is True and "field_eff" in gl3 and np.isfinite(gl3["root_pi"]["push"])


if __name__ == "__main__":
    import tempfile

    test_known_exact_games_and_bellman()
    test_go3_rules_exact_solver_and_independent_oracle()
    with tempfile.TemporaryDirectory() as td:
        test_small_game_real_train_paths(Path(td) / "paths")
        test_exact_measures_runner_and_a6_defaults(Path(td) / "measures")
    if pb_mod.HAS_RUST and pb_mod.pgrm_core is not None:
        verify_rust_python_parity()
        print("SMALL_EXACT_AND_RUST_PARITY_PASSED")
    else:
        print("SMALL_EXACT_LOCAL_PASSED (no pgrm_core)")
