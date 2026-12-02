"""Run PGRM Gate L3 (Proof-Graph Transformer M=1->8->16) & Large-AZ baselines.

Usage:
    python -m minimax_flow.run_pgrm_l3 --mode c54 --load-dir l2v2_artifacts --records records
    python -m minimax_flow.run_pgrm_l3 --mode othello6 --load-dir l2v2_artifacts --records records
    python -m minimax_flow.run_pgrm_l3 --mode az_large --games c54 --records records
    python -m minimax_flow.run_pgrm_l3 --mode compare_az --load-dir l3_artifacts --records records
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import record
from minimax_flow.arena import AlphaBetaAgent, PolicyAgent, generate_diverse_openings, play_paired_match
from minimax_flow.conservation import Trajectory
from minimax_flow.games import GAMES, Game
from minimax_flow.model import BoardTransformer
from minimax_flow.proof_graph import ProofGraphAgent, ProofGraphNet, grow_proof_graph, train_proof_graph
from minimax_flow.run_stage0 import _device_label, _provenance
from minimax_flow.solver import (
    EvalSet,
    build_eval_set,
    eval_reference_baselines,
    evaluate_search_policy,
    solve_exact,
)
from minimax_flow.train import ArmConfig, run_arm


LAB = Path(__file__).resolve().parents[1]
TRACK_L3 = "pgrm-gate-l3"
DEFAULT_SEEDS = [17, 43, 97]

RULE_L3_C54 = (
    "Gate L3（证明图推理缩放 · c54）：同一模型权重下 M=1 -> 8 -> 16 着法失分单调下降，"
    "且 M=16 在失分或错判率上不劣于同底座 16-eval PUCT 搜索。"
)
RULE_L3_O6 = (
    "Gate L3（证明图推理缩放 · othello6）：同一权重下 PG(M=16) 胜 PG(M=1) > 55%、"
    "胜 PG(M=8) > 50%，且同底座 16-eval 正面交锋 PG(M=16) 胜 PUCT(16) > 52%。"
)


def declare_l3_track(root: Path, device_label: str) -> None:
    path = root / "tracks"
    path.mkdir(parents=True, exist_ok=True)
    labels = {
        "pg_m1_move_regret": "证明图 M=1（纯网络）256态均匀深抽样着法失分",
        "pg_m8_move_regret": "证明图 M=8（同权重）256态均匀深抽样着法失分",
        "pg_m16_move_regret": "证明图 M=16（同权重）256态均匀深抽样着法失分",
        "puct_m16_move_regret": "同底座 16-eval 手工 PUCT 搜索着法失分",
        "fe_m16_move_regret": "同底座 16-eval Free-Energy 搜索着法失分",
        "pg_m1_val_err": "证明图 M=1（纯网络）错判率",
        "pg_m16_val_err": "证明图 M=16（同权重）错判率",
        "puct_m16_val_err": "同底座 16-eval PUCT 参考错判率",
        "pg16_vs_pg1_score": "同权重证明图 PG(M=16) 对战 PG(M=1) 得分率",
        "pg16_vs_pg8_score": "同权重证明图 PG(M=16) 对战 PG(M=8) 得分率",
        "pg8_vs_pg1_score": "同权重证明图 PG(M=8) 对战 PG(M=1) 得分率",
        "pg16_vs_puct16_score": "同底座 16-eval：PG(M=16) 对战 PUCT-MCTS(16) 得分率",
        "pg16_vs_fe16_score": "同底座 16-eval：PG(M=16) 对战 FE-Search(16) 得分率",
        "pg16_vs_ab3_score": "PG(M=16) 对战无启发 AlphaBeta(depth=3) 得分率",
        "az_large_pure_regret": "大预算 AZ 末轮纯网络着法失分",
        "az_large_pure_err": "大预算 AZ 末轮纯网络错判率",
        "az_large_puct16_regret": "大预算 AZ 末轮 16-eval PUCT 搜索着法失分",
        "az_large_vs_ab3_score": "大预算 AZ (16-eval PUCT) 对战 AlphaBeta(depth=3) 得分率",
        "pgrm16_vs_az_large16_score": "完整 PGRM(L1+L2v2+L3, M=16) 换先对阵大预算 AZ(16-eval) 得分率",
        "pgrm1_vs_az_large16_score": "PGRM(M=1 纯网络) 换先对阵大预算 AZ(16-eval) 得分率",
    }
    record._write_json(path / f"{TRACK_L3}.json", {
        "id": TRACK_L3,
        "title": "PGRM Gate L3 · 证明图自注意力推理缩放与大预算 AlphaZero 正面对比",
        "description": "在过线底座上训练 ProofGraphNet，验证同权重下 M=1->8->16 单调涨棋、击败同底座 16-eval 手工 PUCT，并与大预算充分训练 AlphaZero 正面交锋。",
        "device": device_label,
        "budget": {"value": 3, "unit": "独立种子 × 严格同节点预算 M=16"},
        "metric": {
            "key": "pg_m16_move_regret",
            "label": labels["pg_m16_move_regret"],
            "unit": "分",
            "direction": "lower",
        },
        "labels": labels,
        "noise": None,
    })


def _load_trajs_from_npz(game: Game, path: Path) -> list[Trajectory]:
    data = np.load(path)
    tokens = data["tokens"]
    actions = data["actions"]
    lengths = data["lengths"]
    terms = data["terminal_vals"]
    trajs: list[Trajectory] = []
    offset = 0
    for idx, length in enumerate(lengths):
        l_int = int(length)
        act_slice = actions[offset:offset + l_int].astype(np.int64)
        offset += l_int
        # Reconstruct legal masks along the stored sequence from initial_state
        s = game.initial_state()
        toks_list = []
        msks_list = []
        for a in act_slice:
            toks_list.append(game.encode_tokens(s))
            msks_list.append(game.legal_mask(s))
            s = game.step(s, int(a))
        trajs.append(Trajectory(
            tokens=np.stack(toks_list, axis=0),
            legal_masks=np.stack(msks_list, axis=0),
            actions=act_slice,
            terminal_val=float(terms[idx]),
        ))
    return trajs


def _collect_fresh_l2_trajs(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    smoke: bool = False,
    seed: int = 17,
) -> list[Trajectory]:
    from minimax_flow.train import _play_nosearch_games

    n_evals = 1600 if smoke else 16000
    n_parallel = 8 if smoke else 32
    trajs, _ = _play_nosearch_games(
        game, model, device, eval_budget=n_evals, tau_play=0.25,
        rng=np.random.default_rng(seed), n_parallel=n_parallel,
    )
    return trajs


def _get_or_train_base(
    game: Game,
    game_name: str,
    seed: int,
    device: torch.device,
    *,
    load_dir: Path | None,
    smoke: bool,
    truth: dict[tuple[int, int], int] | None,
    eval_set: EvalSet | None,
) -> tuple[torch.nn.Module, list[Trajectory], list[Trajectory]]:
    pt_path = (load_dir / f"{game_name}_pgrm_l2_s{seed}.pt") if load_dir else None
    npz_path = (load_dir / f"{game_name}_adv_wins_s{seed}.npz") if load_dir else None
    if pt_path is not None and pt_path.exists():
        base_model = BoardTransformer(game, d_model=64, n_heads=4, depth=4).to(device)
        base_model.load_state_dict(torch.load(pt_path, map_location=device, weights_only=True))
        base_model.eval()
        adv_wins = _load_trajs_from_npz(game, npz_path) if (npz_path is not None and npz_path.exists()) else []
        trajs = _collect_fresh_l2_trajs(game, base_model, device, smoke=smoke, seed=seed + 500)
        return base_model, trajs, adv_wins

    # Fallback: train pgrm_l2 fresh
    rounds = 4 if smoke else (28 if game_name == "c54" else 40)
    ev_r = 640 if smoke else (4800 if game_name == "c54" else 6400)
    steps = 10 if smoke else 200
    res = run_arm(
        game, truth, eval_set, ArmConfig(arm="pgrm_l2", field_weight=0.05),
        seed=seed, rounds=rounds, evals_per_round=ev_r, train_steps_per_round=steps,
        device=device, eval_every=max(2, rounds // 2),
    )
    return res["model"], res["trajectories"], res["adv_win_trajectories"]


@torch.no_grad()
def _eval_proof_graph_on_evalset(
    game: Game,
    base_model: torch.nn.Module,
    pg_net: ProofGraphNet,
    eval_set: EvalSet,
    device: torch.device,
    *,
    budget_evals: int,
    n_states: int = 256,
    tau: float = 0.025,
) -> dict[str, float]:
    m = min(n_states, len(eval_set.states))
    idxs = np.linspace(0, len(eval_set.states) - 1, num=m, dtype=int).tolist()
    regrets = []
    errs = []
    opt_hits = 0
    for idx in idxs:
        s = eval_set.states[idx]
        _, ro, used = grow_proof_graph(
            game, base_model, pg_net, s, device, budget_evals=budget_evals, tau=tau, expand_temp=0.0,
        )
        assert used <= budget_evals
        act = int(ro["Q"].argmax().item())
        v_pred = float(ro["v"].item())
        pred_cls = 1.0 if v_pred > 0.33 else (-1.0 if v_pred < -0.33 else 0.0)
        errs.append(1.0 if pred_cls != float(eval_set.truth_v[idx]) else 0.0)
        best_q = int(eval_set.truth_v[idx])
        got_q = eval_set.child_truth_qs[idx][act]
        regrets.append(best_q - got_q)
        if got_q == best_q:
            opt_hits += 1
    return {
        "move_regret": float(np.mean(regrets)),
        "val_err": float(np.mean(errs)),
        "opt_move_acc": float(opt_hits / max(1, len(idxs))),
    }


class _PUCTAgent:
    """Clean arena wrapper for az_search_batch (standard PUCT MCTS)."""

    def __init__(self, game: Game, model: torch.nn.Module, device: torch.device, *, n_evals: int = 16, tau_model: float = 1.0) -> None:
        self.game = game
        self.model = model
        self.device = device
        self.n_evals = n_evals
        self.tau_model = tau_model
        self._cache: dict[tuple[int, int], int] = {}

    @torch.no_grad()
    def select_action(self, state: tuple[int, int]) -> int:
        from minimax_flow.search import az_search_batch

        cached = self._cache.get(state)
        if cached is not None:
            return cached
        acts = self.game.legal_actions(state)
        if len(acts) == 1:
            act = int(acts[0])
            self._cache[state] = act
            return act
        pis, _ = az_search_batch(
            self.game, [state], self.model, self.device,
            n_evals_per_root=self.n_evals, leaves_per_step=1, add_noise=False, tau_model=self.tau_model,
        )
        act = int(np.argmax(pis[0]))
        self._cache[state] = act
        return act


def run_l3_c54(
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    load_dir: Path | None,
    save_dir: Path | None,
    smoke: bool,
) -> dict:
    game = GAMES["c54"]
    pg_steps = 8 if smoke else 600
    n_eval_states = 32 if smoke else 256
    rid = "pgrm-l3-c54"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title="5×4 重力四子棋 · PGRM Gate L3 证明图缩放验证",
        track=TRACK_L3,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change="在过线底座上训练 ProofGraphNet，验证同权重下 M=1->8->16 单调降失分，并与同底座 16-eval PUCT / FE 搜索对比。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2402.04494", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"mode": "c54", "pg_steps": pg_steps, "smoke": smoke})
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game)
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026)
    per_seed = []

    run.stage("training")
    for idx_s, seed in enumerate(seeds):
        base_model, trajs, adv_wins = _get_or_train_base(
            game, "c54", seed, device, load_dir=load_dir, smoke=smoke, truth=truth, eval_set=eval_set,
        )
        pg_net = ProofGraphNet(d_model=64, n_heads=4, tree_layers=2).to(device)
        tr_info = train_proof_graph(
            game, base_model, pg_net, trajs, adv_wins, device,
            steps=pg_steps, batch_graphs=8 if smoke else 16, max_budget=16, seed=seed + 700,
        )
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(pg_net.state_dict(), save_dir / f"c54_pg_net_s{seed}.pt")
            torch.save(base_model.state_dict(), save_dir / f"c54_pg_base_s{seed}.pt")

        m1 = _eval_proof_graph_on_evalset(game, base_model, pg_net, eval_set, device, budget_evals=1, n_states=n_eval_states)
        m8 = _eval_proof_graph_on_evalset(game, base_model, pg_net, eval_set, device, budget_evals=8, n_states=n_eval_states)
        m16 = _eval_proof_graph_on_evalset(game, base_model, pg_net, eval_set, device, budget_evals=16, n_states=n_eval_states)
        puct16 = evaluate_search_policy(game, base_model, eval_set, device, mode="az", n_evals_per_root=16, n_states=n_eval_states)
        fe16 = evaluate_search_policy(game, base_model, eval_set, device, mode="fe", n_evals_per_root=16, n_states=n_eval_states, tau=0.025)
        per_seed.append({
            "seed": seed, "train": tr_info, "pg_m1": m1, "pg_m8": m8, "pg_m16": m16,
            "puct_m16": puct16, "fe_m16": fe16,
        })
        run.progress(idx_s + 1, len(seeds), "种子")
        print(
            f"[l3:c54] seed={seed} M1={m1['move_regret']:.4f}(err={m1['val_err']:.4f}) -> "
            f"M8={m8['move_regret']:.4f}(err={m8['val_err']:.4f}) -> "
            f"M16={m16['move_regret']:.4f}(err={m16['val_err']:.4f}) | "
            f"PUCT16={puct16['search_move_regret']:.4f} FE16={fe16['search_move_regret']:.4f}",
            flush=True,
        )

    run.stage("evaluating")
    r1 = float(np.mean([x["pg_m1"]["move_regret"] for x in per_seed]))
    r8 = float(np.mean([x["pg_m8"]["move_regret"] for x in per_seed]))
    r16 = float(np.mean([x["pg_m16"]["move_regret"] for x in per_seed]))
    rpuct = float(np.mean([x["puct_m16"]["search_move_regret"] for x in per_seed]))
    rfe = float(np.mean([x["fe_m16"]["search_move_regret"] for x in per_seed]))
    e1 = float(np.mean([x["pg_m1"]["val_err"] for x in per_seed]))
    e16 = float(np.mean([x["pg_m16"]["val_err"] for x in per_seed]))

    metrics = {
        "pg_m1_move_regret": r1,
        "pg_m8_move_regret": r8,
        "pg_m16_move_regret": r16,
        "puct_m16_move_regret": rpuct,
        "fe_m16_move_regret": rfe,
        "pg_m1_val_err": e1,
        "pg_m16_val_err": e16,
    }
    mono = (r16 <= r8 <= r1) and (r16 < r1)
    beat_puct = (r16 <= rpuct)
    decision = "inconclusive" if smoke else ("pass" if (mono and beat_puct) else "fail")
    record._write_json(Path(run.dir) / "details.json", {"mode": "c54", "per_seed": per_seed})
    elapsed = perf_counter() - t0
    note = f"同权重着法失分 M1={r1:.4f} -> M8={r8:.4f} -> M16={r16:.4f} vs 同底座 PUCT16={rpuct:.4f} / FE16={rfe:.4f}；错判率 {e1:.4f}->{e16:.4f}"
    run.finish(metrics, seconds=elapsed, cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s。", verdict={"decision": decision, "note": note, "rule": RULE_L3_C54})
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_l3_othello6(
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    load_dir: Path | None,
    save_dir: Path | None,
    smoke: bool,
) -> dict:
    game = GAMES["othello6"]
    pg_steps = 8 if smoke else 600
    n_openings = 5 if smoke else 50
    rid = "pgrm-l3-othello6"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title="6×6 黑白棋 · PGRM Gate L3 证明图缩放与对阵 PUCT 验证",
        track=TRACK_L3,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change="在过线底座上训练 ProofGraphNet，验证同权重下 M=1->8->16 胜率递升，并正面交锋同底座 16-eval PUCT / FE / AlphaBeta。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2402.04494", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"mode": "othello6", "pg_steps": pg_steps, "n_openings": n_openings, "smoke": smoke})
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    openings = generate_diverse_openings(game, n_openings, plies=4, seed=2026)
    ab3 = AlphaBetaAgent(game, depth=3)
    matches: dict[str, list[dict]] = {
        "pg16_vs_pg1": [], "pg16_vs_pg8": [], "pg8_vs_pg1": [],
        "pg16_vs_puct16": [], "pg16_vs_fe16": [], "pg16_vs_ab3": [],
    }
    per_seed_train = []

    run.stage("training")
    for idx_s, seed in enumerate(seeds):
        base_model, trajs, adv_wins = _get_or_train_base(
            game, "othello6", seed, device, load_dir=load_dir, smoke=smoke, truth=None, eval_set=None,
        )
        pg_net = ProofGraphNet(d_model=64, n_heads=4, tree_layers=2).to(device)
        tr_info = train_proof_graph(
            game, base_model, pg_net, trajs, adv_wins, device,
            steps=pg_steps, batch_graphs=8 if smoke else 16, max_budget=16, seed=seed + 700,
        )
        per_seed_train.append({"seed": seed, "train": tr_info})
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(pg_net.state_dict(), save_dir / f"othello6_pg_net_s{seed}.pt")
            torch.save(base_model.state_dict(), save_dir / f"othello6_pg_base_s{seed}.pt")

        pg1 = ProofGraphAgent(game, base_model, pg_net, device, budget_evals=1)
        pg8 = ProofGraphAgent(game, base_model, pg_net, device, budget_evals=8)
        pg16 = ProofGraphAgent(game, base_model, pg_net, device, budget_evals=16)
        puct16 = _PUCTAgent(game, base_model, device, n_evals=16, tau_model=0.025)
        fe16 = PolicyAgent(game, base_model, device, tau=0.025, search_evals=16)

        matches["pg16_vs_pg1"].append({"seed": seed, **play_paired_match(game, pg16, pg1, openings)})
        matches["pg16_vs_pg8"].append({"seed": seed, **play_paired_match(game, pg16, pg8, openings)})
        matches["pg8_vs_pg1"].append({"seed": seed, **play_paired_match(game, pg8, pg1, openings)})
        matches["pg16_vs_puct16"].append({"seed": seed, **play_paired_match(game, pg16, puct16, openings)})
        matches["pg16_vs_fe16"].append({"seed": seed, **play_paired_match(game, pg16, fe16, openings)})
        matches["pg16_vs_ab3"].append({"seed": seed, **play_paired_match(game, pg16, ab3, openings)})

        run.progress(idx_s + 1, len(seeds), "种子")
        print(
            f"[l3:othello6] seed={seed} pg16_vs_1={matches['pg16_vs_pg1'][-1]['score_a']:.3f} "
            f"pg16_vs_8={matches['pg16_vs_pg8'][-1]['score_a']:.3f} "
            f"pg8_vs_1={matches['pg8_vs_pg1'][-1]['score_a']:.3f} "
            f"vs_puct16={matches['pg16_vs_puct16'][-1]['score_a']:.3f} "
            f"vs_fe16={matches['pg16_vs_fe16'][-1]['score_a']:.3f} "
            f"vs_ab3={matches['pg16_vs_ab3'][-1]['score_a']:.3f}",
            flush=True,
        )

    run.stage("evaluating")

    def _agg(k: str) -> float:
        items = matches[k]
        g_tot = sum(x["games"] for x in items)
        pts = sum(x["wins_a"] + 0.5 * x["draws"] for x in items)
        return float(pts / max(1, g_tot))

    metrics = {
        "pg16_vs_pg1_score": _agg("pg16_vs_pg1"),
        "pg16_vs_pg8_score": _agg("pg16_vs_pg8"),
        "pg8_vs_pg1_score": _agg("pg8_vs_pg1"),
        "pg16_vs_puct16_score": _agg("pg16_vs_puct16"),
        "pg16_vs_fe16_score": _agg("pg16_vs_fe16"),
        "pg16_vs_ab3_score": _agg("pg16_vs_ab3"),
    }
    ok = (
        metrics["pg16_vs_pg1_score"] > 0.55
        and metrics["pg16_vs_pg8_score"] > 0.50
        and metrics["pg16_vs_puct16_score"] > 0.52
    )
    decision = "inconclusive" if smoke else ("pass" if ok else "fail")
    record._write_json(Path(run.dir) / "details.json", {"mode": "othello6", "train": per_seed_train, "matches": matches})
    elapsed = perf_counter() - t0
    note = (
        f"缩放 M16 vs M1={metrics['pg16_vs_pg1_score']*100:.1f}% / M16 vs M8={metrics['pg16_vs_pg8_score']*100:.1f}% / M8 vs M1={metrics['pg8_vs_pg1_score']*100:.1f}%；"
        f"vs PUCT16={metrics['pg16_vs_puct16_score']*100:.1f}% / vs FE16={metrics['pg16_vs_fe16_score']*100:.1f}% / vs AB3={metrics['pg16_vs_ab3_score']*100:.1f}%"
    )
    run.finish(metrics, seconds=elapsed, cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s。", verdict={"decision": decision, "note": note, "rule": RULE_L3_O6})
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_az_large(
    game_name: str,
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    save_dir: Path | None,
    smoke: bool,
) -> dict:
    game = GAMES[game_name]
    if smoke:
        b = {"rounds": 4, "evals_per_round": 640, "train_steps": 10, "eval_every": 2}
    elif game_name == "c54":
        b = {"rounds": 96, "evals_per_round": 8400, "train_steps": 200, "eval_every": 12}
    else:
        b = {"rounds": 60, "evals_per_round": 12800, "train_steps": 200, "eval_every": 15}

    rid = f"pgrm-az-large-{game_name}"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title=f"{game.title} · 大预算充分收敛 AlphaZero 基准",
        track=TRACK_L3,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="baseline",
        change=f"大预算 az_fixed（tau=1.0, leaves=1, 去早轮过拟合）共 {b['rounds']*b['evals_per_round']} 前向评估/种子，配合 16-eval PUCT 评测。",
        idea="idea-0022",
        sources=["arxiv-1712.01815", "arxiv-2402.04494"],
    )
    prov = _provenance(device, seeds, {"mode": "az_large", "budget": b, "smoke": smoke})
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game) if game_name == "c54" else None
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026) if truth is not None else None
    openings = generate_diverse_openings(game, 5 if smoke else 50, plies=4, seed=2026) if game_name == "othello6" else []
    ab3 = AlphaBetaAgent(game, depth=3) if game_name == "othello6" else None

    per_seed = []
    run.stage("training")
    for idx_s, seed in enumerate(seeds):
        res = run_arm(
            game, truth, eval_set, ArmConfig(arm="az_fixed"),
            seed=seed, rounds=b["rounds"], evals_per_round=b["evals_per_round"],
            train_steps_per_round=b["train_steps"], device=device, eval_every=b["eval_every"],
        )
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(res["model"].state_dict(), save_dir / f"{game_name}_az_large_s{seed}.pt")
        row: dict = {"seed": seed, "history": res["history"]}
        if game_name == "c54":
            assert eval_set is not None
            row["puct16"] = evaluate_search_policy(game, res["model"], eval_set, device, mode="az", n_evals_per_root=16, n_states=32 if smoke else 256)
        else:
            assert ab3 is not None
            ag = _PUCTAgent(game, res["model"], device, n_evals=16, tau_model=1.0)
            row["vs_ab3"] = play_paired_match(game, ag, ab3, openings)
        per_seed.append(row)
        run.progress(idx_s + 1, len(seeds), "种子")
        print(f"[az_large:{game_name}] seed={seed} done row={row.get('puct16') or row.get('vs_ab3')}", flush=True)

    run.stage("evaluating")
    metrics: dict[str, float] = {}
    if game_name == "c54":
        metrics["az_large_pure_regret"] = float(np.mean([x["history"][-1]["move_regret"] for x in per_seed]))
        metrics["az_large_pure_err"] = float(np.mean([x["history"][-1]["val_class_err"] for x in per_seed]))
        metrics["az_large_puct16_regret"] = float(np.mean([x["puct16"]["search_move_regret"] for x in per_seed]))
        note = f"纯网络失分={metrics['az_large_pure_regret']:.4f} 错判={metrics['az_large_pure_err']:.4f}；16-eval PUCT 失分={metrics['az_large_puct16_regret']:.4f}"
    else:
        metrics["az_large_vs_ab3_score"] = float(np.mean([x["vs_ab3"]["score_a"] for x in per_seed]))
        note = f"大预算 AZ(16-eval PUCT) 对战 AB3 得分率={metrics['az_large_vs_ab3_score']*100:.1f}%"

    record._write_json(Path(run.dir) / "details.json", {"mode": "az_large", "game": game_name, "per_seed": per_seed})
    elapsed = perf_counter() - t0
    run.finish(metrics, seconds=elapsed, cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s。", verdict={"decision": "baseline", "note": note, "rule": "充分训练大预算 AZ 对照基准"})
    return {"run_id": rid, "metrics": metrics, "decision": "baseline"}


def run_compare_az(
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    load_dir: Path,
    smoke: bool,
) -> dict:
    game = GAMES["othello6"]
    n_openings = 5 if smoke else 50
    rid = "pgrm-l3-othello6-vs-azlarge"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title="6×6 黑白棋 · 完整 PGRM(M=1/16) vs 3×大预算 AZ(PUCT16) 正面对抗",
        track=TRACK_L3,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="match",
        change="将仅用 256K 评估预算的完整 PGRM(L1+L2v2+L3) 与用 768K(3倍预算)训练的 Large-AZ(16-eval PUCT) 直接换先对打。",
        idea="idea-0022",
        sources=["arxiv-1712.01815", "arxiv-1902.10565", "arxiv-2609.09094"],
    )
    run.data["provenance"] = _provenance(device, seeds, {"mode": "compare_az", "smoke": smoke})
    run.stage("evaluating")
    t0 = perf_counter()
    openings = generate_diverse_openings(game, n_openings, plies=4, seed=2028)

    vs_m16 = []
    vs_m1 = []
    for seed in seeds:
        base = BoardTransformer(game, d_model=64, n_heads=4, depth=4).to(device)
        base.load_state_dict(torch.load(load_dir / f"othello6_pg_base_s{seed}.pt", map_location=device, weights_only=True))
        base.eval()
        pg = ProofGraphNet(d_model=64, n_heads=4, tree_layers=2).to(device)
        pg.load_state_dict(torch.load(load_dir / f"othello6_pg_net_s{seed}.pt", map_location=device, weights_only=True))
        pg.eval()

        az_seed = seed if (load_dir / f"othello6_az_large_s{seed}.pt").exists() else 17
        az_m = BoardTransformer(game, d_model=64, n_heads=4, depth=4).to(device)
        az_m.load_state_dict(torch.load(load_dir / f"othello6_az_large_s{az_seed}.pt", map_location=device, weights_only=True))
        az_m.eval()

        ag16 = ProofGraphAgent(game, base, pg, device, budget_evals=16)
        ag1 = ProofGraphAgent(game, base, pg, device, budget_evals=1)
        az16 = _PUCTAgent(game, az_m, device, n_evals=16, tau_model=1.0)
        m16 = play_paired_match(game, ag16, az16, openings)
        m1 = play_paired_match(game, ag1, az16, openings)
        vs_m16.append({"seed": seed, "az_seed": az_seed, **m16})
        vs_m1.append({"seed": seed, "az_seed": az_seed, **m1})
        print(f"[compare_az] seed={seed} pgrm16_vs_azlarge16={m16['score_a']:.3f} pgrm1_vs_azlarge16={m1['score_a']:.3f}", flush=True)

    s16 = float(np.mean([x["score_a"] for x in vs_m16]))
    s1 = float(np.mean([x["score_a"] for x in vs_m1]))
    metrics = {"pgrm16_vs_az_large16_score": s16, "pgrm1_vs_az_large16_score": s1}
    record._write_json(Path(run.dir) / "details.json", {"vs_m16": vs_m16, "vs_m1": vs_m1})
    elapsed = perf_counter() - t0
    note = f"256K PGRM(M=16) vs 768K Large-AZ(16)={s16*100:.1f}%；PGRM(M=1纯网络) vs Large-AZ(16)={s1*100:.1f}%"
    run.finish(metrics, seconds=elapsed, cost_basis=f"自有 {dev_label} 实测 {elapsed:.1f}s。", verdict={"decision": "keep" if s16 >= 0.50 else "inconclusive", "note": note, "rule": "交叉对抗检验"})
    return {"run_id": rid, "metrics": metrics}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--mode", required=True, choices=["c54", "othello6", "az_large", "compare_az"])
    ap.add_argument("--games", default="c54")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--load-dir", type=Path, default=None)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cpu-threads", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds.strip() else (
        [17, 43] if args.mode == "az_large" else list(DEFAULT_SEEDS)
    )
    declare_l3_track(args.records, _device_label(device))

    if args.mode == "c54":
        out = run_l3_c54(seeds, args.records, device, load_dir=args.load_dir, save_dir=args.save_dir, smoke=args.smoke)
    elif args.mode == "othello6":
        out = run_l3_othello6(seeds, args.records, device, load_dir=args.load_dir, save_dir=args.save_dir, smoke=args.smoke)
    elif args.mode == "az_large":
        for g in [x.strip() for x in args.games.split(",") if x.strip()]:
            out = run_az_large(g, seeds, args.records, device, save_dir=args.save_dir, smoke=args.smoke)
            print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
        return 0
    else:
        assert args.load_dir is not None
        out = run_compare_az(seeds, args.records, device, load_dir=args.load_dir, smoke=args.smoke)
    print(f"=== {out['run_id']}: done ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
