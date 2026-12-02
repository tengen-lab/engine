"""Phase 4 runner: Hybrid Proof-Graph verification on othello6 & full 9x9 Go showdown vs
matched-budget PyTorch MCTS-AZ and real C++ KataGo anchors / control runs.

Usage:
    python -m minimax_flow.run_pgrm_go9 --mode othello6_hybrid --load-dir l3_artifacts --records records
    python -m minimax_flow.run_pgrm_go9 --mode smoke_katago --device cuda:0
    python -m minimax_flow.run_pgrm_go9 --mode train --arm pgrm_l1 --save-dir go9_artifacts --device cuda:0
    python -m minimax_flow.run_pgrm_go9 --mode eval_pytorch --save-dir go9_artifacts --records records --device cuda:0
    python -m minimax_flow.run_pgrm_go9 --mode eval_katago --save-dir go9_artifacts --device cuda:0
    python -m minimax_flow.run_pgrm_go9 --mode write_records --save-dir go9_artifacts --records records
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import record
from minimax_flow.arena import PolicyAgent, RandomAgent, generate_diverse_openings, play_paired_match
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.katago_gtp import KataGoGTPPlayer, play_vs_katago
from minimax_flow.model import BoardTransformer
from minimax_flow.proof_graph import ProofGraphAgent, ProofGraphNet, train_proof_graph
from minimax_flow.run_pgrm_l3 import _PUCTAgent
from minimax_flow.run_stage0 import _device_label, _provenance
from minimax_flow.train import ArmConfig, run_arm


LAB = Path(__file__).resolve().parents[1]
TRACK_L3 = "pgrm-gate-l3"
TRACK_GO9 = "pgrm-go9"

KATAGO_BIN = Path.home() / "tengen" / "engines" / "katago" / "katago"
ENV_SH = Path.home() / "tengen" / "env.sh"
NETS_DIR = Path.home() / "tengen" / "nets"
CTRL_A_MODELS = Path.home() / "tengen" / "runs" / "go9-control-a" / "models"

GO9_BACKBONE = {"d_model": 128, "n_heads": 4, "depth": 6}


def _katago_opponents() -> dict[str, dict]:
    return {
        "katago-ctrl-25m-v1": {
            "model": CTRL_A_MODELS / "tg-s102912-d109844" / "model.bin.gz",
            "visits": 1,
            "label": "同机 KataGo 从零 25分钟 (v=1)",
            "elo": None,
        },
        "katago-ctrl-25m-v16": {
            "model": CTRL_A_MODELS / "tg-s102912-d109844" / "model.bin.gz",
            "visits": 16,
            "label": "同机 KataGo 从零 25分钟 (v=16)",
            "elo": None,
        },
        "katago-ctrl-1h-v1": {
            "model": CTRL_A_MODELS / "tg-s560512-d166038" / "model.bin.gz",
            "visits": 1,
            "label": "同机 KataGo 从零 1.1小时 (v=1)",
            "elo": None,
        },
        "katago-ctrl-1h-v16": {
            "model": CTRL_A_MODELS / "tg-s560512-d166038" / "model.bin.gz",
            "visits": 16,
            "label": "同机 KataGo 从零 1.1小时 (v=16)",
            "elo": None,
        },
        "katago-ctrl-4.5h-v1": {
            "model": CTRL_A_MODELS / "tg-s2779264-d448669" / "model.bin.gz",
            "visits": 1,
            "label": "同机 KataGo 从零 4.5小时 (v=1)",
            "elo": None,
        },
        "katago-ctrl-4.5h-v16": {
            "model": CTRL_A_MODELS / "tg-s2779264-d448669" / "model.bin.gz",
            "visits": 16,
            "label": "同机 KataGo 从零 4.5小时 (v=16)",
            "elo": None,
        },
        "b6-v1": {
            "model": NETS_DIR / "lionffen_b6c64_3x3_v10.txt.gz",
            "visits": 1,
            "label": "弱网络参照 b6-v1 (v=1)",
            "elo": None,
        },
        "g6-v1": {
            "model": NETS_DIR / "g170-b6c96-s175395328-d26788732.bin.gz",
            "visits": 1,
            "label": "go9-v2 天梯门槛 g6-v1 (0.0 Elo)",
            "elo": 0.0,
        },
        "g10a-v1": {
            "model": NETS_DIR / "g170-b10c128-s197428736-d67404019.bin.gz",
            "visits": 1,
            "label": "go9-v2 锚点 g10a-v1 (132.3 Elo)",
            "elo": 132.3,
        },
    }


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record._write_json(str(path), obj)


def _gpu_index(device: torch.device) -> int:
    if device.type == "cuda":
        return 0 if device.index is None else int(device.index)
    return 0


def declare_go9_track(root: Path, device_label: str) -> None:
    path = root / "tracks"
    path.mkdir(parents=True, exist_ok=True)
    labels = {
        "pgrm1_vs_naivetd1_score": "9×9 围棋 · 纯网络 PGRM(M=1) 换先对阵 naive_td(M=1) 得分率",
        "pgrm_fe16_vs_naivetd_fe16_score": "9×9 围棋 · 同底座 PGRM(FE16) 对阵 naive_td(FE16) 得分率",
        "pgrm1_vs_az16_score": "9×9 围棋 · 纯网络 PGRM(M=1) 对阵同算力 PyTorch-AZ(PUCT16) 得分率",
        "pgrm_fe16_vs_az16_score": "9×9 围棋 · PGRM(FE16) 对阵同算力 PyTorch-AZ(PUCT16) 得分率",
        "pgrm_hybrid16_vs_az16_score": "9×9 围棋 · PGRM(HybridPG16) 对阵同算力 PyTorch-AZ(PUCT16) 得分率",
        "pgrm_fe16_vs_m1_score": "9×9 围棋同权重缩放 · FE16 对战 M=1 纯网络得分率",
        "pgrm_hybrid16_vs_m1_score": "9×9 围棋同权重缩放 · HybridPG16 对战 M=1 纯网络得分率",
        "pgrm_hybrid16_vs_fe16_score": "9×9 围棋同底座 16-eval · HybridPG16 对战 FE16 得分率",
        "pgrm1_vs_katago_25m_v1": "PGRM(M=1) 对阵同机 KataGo 25分钟 (v=1) 得分率",
        "pgrm_fe16_vs_katago_25m_v1": "PGRM(FE16) 对阵同机 KataGo 25分钟 (v=1) 得分率",
        "pgrm_fe64_vs_katago_4h5_v1": "PGRM(FE64) 对阵同机 KataGo 4.5小时 (v=1) 得分率",
        "pgrm_fe64_vs_katago_b6_v1": "PGRM(FE64) 对阵 KataGo b6-v1 得分率",
        "pgrm_fe64_vs_katago_g6_v1": "PGRM(FE64) 对阵 go9-v2 锚点 g6-v1 (0 Elo) 得分率",
        "score_mismatches": "与 KataGo GTP 裁判的终局胜负判分不一致局数（必须为 0）",
        "total_katago_games": "与真实 KataGo GTP 完成的总对弈局数",
        "pgrm_l1_evals": "PGRM 训练总神经网络前向评估数",
        "naive_td_evals": "naive_td 训练总神经网络前向评估数",
        "az_fixed_evals": "PyTorch-AZ 训练总神经网络前向评估数",
    }
    record._write_json(path / f"{TRACK_GO9}.json", {
        "id": TRACK_GO9,
        "title": "9×9 围棋 · PGRM 实战对抗同算力 AlphaZero 与 KataGo 参照体系",
        "description": "使用与 go9-v2 严格一致的 Tromp-Taylor (komi 7, positional superko, area scoring) 规则，"
                       "在 9×9 围棋上以等前向评估算力直接对比 PGRM、naive_td 与 PyTorch MCTS-AlphaZero，并与同机 KataGo 及 go9-v2 天梯锚点正面对弈。",
        "device": device_label,
        "budget": {"value": 3, "unit": "张独立 GPU 并行（严格等神经网络前向评估数）"},
        "metric": {
            "key": "pgrm_fe16_vs_az16_score",
            "label": labels["pgrm_fe16_vs_az16_score"],
            "unit": "分",
            "direction": "higher",
        },
        "labels": labels,
        "noise": None,
    })


def run_othello6_hybrid(
    load_dir: Path,
    records_root: Path,
    device: torch.device,
    *,
    seeds: list[int],
    n_openings: int = 50,
    smoke: bool = False,
) -> dict:
    """Verify Layer 3 HybridPG (learned ProofGraph expansion + exact recursive soft-minimax backup)
    on saved othello6 Gate L3 checkpoints.
    """
    game = GAMES["othello6"]
    if smoke:
        n_openings = 5
    openings = generate_diverse_openings(game, n_openings, plies=4, seed=2028)
    rid = "pgrm-l3-othello6-hybrid"
    dev_label = _device_label(device)

    run = record.Run.create(
        str(records_root), rid,
        title="6×6 黑白棋 · L3 证明图精准修复验证 (HybridPG：可学展开 + 精确软极小极大回推)",
        track=TRACK_L3,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        parent="pgrm-l3-othello6",
        change="针对 Gate L3 失败归因（MLP delta_u_head 拟合回推损失 +192 Elo），固定同批权重直接启用 HybridPG（ProofGraph 展开头选边 + exact_graph_backup 精确回推）。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2609.09094"],
    )
    run.data["provenance"] = _provenance(device, seeds, {"mode": "othello6_hybrid", "n_openings": n_openings, "smoke": smoke})
    run.stage("evaluating")

    t0 = perf_counter()
    buckets: dict[str, list[dict]] = {
        "h16_vs_h1": [], "h8_vs_h1": [], "h16_vs_h8": [],
        "h16_vs_puct16": [], "h16_vs_fe16": [], "h16_vs_mlp16": [], "h16_vs_azlarge16": [],
    }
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

        h1 = ProofGraphAgent(game, base, pg, device, budget_evals=1, use_exact_backup=True)
        h8 = ProofGraphAgent(game, base, pg, device, budget_evals=8, use_exact_backup=True)
        h16 = ProofGraphAgent(game, base, pg, device, budget_evals=16, use_exact_backup=True)
        mlp16 = ProofGraphAgent(game, base, pg, device, budget_evals=16, use_exact_backup=False)
        puct16 = _PUCTAgent(game, base, device, n_evals=16, tau_model=0.025)
        fe16 = PolicyAgent(game, base, device, tau=0.025, search_evals=16)
        azlarge16 = _PUCTAgent(game, az_m, device, n_evals=16, tau_model=1.0)

        pairs = [
            ("h16_vs_h1", h16, h1),
            ("h8_vs_h1", h8, h1),
            ("h16_vs_h8", h16, h8),
            ("h16_vs_puct16", h16, puct16),
            ("h16_vs_fe16", h16, fe16),
            ("h16_vs_mlp16", h16, mlp16),
            ("h16_vs_azlarge16", h16, azlarge16),
        ]
        for key, ag_a, ag_b in pairs:
            buckets[key].append({"seed": seed, **play_paired_match(game, ag_a, ag_b, openings)})
        print(
            f"[othello6_hybrid] seed={seed} "
            f"h16_vs_h1={buckets['h16_vs_h1'][-1]['score_a']:.3f} "
            f"h16_vs_puct16={buckets['h16_vs_puct16'][-1]['score_a']:.3f} "
            f"h16_vs_fe16={buckets['h16_vs_fe16'][-1]['score_a']:.3f} "
            f"h16_vs_mlp16={buckets['h16_vs_mlp16'][-1]['score_a']:.3f} "
            f"h16_vs_azlarge16={buckets['h16_vs_azlarge16'][-1]['score_a']:.3f}",
            flush=True,
        )

    def _agg(k: str) -> float:
        items = buckets[k]
        g_tot = sum(x["games"] for x in items)
        pts = sum(x["wins_a"] + 0.5 * x["draws"] for x in items)
        return float(pts / max(1, g_tot))

    metrics = {
        "pg16_vs_pg1_score": _agg("h16_vs_h1"),
        "pg8_vs_pg1_score": _agg("h8_vs_h1"),
        "pg16_vs_pg8_score": _agg("h16_vs_h8"),
        "pg16_vs_puct16_score": _agg("h16_vs_puct16"),
        "pg16_vs_fe16_score": _agg("h16_vs_fe16"),
        "hybrid16_vs_mlp16_score": _agg("h16_vs_mlp16"),
        "pgrm16_vs_az_large16_score": _agg("h16_vs_azlarge16"),
    }
    ok = (
        metrics["pg16_vs_pg1_score"] > 0.55
        and metrics["pg16_vs_pg8_score"] > 0.50
        and metrics["pg16_vs_puct16_score"] > 0.52
    )
    decision = "inconclusive" if smoke else ("pass" if ok else "fail")
    record._write_json(Path(run.dir) / "details.json", buckets)
    elapsed = perf_counter() - t0
    note = (
        f"HybridPG M16 vs M1={metrics['pg16_vs_pg1_score']*100:.1f}% / vs PUCT16={metrics['pg16_vs_puct16_score']*100:.1f}% / "
        f"vs FE16={metrics['pg16_vs_fe16_score']*100:.1f}% / vs MLP-PG16={metrics['hybrid16_vs_mlp16_score']*100:.1f}% / "
        f"vs 3x Large-AZ(16)={metrics['pgrm16_vs_az_large16_score']*100:.1f}%"
    )
    run.finish(metrics, seconds=elapsed, cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s。", verdict={
        "decision": decision, "note": note,
        "rule": "Gate L3 精确回推修复：同权重 HybridPG16 胜 M1 >55% 且胜同底座 PUCT16 >52%。",
    })
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_smoke_katago(device: torch.device, *, games: int = 4) -> dict:
    """Verify exact GTP communication, coordinates, Tromp-Taylor superko, and score agreement."""
    game_eval = Go9Game(max_moves=300)
    opps = _katago_opponents()
    opp_info = opps["katago-ctrl-25m-v1"]
    gpu_id = _gpu_index(device)
    t0 = perf_counter()
    with KataGoGTPPlayer(
        katago_bin=KATAGO_BIN,
        model_path=opp_info["model"],
        visits=1,
        gpu_id=gpu_id,
        env_sh=ENV_SH,
    ) as kg:
        res = play_vs_katago(game_eval, RandomAgent(game_eval, seed=7), kg, games, verify_score=True)
    res["seconds"] = perf_counter() - t0
    print(f"[smoke_katago] {res}", flush=True)
    if res["score_mismatches"] != 0:
        raise RuntimeError(f"KataGo score mismatch detected: {res}")
    return res


def run_go9_train(
    *,
    arm: str,
    save_dir: Path,
    device: torch.device,
    rounds: int,
    evals_per_round: int,
    train_steps: int,
    seed: int,
    max_moves: int,
    td_batch_trajs: int,
    search_n_parallel: int,
    pg_steps: int,
    smoke: bool,
) -> dict:
    save_dir.mkdir(parents=True, exist_ok=True)
    game = Go9Game(max_moves=max_moves)
    ckpt_path = str(save_dir / f"go9_{arm}.pt")
    cfg = ArmConfig(
        arm=arm,
        d_model=GO9_BACKBONE["d_model"],
        n_heads=GO9_BACKBONE["n_heads"],
        depth=GO9_BACKBONE["depth"],
        lr=1.0e-3 if arm != "az_fixed" else 1.5e-3,
        field_weight=0.05 if arm == "pgrm_l1" else 0.0,
        n_evals_per_move=16,
        td_batch_trajs=td_batch_trajs,
        search_n_parallel=search_n_parallel,
    )

    t0 = perf_counter()
    res = run_arm(
        game, None, None, cfg,
        seed=seed,
        rounds=2 if smoke else rounds,
        evals_per_round=4096 if smoke else evals_per_round,
        train_steps_per_round=4 if smoke else train_steps,
        device=device,
        eval_every=1 if smoke else max(2, rounds // 8),
        checkpoint_path=ckpt_path,
        checkpoint_every=1 if smoke else max(4, rounds // 6),
    )
    train_seconds = perf_counter() - t0
    torch.save(res["model"].state_dict(), ckpt_path)

    trajs = res["trajectories"]
    avg_len = float(np.mean([len(t.actions) for t in trajs])) if trajs else 0.0
    pg_info = None
    if arm == "pgrm_l1" and trajs:
        t_pg = perf_counter()
        pg_net = ProofGraphNet(d_model=GO9_BACKBONE["d_model"], n_heads=GO9_BACKBONE["n_heads"], tree_layers=2).to(device)
        steps_eff = 6 if smoke else pg_steps
        pg_stats = train_proof_graph(
            game, res["model"], pg_net, trajs[-min(len(trajs), 2000):], [], device,
            steps=steps_eff, batch_graphs=4 if smoke else 10, max_budget=16, seed=seed + 700,
        )
        torch.save(pg_net.state_dict(), save_dir / "go9_pg_net.pt")
        pg_info = {**pg_stats, "steps": steps_eff, "seconds": perf_counter() - t_pg}

    meta = {
        "arm": arm,
        "seed": seed,
        "device": _device_label(device),
        "param_count": res["param_count"],
        "rounds": 2 if smoke else rounds,
        "evals_per_round": 4096 if smoke else evals_per_round,
        "cum_nn_evals": res["history"][-1]["cum_nn_evals"],
        "n_trajs": len(trajs),
        "avg_game_plies": avg_len,
        "train_seconds": train_seconds,
        "history": res["history"],
        "pg_info": pg_info,
    }
    _save_json(save_dir / f"go9_{arm}_meta.json", meta)
    print(
        f"[go9_train:{arm}] done evals={meta['cum_nn_evals']} trajs={len(trajs)} "
        f"avg_plies={avg_len:.1f} time={train_seconds:.1f}s",
        flush=True,
    )
    return meta


def _load_go9_agents(save_dir: Path, game_eval: Go9Game, device: torch.device) -> dict[str, object]:
    agents: dict[str, object] = {}

    pgrm_path = save_dir / "go9_pgrm_l1.pt"
    if pgrm_path.exists():
        m_pgrm = BoardTransformer(game_eval, **GO9_BACKBONE).to(device)
        m_pgrm.load_state_dict(torch.load(pgrm_path, map_location=device, weights_only=True))
        m_pgrm.eval()
        agents["PGRM(M=1)"] = PolicyAgent(game_eval, m_pgrm, device, tau=0.025, search_evals=0)
        agents["PGRM(FE16)"] = PolicyAgent(game_eval, m_pgrm, device, tau=0.025, search_evals=16)
        agents["PGRM(FE64)"] = PolicyAgent(game_eval, m_pgrm, device, tau=0.025, search_evals=64)
        agents["PGRM(PUCT16)"] = _PUCTAgent(game_eval, m_pgrm, device, n_evals=16, tau_model=0.025)
        pg_path = save_dir / "go9_pg_net.pt"
        if pg_path.exists():
            pg_net = ProofGraphNet(d_model=GO9_BACKBONE["d_model"], n_heads=GO9_BACKBONE["n_heads"], tree_layers=2).to(device)
            pg_net.load_state_dict(torch.load(pg_path, map_location=device, weights_only=True))
            pg_net.eval()
            agents["PGRM(HybridPG16)"] = ProofGraphAgent(
                game_eval, m_pgrm, pg_net, device, budget_evals=16, use_exact_backup=True,
            )

    naive_path = save_dir / "go9_naive_td.pt"
    if naive_path.exists():
        m_naive = BoardTransformer(game_eval, **GO9_BACKBONE).to(device)
        m_naive.load_state_dict(torch.load(naive_path, map_location=device, weights_only=True))
        m_naive.eval()
        agents["naive_td(M=1)"] = PolicyAgent(game_eval, m_naive, device, tau=0.025, search_evals=0)
        agents["naive_td(FE16)"] = PolicyAgent(game_eval, m_naive, device, tau=0.025, search_evals=16)

    az_path = save_dir / "go9_az_fixed.pt"
    if az_path.exists():
        m_az = BoardTransformer(game_eval, **GO9_BACKBONE).to(device)
        m_az.load_state_dict(torch.load(az_path, map_location=device, weights_only=True))
        m_az.eval()
        agents["PyTorch-AZ(M=1)"] = PolicyAgent(game_eval, m_az, device, tau=1.0, search_evals=0)
        agents["PyTorch-AZ(PUCT16)"] = _PUCTAgent(game_eval, m_az, device, n_evals=16, tau_model=1.0)

    return agents


def run_eval_pytorch(save_dir: Path, device: torch.device, *, n_openings: int = 30, max_moves: int = 200) -> dict:
    game_eval = Go9Game(max_moves=max_moves)
    agents = _load_go9_agents(save_dir, game_eval, device)
    agents["Random"] = RandomAgent(game_eval, seed=2026)
    openings = generate_diverse_openings(game_eval, n_openings, plies=4, seed=2026)

    wanted = [
        ("pgrm1_vs_random", "PGRM(M=1)", "Random"),
        ("az16_vs_random", "PyTorch-AZ(PUCT16)", "Random"),
        ("pgrm1_vs_naivetd1", "PGRM(M=1)", "naive_td(M=1)"),
        ("pgrm_fe16_vs_naivetd_fe16", "PGRM(FE16)", "naive_td(FE16)"),
        ("pgrm1_vs_az16", "PGRM(M=1)", "PyTorch-AZ(PUCT16)"),
        ("pgrm_fe16_vs_az16", "PGRM(FE16)", "PyTorch-AZ(PUCT16)"),
        ("pgrm_hybrid16_vs_az16", "PGRM(HybridPG16)", "PyTorch-AZ(PUCT16)"),
        ("pgrm_fe16_vs_m1", "PGRM(FE16)", "PGRM(M=1)"),
        ("pgrm_hybrid16_vs_m1", "PGRM(HybridPG16)", "PGRM(M=1)"),
        ("pgrm_hybrid16_vs_fe16", "PGRM(HybridPG16)", "PGRM(FE16)"),
        ("pgrm_hybrid16_vs_puct16", "PGRM(HybridPG16)", "PGRM(PUCT16)"),
    ]
    t0 = perf_counter()
    results = {}
    for key, a_name, b_name in wanted:
        if a_name not in agents or b_name not in agents:
            continue
        res = play_paired_match(game_eval, agents[a_name], agents[b_name], openings)
        results[key] = {"agent_a": a_name, "agent_b": b_name, **res}
        print(
            f"[go9_pytorch] {a_name} vs {b_name}: {res['score_a']*100:.1f}% "
            f"(W{res['wins_a']}-D{res['draws']}-L{res['losses_a']}, Elo {res['elo_diff']:+.1f})",
            flush=True,
        )
    out = {"device": _device_label(device), "seconds": perf_counter() - t0, "openings": n_openings, "results": results}
    _save_json(save_dir / "pytorch_arena.json", out)
    return out


def run_eval_katago(
    save_dir: Path,
    device: torch.device,
    *,
    challengers_csv: str,
    opponents_csv: str,
    games: int,
    out_file: Path,
) -> dict:
    game_eval = Go9Game(max_moves=300)
    agents = _load_go9_agents(save_dir, game_eval, device)
    opps = _katago_opponents()
    gpu_id = _gpu_index(device)

    challenger_names = [x.strip() for x in challengers_csv.split(",") if x.strip()]
    opp_names = [x.strip() for x in opponents_csv.split(",") if x.strip()]

    t0 = perf_counter()
    rows: list[dict] = []
    for opp_name in opp_names:
        opp_info = opps[opp_name]
        with KataGoGTPPlayer(
            katago_bin=KATAGO_BIN,
            model_path=opp_info["model"],
            visits=opp_info["visits"],
            gpu_id=gpu_id,
            env_sh=ENV_SH,
        ) as kg:
            for ch_name in challenger_names:
                ag = agents[ch_name]
                # Fresh cache per matchup to bound memory
                if hasattr(ag, "_cache"):
                    ag._cache.clear()
                res = play_vs_katago(game_eval, ag, kg, games, verify_score=True)
                sc = res["score"]
                elo_diff = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else max(-400.0, min(400.0, 400.0 * math.log10(sc / (1.0 - sc)))))
                row = {
                    "challenger": ch_name,
                    "opponent": opp_name,
                    "opponent_label": opp_info["label"],
                    "opponent_visits": opp_info["visits"],
                    "opponent_elo": opp_info["elo"],
                    "elo_diff": float(elo_diff),
                    **res,
                }
                rows.append(row)
                print(
                    f"[go9_katago] {ch_name} vs {opp_name}: {sc*100:.1f}% "
                    f"(W{res['wins']}-D{res['draws']}-L{res['losses']}, mismatch={res['score_mismatches']}, "
                    f"avg_plies={res['avg_plies']:.1f})",
                    flush=True,
                )
    out = {"device": _device_label(device), "seconds": perf_counter() - t0, "rows": rows}
    _save_json(out_file, out)
    return out


def run_write_records(save_dir: Path, records_root: Path) -> None:
    metas = {}
    for arm in ("pgrm_l1", "naive_td", "az_fixed"):
        p = save_dir / f"go9_{arm}_meta.json"
        if p.exists():
            metas[arm] = json.loads(p.read_text(encoding="utf-8"))

    first_dev = next((m["device"] for m in metas.values()), "NVIDIA GPU")
    declare_go9_track(records_root, first_dev)

    # 1. Training run record
    if metas:
        rid_tr = "pgrm-go9-train"
        tr_dir = records_root / "runs" / rid_tr
        if not tr_dir.exists():
            run_tr = record.Run.create(
                str(records_root), rid_tr,
                title="9×9 围棋 · 等前向算力三臂训练 (PGRM vs naive_td vs PyTorch-AZ)",
                track=TRACK_GO9,
                contributor="home-lab",
                backend="local",
                device="NVIDIA RTX 2080 Ti ×2 + GTX 1080 Ti",
                kind="experiment",
                change="同一 128d×6L BoardTransformer 与严格相同神经网络前向评估预算下，对比完整 PGRM(L1+L3)、naive_td 与 PyTorch MCTS-AZ。",
                idea="idea-0022",
                sources=["arxiv-1712.01815", "arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2609.09094"],
            )
            tot_sec = sum(m["train_seconds"] + (m.get("pg_info") or {}).get("seconds", 0.0) for m in metas.values())
            tr_metrics = {}
            for arm, m in metas.items():
                tr_metrics[f"{arm}_evals"] = float(m["cum_nn_evals"])
                tr_metrics[f"{arm}_trajs"] = float(m["n_trajs"])
                tr_metrics[f"{arm}_avg_plies"] = float(m["avg_game_plies"])
                tr_metrics[f"{arm}_seconds"] = float(m["train_seconds"])
            _save_json(Path(run_tr.dir) / "details.json", metas)
            run_tr.finish(tr_metrics, seconds=tot_sec, cost_basis="自有 3-GPU 实测汇总。", verdict={
                "decision": "baseline",
                "note": "三臂已按精确相同前向评估预算在 9×9 围棋完成训练并保存权重。",
                "rule": "等前向评估算力 9×9 围棋训练记录",
            })

    # 2. PyTorch Arena record
    py_path = save_dir / "pytorch_arena.json"
    if py_path.exists():
        py = json.loads(py_path.read_text(encoding="utf-8"))
        rid_py = "pgrm-go9-pytorch-arena"
        if not (records_root / "runs" / rid_py).exists():
            run_py = record.Run.create(
                str(records_root), rid_py,
                title="9×9 围棋 · 等算力 PyTorch 交叉对抗评测",
                track=TRACK_GO9,
                contributor="home-lab",
                backend="local",
                device=py["device"],
                kind="match",
                parent="pgrm-go9-train",
                change="30 局多样化 4-ply 开局双色换先（共 60 局/对阵）：PGRM(M=1/FE16/HybridPG16) 对战 naive_td、PyTorch-AZ(PUCT16) 与同权重缩放检验。",
                idea="idea-0022",
                sources=["arxiv-1712.01815", "arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2609.09094"],
            )
            r = py["results"]
            py_metrics = {}
            mapping = {
                "pgrm1_vs_naivetd1": "pgrm1_vs_naivetd1_score",
                "pgrm_fe16_vs_naivetd_fe16": "pgrm_fe16_vs_naivetd_fe16_score",
                "pgrm1_vs_az16": "pgrm1_vs_az16_score",
                "pgrm_fe16_vs_az16": "pgrm_fe16_vs_az16_score",
                "pgrm_hybrid16_vs_az16": "pgrm_hybrid16_vs_az16_score",
                "pgrm_fe16_vs_m1": "pgrm_fe16_vs_m1_score",
                "pgrm_hybrid16_vs_m1": "pgrm_hybrid16_vs_m1_score",
                "pgrm_hybrid16_vs_fe16": "pgrm_hybrid16_vs_fe16_score",
            }
            for k_src, k_dst in mapping.items():
                if k_src in r:
                    py_metrics[k_dst] = float(r[k_src]["score_a"])
            _save_json(Path(run_py.dir) / "details.json", py)
            ok = py_metrics.get("pgrm_fe16_vs_az16_score", 0.0) >= 0.50
            note = (
                f"PGRM(M=1) vs AZ16={py_metrics.get('pgrm1_vs_az16_score', 0)*100:.1f}% | "
                f"PGRM(FE16) vs AZ16={py_metrics.get('pgrm_fe16_vs_az16_score', 0)*100:.1f}% | "
                f"PGRM(FE16) vs naive_td(FE16)={py_metrics.get('pgrm_fe16_vs_naivetd_fe16_score', 0)*100:.1f}%"
            )
            run_py.finish(py_metrics, seconds=py["seconds"], cost_basis=f"自有 {py['device']} 实测 {py['seconds']:.1f}s。", verdict={
                "decision": "keep" if ok else "fail",
                "note": note,
                "rule": "同骨架等前向训练算力 9×9 围棋对抗 PyTorch-AZ(PUCT16) 与 naive_td。",
            })

    # 3. Real KataGo GTP Arena record (merges all katago_*.json parts in save_dir)
    kg_files = sorted(save_dir.glob("katago_arena*.json"))
    if kg_files:
        all_rows: list[dict] = []
        tot_sec = 0.0
        for fp in kg_files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            all_rows.extend(d.get("rows", []))
            tot_sec += float(d.get("seconds", 0.0))

        # Deduplicate keeping latest if rerun
        dedup: dict[tuple[str, str], dict] = {}
        for row in all_rows:
            dedup[(row["challenger"], row["opponent"])] = row
        rows = list(dedup.values())

        rid_kg = "pgrm-go9-katago-arena"
        if not (records_root / "runs" / rid_kg).exists():
            run_kg = record.Run.create(
                str(records_root), rid_kg,
                title="9×9 围棋 · PGRM 与同机 KataGo 从零基准 / go9-v2 锚点真实 GTP 实战",
                track=TRACK_GO9,
                contributor="home-lab",
                backend="local",
                device="NVIDIA RTX 2080 Ti + GTX 1080 Ti",
                kind="match",
                parent="pgrm-go9-train",
                change="严格采用 go9-v2 Tromp-Taylor komi=7 规则与真实 KataGo C++ GTP 对弈，校验终局判分 0 误差。",
                idea="idea-0022",
                sources=["arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2609.09094"],
            )

            def _find(ch: str, opp: str) -> float | None:
                row = dedup.get((ch, opp))
                return float(row["score"]) if row is not None else None

            kg_metrics = {
                "score_mismatches": float(sum(int(row["score_mismatches"]) for row in rows)),
                "total_katago_games": float(sum(int(row["games"]) for row in rows)),
            }
            for mk, ch, opp in (
                ("pgrm1_vs_katago_25m_v1", "PGRM(M=1)", "katago-ctrl-25m-v1"),
                ("pgrm_fe16_vs_katago_25m_v1", "PGRM(FE16)", "katago-ctrl-25m-v1"),
                ("pgrm_fe64_vs_katago_4h5_v1", "PGRM(FE64)", "katago-ctrl-4.5h-v1"),
                ("pgrm_fe64_vs_katago_b6_v1", "PGRM(FE64)", "b6-v1"),
                ("pgrm_fe64_vs_katago_g6_v1", "PGRM(FE64)", "g6-v1"),
            ):
                val = _find(ch, opp)
                if val is not None:
                    kg_metrics[mk] = val
            _save_json(Path(run_kg.dir) / "details.json", {"rows": rows})
            run_kg.finish(kg_metrics, seconds=tot_sec, cost_basis="自有 GPU 实测真实 KataGo GTP 对弈。", verdict={
                "decision": "calibration",
                "note": f"完成 {int(kg_metrics['total_katago_games'])} 局真实 KataGo GTP 对弈，判分不一致={int(kg_metrics['score_mismatches'])}。",
                "rule": "真实 C++ KataGo GTP 参照标定",
            })


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["othello6_hybrid", "smoke_katago", "train", "eval_pytorch", "eval_katago", "write_records"])
    ap.add_argument("--arm", default="pgrm_l1", choices=["pgrm_l1", "naive_td", "az_fixed"])
    ap.add_argument("--load-dir", type=Path, default=LAB / "l3_artifacts")
    ap.add_argument("--save-dir", type=Path, default=LAB / "go9_artifacts")
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--seeds", default="17,43,97")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--evals-per-round", type=int, default=16000)
    ap.add_argument("--train-steps", type=int, default=80)
    ap.add_argument("--pg-steps", type=int, default=400)
    ap.add_argument("--max-moves", type=int, default=160)
    ap.add_argument("--td-batch-trajs", type=int, default=16)
    ap.add_argument("--search-n-parallel", type=int, default=8)
    ap.add_argument("--openings", type=int, default=30)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--challengers", default="PGRM(M=1),PGRM(FE16),PGRM(HybridPG16),PGRM(FE64),PyTorch-AZ(PUCT16)")
    ap.add_argument("--opponents", default="katago-ctrl-25m-v1,katago-ctrl-1h-v1,katago-ctrl-4.5h-v1,b6-v1,g6-v1")
    ap.add_argument("--out-file", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "othello6_hybrid":
        out = run_othello6_hybrid(args.load_dir, args.records, device, seeds=seeds, smoke=args.smoke)
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    elif args.mode == "smoke_katago":
        run_smoke_katago(device, games=2 if args.smoke else 4)
    elif args.mode == "train":
        run_go9_train(
            arm=args.arm, save_dir=args.save_dir, device=device,
            rounds=args.rounds, evals_per_round=args.evals_per_round,
            train_steps=args.train_steps, seed=args.seed,
            max_moves=args.max_moves, td_batch_trajs=args.td_batch_trajs,
            search_n_parallel=args.search_n_parallel, pg_steps=args.pg_steps, smoke=args.smoke,
        )
    elif args.mode == "eval_pytorch":
        run_eval_pytorch(args.save_dir, device, n_openings=5 if args.smoke else args.openings, max_moves=200)
    elif args.mode == "eval_katago":
        out_fp = args.out_file or (args.save_dir / "katago_arena.json")
        run_eval_katago(
            args.save_dir, device,
            challengers_csv=args.challengers, opponents_csv=args.opponents,
            games=2 if args.smoke else args.games, out_file=out_fp,
        )
    else:
        run_write_records(args.save_dir, args.records)
        print("=== write_records done ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
