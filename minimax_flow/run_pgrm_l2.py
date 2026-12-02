"""Run PGRM Gate L2: Online Amortized Neural Exploiter (phi) under 100% shared eval budget.

Usage:
    python -m minimax_flow.run_pgrm_l2 --mode solved --games four --records records --device auto
    python -m minimax_flow.run_pgrm_l2 --mode othello6 --records records --device auto
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import record
from minimax_flow.arena import (
    AlphaBetaAgent,
    PolicyAgent,
    exact_paired_stats,
    generate_diverse_openings,
    play_paired_match,
)
from minimax_flow.games import GAMES
from minimax_flow.run_stage0 import (
    GAME_BUDGETS,
    _device_label,
    _provenance,
)
from minimax_flow.solver import (
    build_eval_set,
    eval_reference_baselines,
    evaluate_search_policy,
    solve_exact,
)
from minimax_flow.train import ArmConfig, evaluate_posthoc_exploiter, run_arm


LAB = Path(__file__).resolve().parents[1]
TRACK_L2 = "pgrm-gate-l2"
DEFAULT_SEEDS_SOLVED = [17, 43, 97, 101, 131]
DEFAULT_SEEDS_O6 = [17, 43, 97]

L2_BUDGETS = {
    **GAME_BUDGETS,
    "othello6": {"rounds": 40, "evals_per_round": 6400, "train_steps": 200, "eval_every": 10},
}

RULE_L2_SOLVED = (
    "Gate L2（在线破绽猎手生死线 · 严格全额计账）：在共享同一份总评估预算的前提下，"
    "pgrm_l2 相比 pgrm_l1 显著降低精确可被利用度（均值下降或归零种子增多，或独立后验猎手胜率降低 >=3%），"
    "且均值着法失分与错判率不显著恶化（降幅 > -5%）。"
)
RULE_L2_O6 = (
    "Gate L2（6×6 黑白棋破绽猎手校验）：严格共享总评估预算下，pgrm_l2 相对 pgrm_l1 纯网络/16-eval 搜索对战胜率"
    "或抗独立后验猎手防守提升（>=52% 胜率或抗攻击提升 >=3%），且纯网络正面交锋不落后（>=48%）。"
)


def declare_l2_track(root: Path, device_label: str, track_id: str = TRACK_L2) -> None:
    path = root / "tracks"
    path.mkdir(parents=True, exist_ok=True)
    labels = {
        "l2_exploitability_mean": "pgrm_l2 末轮精确可被利用度均值",
        "l1_exploitability_mean": "pgrm_l1 末轮精确可被利用度均值",
        "l2_exploitability_worst": "pgrm_l2 末轮最差精确可被利用度",
        "l1_exploitability_worst": "pgrm_l1 末轮最差精确可被利用度",
        "l2_zero_expl_count": "pgrm_l2 完全零可利用度（无敌）种子数",
        "l1_zero_expl_count": "pgrm_l1 完全零可利用度（无敌）种子数",
        "l2_heldout_exploiter_score": "独立后验猎手攻打 pgrm_l2 得分率（越低越难攻破）",
        "l1_heldout_exploiter_score": "独立后验猎手攻打 pgrm_l1 得分率（越低越难攻破）",
        "heldout_exploiter_drop": "pgrm_l2 相对 pgrm_l1 抗后验攻击失分率降幅（百分点）",
        "pgrm_l2_move_regret": "pgrm_l2 末轮纯网络平均着法失分",
        "pgrm_l1_move_regret": "pgrm_l1 末轮纯网络平均着法失分",
        "pgrm_l2_val_class_err": "pgrm_l2 末轮三分类错判率均值",
        "pgrm_l1_val_class_err": "pgrm_l1 末轮三分类错判率均值",
        "regret_drop_pct": "pgrm_l2 相对 pgrm_l1 着法失分降幅（%）",
        "err_drop_pct": "pgrm_l2 相对 pgrm_l1 错判率降幅（%）",
        "pgrm_l2_search16_regret": "pgrm_l2 末轮全深度均匀256态 16-eval 搜索失分",
        "pgrm_l1_search16_regret": "pgrm_l1 末轮全深度均匀256态 16-eval 搜索失分",
        "pgrm_l2_vs_pgrm_l1_score": "pgrm_l2 纯网络换先对阵 pgrm_l1 得分率",
        "pgrm_l2_vs_pgrm_l1_search16_score": "pgrm_l2 (16-eval搜索) 对阵 pgrm_l1 得分率",
        "pgrm_l2_vs_ab3_score": "pgrm_l2 纯网络对阵无启发 AlphaBeta(depth=3) 得分率",
        "pgrm_l1_vs_ab3_score": "pgrm_l1 纯网络对阵无启发 AlphaBeta(depth=3) 得分率",
    }
    record._write_json(path / f"{track_id}.json", {
        "id": track_id,
        "title": "PGRM Gate L2 · 在线摊销神经反驳猎手（严格全额计账）",
        "description": "在过线 Layer 1 底座上加入 2-ply 单智能体最优响应反驳猎手 phi（含热身宽限软重置，phi 前向算力 100% 计入同一总评估预算），对比 pgrm_l1。",
        "device": device_label,
        "budget": {"value": 5, "unit": "独立种子 × 100% 共享总前向评估预算"},
        "metric": {
            "key": "l2_exploitability_mean",
            "label": labels["l2_exploitability_mean"],
            "unit": "分",
            "direction": "lower",
        },
        "labels": labels,
        "noise": None,
    })


def _save_l2_artifacts(save_dir: Path | None, game_name: str, seed: int, res: dict) -> None:
    if save_dir is None:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res["model"].state_dict(), save_dir / f"{game_name}_pgrm_l2_s{seed}.pt")
    adv_wins = res.get("adv_win_trajectories", [])
    if adv_wins:
        tokens = np.concatenate([t.tokens for t in adv_wins], axis=0).astype(np.uint8)
        actions = np.concatenate([t.actions for t in adv_wins], axis=0).astype(np.int16)
        lengths = np.array([len(t.actions) for t in adv_wins], dtype=np.int16)
        terms = np.array([t.terminal_val for t in adv_wins], dtype=np.float32)
        parities = np.array([int(t.phi_parity or 0) for t in adv_wins], dtype=np.int8)
        outcomes = np.array([float(t.phi_outcome or 0.0) for t in adv_wins], dtype=np.float32)
        np.savez_compressed(
            save_dir / f"{game_name}_adv_wins_s{seed}.npz",
            tokens=tokens, actions=actions, lengths=lengths,
            terminal_vals=terms, phi_parities=parities, phi_outcomes=outcomes,
        )


def run_solved_l2(
    game_name: str,
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    run_prefix: str = "pgrm-l2",
    track_id: str = TRACK_L2,
    field_weight: float,
    save_dir: Path | None,
    smoke: bool,
) -> dict:
    game = GAMES[game_name]
    b = dict(L2_BUDGETS[game_name])
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = f"{run_prefix}-{game_name}"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title=f"{game.title} · PGRM Gate L2 在线破绽猎手验证",
        track=track_id,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change="严格等前向评估预算对照：pgrm_l1 vs pgrm_l2（20%评估配额分配给在线2-ply猎手 phi 含双边全额计账与热身宽限软重置）。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"mode": "solved", "budget": b, "smoke": smoke, "field_weight": field_weight})
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game)
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026)
    ref_baselines = eval_reference_baselines(eval_set)

    arms = ("pgrm_l1", "pgrm_l2")
    all_results: dict[str, list[dict]] = {a: [] for a in arms}
    total_units = len(arms) * len(seeds)
    done_units = 0
    eval_posthoc = game_name in ("four", "c54")

    run.stage("training")
    for arm in arms:
        for seed in seeds:
            cfg = ArmConfig(arm=arm, field_weight=field_weight)
            res = run_arm(
                game, truth, eval_set, cfg,
                seed=seed, rounds=b["rounds"],
                evals_per_round=b["evals_per_round"],
                train_steps_per_round=b["train_steps"],
                device=device, eval_every=b["eval_every"],
            )
            last_tau = res["history"][-1]["tau"]
            search_metrics = evaluate_search_policy(
                game, res["model"], eval_set, device,
                mode="fe", n_evals_per_root=16,
                n_states=min(256, len(eval_set.states)),
                tau=last_tau,
            )
            posthoc = None
            if eval_posthoc:
                posthoc = evaluate_posthoc_exploiter(
                    game, res["model"], device,
                    rounds=3 if smoke else 10,
                    evals_per_round=640 if smoke else 2400,
                    train_steps=15 if smoke else 100,
                    field_weight=field_weight,
                    seed=1000 + seed,
                    n_eval_openings=5 if smoke else 50,
                )
            if arm == "pgrm_l2":
                _save_l2_artifacts(save_dir, game_name, seed, res)

            all_results[arm].append({
                "seed": seed,
                "param_count": res["param_count"],
                "history": res["history"],
                "search16": search_metrics,
                "posthoc_exploiter": posthoc,
            })
            done_units += 1
            run.progress(done_units, total_units, "组（臂×种子）")
            last = res["history"][-1]
            ph_str = f" heldout_exp={posthoc['heldout_exploiter_score']:.3f}" if posthoc else ""
            phi_str = f" phi_s={last.get('phi_score', 0.0):.2f} rst={last.get('phi_resets', 0)} adv_w={last.get('adv_win_count', 0)}" if arm == "pgrm_l2" else ""
            print(
                f"[l2:{game_name}] arm={arm} seed={seed} expl={last['exploitability']:.3f} "
                f"err={last['val_class_err']:.4f} reg={last['move_regret']:.4f} evals={last['cum_nn_evals']}"
                f"{ph_str}{phi_str} t={last['wall_seconds']:.1f}s",
                flush=True,
            )

    n_ckpts = len(all_results["pgrm_l2"][0]["history"])
    for idx in range(n_ckpts):
        step = all_results["pgrm_l2"][0]["history"][idx]["round"]
        secs = sum(all_results[a][0]["history"][idx]["wall_seconds"] for a in arms)
        run.point(step, secs, {
            "l2_exploitability_mean": float(np.mean([r["history"][idx]["exploitability"] for r in all_results["pgrm_l2"]])),
            "l1_exploitability_mean": float(np.mean([r["history"][idx]["exploitability"] for r in all_results["pgrm_l1"]])),
            "pgrm_l2_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["pgrm_l2"]])),
            "pgrm_l1_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["pgrm_l1"]])),
        })

    run.stage("evaluating")
    l1_expls = [float(r["history"][-1]["exploitability"]) for r in all_results["pgrm_l1"]]
    l2_expls = [float(r["history"][-1]["exploitability"]) for r in all_results["pgrm_l2"]]
    l1_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["pgrm_l1"]]
    l2_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["pgrm_l2"]]
    l1_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["pgrm_l1"]]
    l2_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["pgrm_l2"]]

    reg_stats = exact_paired_stats(l1_regs, l2_regs)
    err_stats = exact_paired_stats(l1_errs, l2_errs)
    l1_mean_expl = float(np.mean(l1_expls))
    l2_mean_expl = float(np.mean(l2_expls))
    l1_worst_expl = float(max(l1_expls))
    l2_worst_expl = float(max(l2_expls))
    l1_zero = float(sum(1 for e in l1_expls if e == 0.0))
    l2_zero = float(sum(1 for e in l2_expls if e == 0.0))
    l1_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["pgrm_l1"]]))
    l2_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["pgrm_l2"]]))

    metrics = {
        "l2_exploitability_mean": l2_mean_expl,
        "l1_exploitability_mean": l1_mean_expl,
        "l2_exploitability_worst": l2_worst_expl,
        "l1_exploitability_worst": l1_worst_expl,
        "l2_zero_expl_count": l2_zero,
        "l1_zero_expl_count": l1_zero,
        "pgrm_l2_move_regret": reg_stats["cand_mean"],
        "pgrm_l1_move_regret": reg_stats["baseline_mean"],
        "pgrm_l2_val_class_err": err_stats["cand_mean"],
        "pgrm_l1_val_class_err": err_stats["baseline_mean"],
        "regret_drop_pct": reg_stats["drop_pct"],
        "err_drop_pct": err_stats["drop_pct"],
        "pgrm_l2_search16_regret": l2_s16,
        "pgrm_l1_search16_regret": l1_s16,
    }
    heldout_drop = 0.0
    if eval_posthoc:
        l1_h = float(np.mean([r["posthoc_exploiter"]["heldout_exploiter_score"] for r in all_results["pgrm_l1"]]))
        l2_h = float(np.mean([r["posthoc_exploiter"]["heldout_exploiter_score"] for r in all_results["pgrm_l2"]]))
        heldout_drop = (l1_h - l2_h) * 100.0
        metrics["l2_heldout_exploiter_score"] = l2_h
        metrics["l1_heldout_exploiter_score"] = l1_h
        metrics["heldout_exploiter_drop"] = heldout_drop

    adv_improved = (
        (l2_mean_expl < l1_mean_expl)
        or (l2_zero > l1_zero)
        or (eval_posthoc and (heldout_drop >= 3.0))
    )
    no_regress = (reg_stats["drop_pct"] > -5.0) and (err_stats["drop_pct"] > -5.0)
    if smoke:
        decision = "inconclusive"
    elif adv_improved and no_regress:
        decision = "pass"
    else:
        decision = "fail"

    record._write_json(Path(run.dir) / "details.json", {
        "mode": "solved",
        "game": game_name,
        "states_total": len(truth),
        "eval_set_size": len(eval_set.states),
        "reference_baselines": ref_baselines,
        "paired_stats": {"move_regret": reg_stats, "val_class_err": err_stats},
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    note = (
        f"expl均值 l1={l1_mean_expl:.3f}({int(l1_zero)}/{len(seeds)}归零) -> "
        f"l2={l2_mean_expl:.3f}({int(l2_zero)}/{len(seeds)}归零)；"
        f"失分 {reg_stats['baseline_mean']:.4f}->{reg_stats['cand_mean']:.4f}({reg_stats['drop_pct']:+.1f}%)；"
        f"错判 {err_stats['baseline_mean']:.4f}->{err_stats['cand_mean']:.4f}({err_stats['drop_pct']:+.1f}%)"
    )
    if eval_posthoc:
        note += f"；后验猎手攻击得分 l1={metrics['l1_heldout_exploiter_score']:.3f} -> l2={metrics['l2_heldout_exploiter_score']:.3f}"
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。",
        verdict={"decision": decision, "note": note, "rule": RULE_L2_SOLVED},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_othello6_l2(
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    run_prefix: str = "pgrm-l2",
    track_id: str = TRACK_L2,
    field_weight: float,
    save_dir: Path | None,
    smoke: bool,
) -> dict:
    game_name = "othello6"
    game = GAMES[game_name]
    b = dict(L2_BUDGETS[game_name])
    n_openings = 5 if smoke else 50
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = f"{run_prefix}-othello6"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title="6×6 黑白棋 · PGRM Gate L2 在线破绽猎手验证",
        track=track_id,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change=f"严格等前向评估预算对照：pgrm_l1 vs pgrm_l2（32手翻转棋，含双人换先对打、对阵 AB3 及独立后验猎手攻击测试）。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2211.00241", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"mode": "othello6", "budget": b, "n_openings": n_openings, "smoke": smoke, "field_weight": field_weight})
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    openings = generate_diverse_openings(game, n_openings, plies=4, seed=2026)
    ab3 = AlphaBetaAgent(game, depth=3)

    arms = ("pgrm_l1", "pgrm_l2")
    all_results: dict[str, list[dict]] = {a: [] for a in arms}
    models_by_arm_seed: dict[tuple[str, int], tuple[torch.nn.Module, float]] = {}
    total_units = len(arms) * len(seeds)
    done_units = 0

    run.stage("training")
    for arm in arms:
        for seed in seeds:
            cfg = ArmConfig(arm=arm, field_weight=field_weight)
            res = run_arm(
                game, None, None, cfg,
                seed=seed, rounds=b["rounds"],
                evals_per_round=b["evals_per_round"],
                train_steps_per_round=b["train_steps"],
                device=device, eval_every=b["eval_every"],
            )
            models_by_arm_seed[(arm, seed)] = (res["model"], float(res["history"][-1]["tau"]))
            if arm == "pgrm_l2":
                _save_l2_artifacts(save_dir, game_name, seed, res)
            all_results[arm].append({
                "seed": seed,
                "param_count": res["param_count"],
                "history": res["history"],
            })
            done_units += 1
            run.progress(done_units, total_units, "组（臂×种子）")
            last = res["history"][-1]
            print(
                f"[l2:othello6] arm={arm} seed={seed} loss={last['train_loss']:.4f} "
                f"evals={last['cum_nn_evals']} t={last['wall_seconds']:.1f}s",
                flush=True,
            )

    n_ckpts = len(all_results["pgrm_l2"][0]["history"])
    for idx in range(n_ckpts):
        step = all_results["pgrm_l2"][0]["history"][idx]["round"]
        secs = sum(all_results[a][0]["history"][idx]["wall_seconds"] for a in arms)
        run.point(step, secs, {
            f"{a}_train_loss": float(np.mean([r["history"][idx]["train_loss"] for r in all_results[a]]))
            for a in arms
        })

    run.stage("evaluating")
    arena_matches: dict[str, list[dict]] = {
        "pgrm_l2_vs_pgrm_l1": [],
        "pgrm_l2_vs_pgrm_l1_search16": [],
        "pgrm_l2_vs_ab3": [],
        "pgrm_l1_vs_ab3": [],
    }
    posthoc_by_arm: dict[str, list[dict]] = {a: [] for a in arms}

    for seed in seeds:
        agents_pure = {
            a: PolicyAgent(game, models_by_arm_seed[(a, seed)][0], device, tau=models_by_arm_seed[(a, seed)][1], search_evals=0)
            for a in arms
        }
        agents_s16 = {
            a: PolicyAgent(game, models_by_arm_seed[(a, seed)][0], device, tau=models_by_arm_seed[(a, seed)][1], search_evals=16)
            for a in arms
        }
        arena_matches["pgrm_l2_vs_pgrm_l1"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l2"], agents_pure["pgrm_l1"], openings)})
        arena_matches["pgrm_l2_vs_pgrm_l1_search16"].append({"seed": seed, **play_paired_match(game, agents_s16["pgrm_l2"], agents_s16["pgrm_l1"], openings)})
        arena_matches["pgrm_l2_vs_ab3"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l2"], ab3, openings)})
        arena_matches["pgrm_l1_vs_ab3"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l1"], ab3, openings)})

        for a in arms:
            ph = evaluate_posthoc_exploiter(
                game, models_by_arm_seed[(a, seed)][0], device,
                rounds=3 if smoke else 10,
                evals_per_round=640 if smoke else 3200,
                train_steps=15 if smoke else 100,
                field_weight=field_weight,
                seed=2000 + seed,
                n_eval_openings=n_openings,
            )
            posthoc_by_arm[a].append({"seed": seed, **ph})

        print(
            f"[l2:othello6:eval] seed={seed} l2_vs_l1={arena_matches['pgrm_l2_vs_pgrm_l1'][-1]['score_a']:.3f} "
            f"s16={arena_matches['pgrm_l2_vs_pgrm_l1_search16'][-1]['score_a']:.3f} "
            f"l2_ab3={arena_matches['pgrm_l2_vs_ab3'][-1]['score_a']:.3f} "
            f"heldout(l1->l2)={posthoc_by_arm['pgrm_l1'][-1]['heldout_exploiter_score']:.3f}->{posthoc_by_arm['pgrm_l2'][-1]['heldout_exploiter_score']:.3f}",
            flush=True,
        )

    def _agg(key: str) -> float:
        items = arena_matches[key]
        tot_g = sum(x["games"] for x in items)
        tot_p = sum(x["wins_a"] + 0.5 * x["draws"] for x in items)
        return float(tot_p / max(1, tot_g))

    s_l2_l1 = _agg("pgrm_l2_vs_pgrm_l1")
    s16_l2_l1 = _agg("pgrm_l2_vs_pgrm_l1_search16")
    s_l2_ab3 = _agg("pgrm_l2_vs_ab3")
    s_l1_ab3 = _agg("pgrm_l1_vs_ab3")
    l1_h = float(np.mean([x["heldout_exploiter_score"] for x in posthoc_by_arm["pgrm_l1"]]))
    l2_h = float(np.mean([x["heldout_exploiter_score"] for x in posthoc_by_arm["pgrm_l2"]]))
    h_drop = (l1_h - l2_h) * 100.0

    improved = (s_l2_l1 > 0.52) or (s16_l2_l1 > 0.52) or (h_drop >= 3.0)
    if smoke:
        decision = "inconclusive"
    elif improved and s_l2_l1 >= 0.48:
        decision = "pass"
    else:
        decision = "fail"

    metrics = {
        "pgrm_l2_vs_pgrm_l1_score": s_l2_l1,
        "pgrm_l2_vs_pgrm_l1_search16_score": s16_l2_l1,
        "pgrm_l2_vs_ab3_score": s_l2_ab3,
        "pgrm_l1_vs_ab3_score": s_l1_ab3,
        "l2_heldout_exploiter_score": l2_h,
        "l1_heldout_exploiter_score": l1_h,
        "heldout_exploiter_drop": h_drop,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "mode": "othello6",
        "game": game_name,
        "n_openings": n_openings,
        "arena_matches": arena_matches,
        "posthoc_exploiter": posthoc_by_arm,
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    note = (
        f"l2 vs l1 纯网络={s_l2_l1*100:.1f}% / 16-eval搜索={s16_l2_l1*100:.1f}%；"
        f"vs AB3: l1={s_l1_ab3*100:.1f}% vs l2={s_l2_ab3*100:.1f}%；"
        f"后验猎手攻击得分 l1={l1_h:.3f} -> l2={l2_h:.3f}"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。",
        verdict={"decision": decision, "note": note, "rule": RULE_L2_O6},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--mode", required=True, choices=["solved", "othello6"])
    ap.add_argument("--games", default="four", help="Comma-separated solved games for --mode solved")
    ap.add_argument("--seeds", default="", help="Optional comma-separated seed override")
    ap.add_argument("--run-prefix", default="pgrm-l2")
    ap.add_argument("--track", default=TRACK_L2)
    ap.add_argument("--field-weight", type=float, default=0.05)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cpu-threads", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    if args.seeds.strip():
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    elif args.mode == "solved":
        seeds = list(DEFAULT_SEEDS_SOLVED)
    else:
        seeds = list(DEFAULT_SEEDS_O6)

    declare_l2_track(args.records, _device_label(device), track_id=args.track)
    if args.mode == "solved":
        for g in [x.strip() for x in args.games.split(",") if x.strip()]:
            out = run_solved_l2(
                g, seeds, args.records, device,
                run_prefix=args.run_prefix, track_id=args.track,
                field_weight=args.field_weight, save_dir=args.save_dir, smoke=args.smoke,
            )
            print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    else:
        out = run_othello6_l2(
            seeds, args.records, device,
            run_prefix=args.run_prefix, track_id=args.track,
            field_weight=args.field_weight, save_dir=args.save_dir, smoke=args.smoke,
        )
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
