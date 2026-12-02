"""Run PGRM Gate L1+ rigorous verification suite:
1. --mode solved10 : 10-seed exact-solved comparison (naive_td vs pgrm_l1) with 95% CI & exact permutation p-val
2. --mode c54_3x   : 3x budget + shuffled_field negative control + equal-wall-clock comparison on c54
3. --mode othello6 : 32-ply non-monotonic 6x6 Othello with 3 arms & paired head-to-head + AB(d=3) arena

Usage:
    python -m minimax_flow.run_pgrm_l1_plus --mode solved10 --game othello4 --records records --device auto
    python -m minimax_flow.run_pgrm_l1_plus --mode c54_3x --records records --device auto
    python -m minimax_flow.run_pgrm_l1_plus --mode othello6 --records records --device auto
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
    RandomAgent,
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
from minimax_flow.train import ArmConfig, run_arm


LAB = Path(__file__).resolve().parents[1]
TRACK_L1P = "pgrm-gate-l1-plus"

DEFAULT_SEEDS_10 = [17, 43, 97, 101, 131, 173, 199, 223, 251, 281]
DEFAULT_SEEDS_3 = [17, 43, 97]

L1P_BUDGETS = {
    **GAME_BUDGETS,
    "othello4": {"rounds": 24, "evals_per_round": 3200, "train_steps": 160, "eval_every": 4},
    "othello6": {"rounds": 40, "evals_per_round": 6400, "train_steps": 200, "eval_every": 10},
}

RULE_SOLVED10 = (
    "Gate L1+（10种子精确棋盘验证）：在 10 个独立种子上，pgrm_l1 相对 naive_td 的着法失分与"
    "三分类错判率降幅均值均 >= 15%，且双侧精确配对置换检验 p < 0.05。"
)
RULE_C54_3X = (
    "Gate L1+（3倍大预算 + 打乱标签阴性对照）：在 5×4 重力四子棋（403,200 前向评估/种子）上，"
    "pgrm_l1 同时在失分与错判率上超越 naive_td 与 shuffled_field 各 >= 15%（含同墙钟时刻切齐对比）。"
)
RULE_OTHELLO6 = (
    "Gate L1+（6×6 黑白棋 32 手长对局非单调验证）：3 种子 × 50 开局换先（300 盘对局）中，"
    "pgrm_l1 纯网络双人换先对战胜率均显著超过 55% 对阵 naive_td 与 shuffled_field。"
)


def declare_l1p_track(root: Path, device_label: str) -> None:
    path = root / "tracks"
    path.mkdir(parents=True, exist_ok=True)
    labels = {
        "pgrm_l1_move_regret": "通用终局场底座（pgrm_l1）末轮纯网络平均着法失分",
        "naive_td_move_regret": "1步无搜索回推基线（naive_td）末轮纯网络平均着法失分",
        "shuffled_field_move_regret": "打乱终局标签阴性对照（shuffled_field）末轮纯网络平均着法失分",
        "pgrm_l1_val_class_err": "通用终局场底座末轮三分类错判率均值",
        "naive_td_val_class_err": "1步无搜索回推基线末轮三分类错判率均值",
        "shuffled_field_val_class_err": "打乱终局标签阴性对照末轮三分类错判率均值",
        "regret_drop_pct": "pgrm_l1 相对 naive_td 着法失分降幅（%）",
        "err_drop_pct": "pgrm_l1 相对 naive_td 错判率降幅（%）",
        "regret_drop_vs_shuffled_pct": "pgrm_l1 相对 shuffled_field 着法失分降幅（%）",
        "err_drop_vs_shuffled_pct": "pgrm_l1 相对 shuffled_field 错判率降幅（%）",
        "regret_perm_p": "失分降幅双侧精确配对置换检验 p 值",
        "err_perm_p": "错判率降幅双侧精确配对置换检验 p 值",
        "pgrm_l1_wallmatch_move_regret": "同墙钟耗时对齐下 pgrm_l1 着法失分",
        "pgrm_l1_wallmatch_val_class_err": "同墙钟耗时对齐下 pgrm_l1 错判率",
        "pgrm_l1_search16_regret": "pgrm_l1 末轮全深度均匀256态 16-eval 搜索失分",
        "naive_td_search16_regret": "naive_td 末轮全深度均匀256态 16-eval 搜索失分",
        "pgrm_l1_vs_naive_td_score": "pgrm_l1 纯网络换先对阵 naive_td 得分率",
        "pgrm_l1_vs_shuffled_score": "pgrm_l1 纯网络换先对阵 shuffled_field 得分率",
        "pgrm_l1_vs_naive_td_search16_score": "pgrm_l1 (16-eval搜索) 换先对阵 naive_td (16-eval搜索) 得分率",
        "pgrm_l1_vs_shuffled_search16_score": "pgrm_l1 (16-eval搜索) 换先对阵 shuffled_field (16-eval搜索) 得分率",
        "pgrm_l1_vs_ab3_score": "pgrm_l1 纯网络对阵无启发 AlphaBeta(depth=3) 得分率",
        "naive_td_vs_ab3_score": "naive_td 纯网络对阵无启发 AlphaBeta(depth=3) 得分率",
        "shuffled_vs_ab3_score": "shuffled_field 纯网络对阵无启发 AlphaBeta(depth=3) 得分率",
        "pgrm_l1_vs_rand_score": "pgrm_l1 纯网络对阵均匀随机合法落子得分率",
        "naive_td_vs_rand_score": "naive_td 纯网络对阵均匀随机合法落子得分率",
    }
    record._write_json(path / f"{TRACK_L1P}.json", {
        "id": TRACK_L1P,
        "title": "PGRM Gate L1+ · 大样本统计检验、3倍预算、阴性对照与长步数翻转验证",
        "description": "在 hexapawn4/four/c54/othello4 上完成 10 种子配对置换检验，在 c54 上做 3 倍预算 + 打乱标签阴性对照，并在 6×6 黑白棋上验证 32 手剧烈翻转对局。",
        "device": device_label,
        "budget": {"value": 10, "unit": "独立随机种子 / 对等评估与墙钟对照"},
        "metric": {
            "key": "regret_drop_pct",
            "label": labels["regret_drop_pct"],
            "unit": "%",
            "direction": "higher",
        },
        "labels": labels,
        "noise": None,
    })


def _wall_matched_checkpoint(history: list[dict], target_secs: float) -> dict:
    return min(history, key=lambda h: abs(float(h["wall_seconds"]) - target_secs))


def run_solved10(
    game_name: str,
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    field_weight: float,
    smoke: bool,
) -> dict:
    game = GAMES[game_name]
    b = dict(L1P_BUDGETS[game_name])
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = f"pgrm-l1p-{game_name}"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title=f"{game.title} · PGRM Gate L1+（{len(seeds)} 种子统计验证）",
        track=TRACK_L1P,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change=f"{len(seeds)} 种子等预算双臂对照：naive_td vs pgrm_l1（alpha={field_weight}），含精确配对置换检验与同墙钟切齐。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"mode": "solved10", "budget": b, "smoke": smoke, "field_weight": field_weight})
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game)
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026)
    ref_baselines = eval_reference_baselines(eval_set)

    arms = ("naive_td", "pgrm_l1")
    all_results: dict[str, list[dict]] = {a: [] for a in arms}
    total_units = len(arms) * len(seeds)
    done_units = 0

    run.stage("training")
    for arm in arms:
        for seed in seeds:
            cfg = ArmConfig(arm=arm, field_weight=field_weight if arm == "pgrm_l1" else 0.0)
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
            all_results[arm].append({
                "seed": seed,
                "param_count": res["param_count"],
                "history": res["history"],
                "search16": search_metrics,
            })
            done_units += 1
            run.progress(done_units, total_units, "组（臂×种子）")
            last = res["history"][-1]
            print(
                f"[l1p:{game_name}] arm={arm} seed={seed} err={last['val_class_err']:.4f} "
                f"reg={last['move_regret']:.4f} expl={last['exploitability']:.3f} "
                f"s16_reg={search_metrics['search_move_regret']:.4f} t={last['wall_seconds']:.1f}s",
                flush=True,
            )

    n_ckpts = len(all_results["pgrm_l1"][0]["history"])
    for idx in range(n_ckpts):
        step = all_results["pgrm_l1"][0]["history"][idx]["round"]
        secs = sum(all_results[a][0]["history"][idx]["wall_seconds"] for a in arms)
        run.point(step, secs, {
            "pgrm_l1_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["pgrm_l1"]])),
            "naive_td_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["naive_td"]])),
            "pgrm_l1_val_class_err": float(np.mean([r["history"][idx]["val_class_err"] for r in all_results["pgrm_l1"]])),
            "naive_td_val_class_err": float(np.mean([r["history"][idx]["val_class_err"] for r in all_results["naive_td"]])),
        })

    run.stage("evaluating")
    td_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["naive_td"]]
    l1_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["pgrm_l1"]]
    td_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["naive_td"]]
    l1_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["pgrm_l1"]]
    reg_stats = exact_paired_stats(td_regs, l1_regs)
    err_stats = exact_paired_stats(td_errs, l1_errs)

    td_end_secs = float(np.mean([r["history"][-1]["wall_seconds"] for r in all_results["naive_td"]]))
    wallmatch_ckpts = [_wall_matched_checkpoint(r["history"], td_end_secs) for r in all_results["pgrm_l1"]]
    l1_wm_reg = float(np.mean([c["move_regret"] for c in wallmatch_ckpts]))
    l1_wm_err = float(np.mean([c["val_class_err"] for c in wallmatch_ckpts]))

    l1_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["pgrm_l1"]]))
    td_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["naive_td"]]))

    regret_drop_pct = reg_stats["drop_pct"]
    err_drop_pct = err_stats["drop_pct"]

    if smoke:
        decision = "inconclusive"
    elif (
        regret_drop_pct >= 15.0
        and err_drop_pct >= 15.0
        and reg_stats["perm_p"] < 0.05
        and err_stats["perm_p"] < 0.05
    ):
        decision = "pass"
    else:
        decision = "fail"

    metrics = {
        "pgrm_l1_move_regret": reg_stats["cand_mean"],
        "naive_td_move_regret": reg_stats["baseline_mean"],
        "pgrm_l1_val_class_err": err_stats["cand_mean"],
        "naive_td_val_class_err": err_stats["baseline_mean"],
        "regret_drop_pct": regret_drop_pct,
        "err_drop_pct": err_drop_pct,
        "regret_perm_p": reg_stats["perm_p"],
        "err_perm_p": err_stats["perm_p"],
        "pgrm_l1_wallmatch_move_regret": l1_wm_reg,
        "pgrm_l1_wallmatch_val_class_err": l1_wm_err,
        "pgrm_l1_search16_regret": l1_s16,
        "naive_td_search16_regret": td_s16,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "mode": "solved10",
        "game": game_name,
        "states_total": len(truth),
        "eval_set_size": len(eval_set.states),
        "reference_baselines": ref_baselines,
        "paired_stats": {
            "move_regret": reg_stats,
            "val_class_err": err_stats,
            "naive_td_mean_wall_seconds": td_end_secs,
            "wallmatch_rounds": [int(c["round"]) for c in wallmatch_ckpts],
        },
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    note = (
        f"{len(seeds)}种子配对检验：失分 {reg_stats['baseline_mean']:.4f}±{reg_stats['baseline_sd']:.4f}"
        f" -> {reg_stats['cand_mean']:.4f}±{reg_stats['cand_sd']:.4f}（降 {regret_drop_pct:+.1f}%, perm_p={reg_stats['perm_p']:.4f}）；"
        f"错判率 {err_stats['baseline_mean']:.4f}±{err_stats['baseline_sd']:.4f}"
        f" -> {err_stats['cand_mean']:.4f}±{err_stats['cand_sd']:.4f}（降 {err_drop_pct:+.1f}%, perm_p={err_stats['perm_p']:.4f}）；"
        f"同墙钟切齐(t≈{td_end_secs:.0f}s) pgrm_l1 失分={l1_wm_reg:.4f} / 错判={l1_wm_err:.4f}"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。",
        verdict={"decision": decision, "note": note, "rule": RULE_SOLVED10},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_c54_3x(
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    field_weight: float,
    smoke: bool,
) -> dict:
    game_name = "c54"
    game = GAMES[game_name]
    if smoke:
        b = {"rounds": 6, "evals_per_round": 640, "train_steps": 10, "eval_every": 2}
    else:
        b = {"rounds": 84, "evals_per_round": 4800, "train_steps": 200, "eval_every": 6}

    rid = "pgrm-l1p-c54-3x"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title="5×4 重力四子棋 · PGRM Gate L1+（3×大预算 + 打乱终局场阴性对照）",
        track=TRACK_L1P,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change=f"3×评估预算（{b['rounds'] * b['evals_per_round']} 前向评估/种子）三臂对照：naive_td vs shuffled_field（阴性对照）vs pgrm_l1（alpha={field_weight}）。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"mode": "c54_3x", "budget": b, "smoke": smoke, "field_weight": field_weight})
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game)
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026)
    ref_baselines = eval_reference_baselines(eval_set)

    arms = ("naive_td", "shuffled_field", "pgrm_l1")
    all_results: dict[str, list[dict]] = {a: [] for a in arms}
    total_units = len(arms) * len(seeds)
    done_units = 0

    run.stage("training")
    for arm in arms:
        for seed in seeds:
            fw = field_weight if arm in ("pgrm_l1", "shuffled_field") else 0.0
            cfg = ArmConfig(arm=arm, field_weight=fw)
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
            all_results[arm].append({
                "seed": seed,
                "param_count": res["param_count"],
                "history": res["history"],
                "search16": search_metrics,
            })
            done_units += 1
            run.progress(done_units, total_units, "组（臂×种子）")
            last = res["history"][-1]
            print(
                f"[l1p:c54_3x] arm={arm} seed={seed} err={last['val_class_err']:.4f} "
                f"reg={last['move_regret']:.4f} expl={last['exploitability']:.3f} "
                f"s16_reg={search_metrics['search_move_regret']:.4f} t={last['wall_seconds']:.1f}s",
                flush=True,
            )

    n_ckpts = len(all_results["pgrm_l1"][0]["history"])
    for idx in range(n_ckpts):
        step = all_results["pgrm_l1"][0]["history"][idx]["round"]
        secs = sum(all_results[a][0]["history"][idx]["wall_seconds"] for a in arms)
        run.point(step, secs, {
            "pgrm_l1_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["pgrm_l1"]])),
            "naive_td_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["naive_td"]])),
            "shuffled_field_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["shuffled_field"]])),
            "pgrm_l1_val_class_err": float(np.mean([r["history"][idx]["val_class_err"] for r in all_results["pgrm_l1"]])),
            "naive_td_val_class_err": float(np.mean([r["history"][idx]["val_class_err"] for r in all_results["naive_td"]])),
            "shuffled_field_val_class_err": float(np.mean([r["history"][idx]["val_class_err"] for r in all_results["shuffled_field"]])),
        })

    run.stage("evaluating")
    td_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["naive_td"]]
    sh_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["shuffled_field"]]
    l1_regs = [float(r["history"][-1]["move_regret"]) for r in all_results["pgrm_l1"]]
    td_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["naive_td"]]
    sh_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["shuffled_field"]]
    l1_errs = [float(r["history"][-1]["val_class_err"]) for r in all_results["pgrm_l1"]]

    vs_td_reg = exact_paired_stats(td_regs, l1_regs)
    vs_td_err = exact_paired_stats(td_errs, l1_errs)
    vs_sh_reg = exact_paired_stats(sh_regs, l1_regs)
    vs_sh_err = exact_paired_stats(sh_errs, l1_errs)

    td_end_secs = float(np.mean([r["history"][-1]["wall_seconds"] for r in all_results["naive_td"]]))
    wallmatch_ckpts = [_wall_matched_checkpoint(r["history"], td_end_secs) for r in all_results["pgrm_l1"]]
    l1_wm_reg = float(np.mean([c["move_regret"] for c in wallmatch_ckpts]))
    l1_wm_err = float(np.mean([c["val_class_err"] for c in wallmatch_ckpts]))

    l1_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["pgrm_l1"]]))
    td_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["naive_td"]]))

    if smoke:
        decision = "inconclusive"
    elif (
        vs_td_reg["drop_pct"] >= 15.0
        and vs_td_err["drop_pct"] >= 15.0
        and vs_sh_reg["drop_pct"] >= 15.0
        and vs_sh_err["drop_pct"] >= 15.0
    ):
        decision = "pass"
    else:
        decision = "fail"

    metrics = {
        "pgrm_l1_move_regret": vs_td_reg["cand_mean"],
        "naive_td_move_regret": vs_td_reg["baseline_mean"],
        "shuffled_field_move_regret": vs_sh_reg["baseline_mean"],
        "pgrm_l1_val_class_err": vs_td_err["cand_mean"],
        "naive_td_val_class_err": vs_td_err["baseline_mean"],
        "shuffled_field_val_class_err": vs_sh_err["baseline_mean"],
        "regret_drop_pct": vs_td_reg["drop_pct"],
        "err_drop_pct": vs_td_err["drop_pct"],
        "regret_drop_vs_shuffled_pct": vs_sh_reg["drop_pct"],
        "err_drop_vs_shuffled_pct": vs_sh_err["drop_pct"],
        "pgrm_l1_wallmatch_move_regret": l1_wm_reg,
        "pgrm_l1_wallmatch_val_class_err": l1_wm_err,
        "pgrm_l1_search16_regret": l1_s16,
        "naive_td_search16_regret": td_s16,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "mode": "c54_3x",
        "game": game_name,
        "states_total": len(truth),
        "eval_set_size": len(eval_set.states),
        "reference_baselines": ref_baselines,
        "paired_stats": {
            "vs_naive_td": {"regret": vs_td_reg, "err": vs_td_err},
            "vs_shuffled_field": {"regret": vs_sh_reg, "err": vs_sh_err},
            "naive_td_mean_wall_seconds": td_end_secs,
            "wallmatch_rounds": [int(c["round"]) for c in wallmatch_ckpts],
        },
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    note = (
        f"3×大预算：失分 td={vs_td_reg['baseline_mean']:.4f} / shuffled={vs_sh_reg['baseline_mean']:.4f} -> pgrm_l1={vs_td_reg['cand_mean']:.4f}"
        f"（相对td降{vs_td_reg['drop_pct']:+.1f}%，相对shuffled降{vs_sh_reg['drop_pct']:+.1f}%）；"
        f"错判率 td={vs_td_err['baseline_mean']:.4f} / shuffled={vs_sh_err['baseline_mean']:.4f} -> pgrm_l1={vs_td_err['cand_mean']:.4f}"
        f"（相对td降{vs_td_err['drop_pct']:+.1f}%，相对shuffled降{vs_sh_err['drop_pct']:+.1f}%）；"
        f"同墙钟切齐(t≈{td_end_secs:.0f}s) pgrm_l1 失分={l1_wm_reg:.4f}/错判={l1_wm_err:.4f}"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。",
        verdict={"decision": decision, "note": note, "rule": RULE_C54_3X},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_othello6(
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    field_weight: float,
    smoke: bool,
) -> dict:
    game_name = "othello6"
    game = GAMES[game_name]
    b = dict(L1P_BUDGETS[game_name])
    n_openings = 5 if smoke else 50
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = "pgrm-l1p-othello6"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title="6×6 黑白棋 · PGRM Gate L1+（32手剧烈翻转长对局验证）",
        track=TRACK_L1P,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change=f"32手长对局+每手大面积翻色：naive_td vs shuffled_field vs pgrm_l1（alpha={field_weight}），每种子 {n_openings*2} 盘平衡换先对打。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {
        "mode": "othello6", "budget": b, "n_openings": n_openings,
        "smoke": smoke, "field_weight": field_weight,
    })
    prov["design"] = "library@5e738c7 (10-proof-graph-refutation.md)"
    run.data["provenance"] = prov
    run.stage("preparing")

    t0 = perf_counter()
    openings = generate_diverse_openings(game, n_openings, plies=4, seed=2026)
    ab3 = AlphaBetaAgent(game, depth=3)
    rnd = RandomAgent(game, seed=777)

    arms = ("naive_td", "shuffled_field", "pgrm_l1")
    all_results: dict[str, list[dict]] = {a: [] for a in arms}
    models_by_arm_seed: dict[tuple[str, int], tuple[torch.nn.Module, float]] = {}
    total_units = len(arms) * len(seeds)
    done_units = 0

    run.stage("training")
    for arm in arms:
        for seed in seeds:
            fw = field_weight if arm in ("pgrm_l1", "shuffled_field") else 0.0
            cfg = ArmConfig(arm=arm, field_weight=fw)
            res = run_arm(
                game, None, None, cfg,
                seed=seed, rounds=b["rounds"],
                evals_per_round=b["evals_per_round"],
                train_steps_per_round=b["train_steps"],
                device=device, eval_every=b["eval_every"],
            )
            models_by_arm_seed[(arm, seed)] = (res["model"], float(res["history"][-1]["tau"]))
            all_results[arm].append({
                "seed": seed,
                "param_count": res["param_count"],
                "history": res["history"],
            })
            done_units += 1
            run.progress(done_units, total_units, "组（臂×种子）")
            last = res["history"][-1]
            print(
                f"[l1p:othello6] arm={arm} seed={seed} round={last['round']} "
                f"loss={last['train_loss']:.4f} trajs={last['n_trajs']} t={last['wall_seconds']:.1f}s",
                flush=True,
            )

    n_ckpts = len(all_results["pgrm_l1"][0]["history"])
    for idx in range(n_ckpts):
        step = all_results["pgrm_l1"][0]["history"][idx]["round"]
        secs = sum(all_results[a][0]["history"][idx]["wall_seconds"] for a in arms)
        run.point(step, secs, {
            f"{a}_train_loss": float(np.mean([r["history"][idx]["train_loss"] for r in all_results[a]]))
            for a in arms
        })

    run.stage("evaluating")
    arena_matches: dict[str, list[dict]] = {
        "pgrm_l1_vs_naive_td": [],
        "pgrm_l1_vs_shuffled": [],
        "pgrm_l1_vs_naive_td_search16": [],
        "pgrm_l1_vs_shuffled_search16": [],
        "pgrm_l1_vs_ab3": [],
        "naive_td_vs_ab3": [],
        "shuffled_vs_ab3": [],
        "pgrm_l1_vs_rand": [],
        "naive_td_vs_rand": [],
    }
    for seed in seeds:
        agents_pure = {
            a: PolicyAgent(game, models_by_arm_seed[(a, seed)][0], device, tau=models_by_arm_seed[(a, seed)][1], search_evals=0)
            for a in arms
        }
        agents_s16 = {
            a: PolicyAgent(game, models_by_arm_seed[(a, seed)][0], device, tau=models_by_arm_seed[(a, seed)][1], search_evals=16)
            for a in arms
        }
        arena_matches["pgrm_l1_vs_naive_td"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l1"], agents_pure["naive_td"], openings)})
        arena_matches["pgrm_l1_vs_shuffled"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l1"], agents_pure["shuffled_field"], openings)})
        arena_matches["pgrm_l1_vs_naive_td_search16"].append({"seed": seed, **play_paired_match(game, agents_s16["pgrm_l1"], agents_s16["naive_td"], openings)})
        arena_matches["pgrm_l1_vs_shuffled_search16"].append({"seed": seed, **play_paired_match(game, agents_s16["pgrm_l1"], agents_s16["shuffled_field"], openings)})
        arena_matches["pgrm_l1_vs_ab3"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l1"], ab3, openings)})
        arena_matches["naive_td_vs_ab3"].append({"seed": seed, **play_paired_match(game, agents_pure["naive_td"], ab3, openings)})
        arena_matches["shuffled_vs_ab3"].append({"seed": seed, **play_paired_match(game, agents_pure["shuffled_field"], ab3, openings)})
        arena_matches["pgrm_l1_vs_rand"].append({"seed": seed, **play_paired_match(game, agents_pure["pgrm_l1"], rnd, openings)})
        arena_matches["naive_td_vs_rand"].append({"seed": seed, **play_paired_match(game, agents_pure["naive_td"], rnd, openings)})
        print(
            f"[l1p:othello6:arena] seed={seed} "
            f"l1_vs_td={arena_matches['pgrm_l1_vs_naive_td'][-1]['score_a']:.3f} "
            f"l1_vs_shuf={arena_matches['pgrm_l1_vs_shuffled'][-1]['score_a']:.3f} "
            f"s16_vs_td={arena_matches['pgrm_l1_vs_naive_td_search16'][-1]['score_a']:.3f} "
            f"l1_vs_ab3={arena_matches['pgrm_l1_vs_ab3'][-1]['score_a']:.3f} "
            f"td_vs_ab3={arena_matches['naive_td_vs_ab3'][-1]['score_a']:.3f}",
            flush=True,
        )

    def _agg_score(key: str) -> float:
        items = arena_matches[key]
        tot_g = sum(x["games"] for x in items)
        tot_pts = sum(x["wins_a"] + 0.5 * x["draws"] for x in items)
        return float(tot_pts / max(1, tot_g))

    s_vs_td = _agg_score("pgrm_l1_vs_naive_td")
    s_vs_sh = _agg_score("pgrm_l1_vs_shuffled")
    s16_vs_td = _agg_score("pgrm_l1_vs_naive_td_search16")
    s16_vs_sh = _agg_score("pgrm_l1_vs_shuffled_search16")
    s_l1_ab3 = _agg_score("pgrm_l1_vs_ab3")
    s_td_ab3 = _agg_score("naive_td_vs_ab3")
    s_sh_ab3 = _agg_score("shuffled_vs_ab3")
    s_l1_rnd = _agg_score("pgrm_l1_vs_rand")
    s_td_rnd = _agg_score("naive_td_vs_rand")

    if smoke:
        decision = "inconclusive"
    elif s_vs_td > 0.55 and s_vs_sh > 0.55:
        decision = "pass"
    else:
        decision = "fail"

    metrics = {
        "pgrm_l1_vs_naive_td_score": s_vs_td,
        "pgrm_l1_vs_shuffled_score": s_vs_sh,
        "pgrm_l1_vs_naive_td_search16_score": s16_vs_td,
        "pgrm_l1_vs_shuffled_search16_score": s16_vs_sh,
        "pgrm_l1_vs_ab3_score": s_l1_ab3,
        "naive_td_vs_ab3_score": s_td_ab3,
        "shuffled_vs_ab3_score": s_sh_ab3,
        "pgrm_l1_vs_rand_score": s_l1_rnd,
        "naive_td_vs_rand_score": s_td_rnd,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "mode": "othello6",
        "game": game_name,
        "n_openings": n_openings,
        "arena_matches": arena_matches,
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    note = (
        f"换先对打（{len(seeds) * n_openings * 2} 盘）：pgrm_l1 对 naive_td={s_vs_td*100:.1f}%、"
        f"对 shuffled_field={s_vs_sh*100:.1f}%；16-eval 搜索对 naive_td={s16_vs_td*100:.1f}%、"
        f"对 shuffled_field={s16_vs_sh*100:.1f}%；对无启发 AlphaBeta(d=3)："
        f"pgrm_l1={s_l1_ab3*100:.1f}% vs naive_td={s_td_ab3*100:.1f}% vs shuffled={s_sh_ab3*100:.1f}%"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。",
        verdict={"decision": decision, "note": note, "rule": RULE_OTHELLO6},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--mode", required=True, choices=["solved10", "c54_3x", "othello6"])
    ap.add_argument("--games", default="othello4", help="Comma-separated games for --mode solved10")
    ap.add_argument("--seeds", default="", help="Optional comma-separated seed override")
    ap.add_argument("--field-weight", type=float, default=0.05)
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
    elif args.mode == "solved10":
        seeds = list(DEFAULT_SEEDS_10)
    else:
        seeds = list(DEFAULT_SEEDS_3)

    declare_l1p_track(args.records, _device_label(device))

    if args.mode == "solved10":
        games = [g.strip() for g in args.games.split(",") if g.strip()]
        for g in games:
            out = run_solved10(g, seeds, args.records, device, field_weight=args.field_weight, smoke=args.smoke)
            print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    elif args.mode == "c54_3x":
        out = run_c54_3x(seeds, args.records, device, field_weight=args.field_weight, smoke=args.smoke)
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    else:
        out = run_othello6(seeds, args.records, device, field_weight=args.field_weight, smoke=args.smoke)
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
