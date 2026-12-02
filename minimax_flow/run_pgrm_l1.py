"""Run PGRM Gate L1 (Layer 1): Game-agnostic canonical terminal-state field auxiliary
supervision vs matched-budget `naive_td` baseline, with strided 256-state search16 eval.

Usage:
    python -m minimax_flow.run_pgrm_l1 --records records --games hexapawn4,four,c54 --device auto
    python -m minimax_flow.run_pgrm_l1 --smoke --games hexapawn4 --seeds 17
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import record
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
TRACK_L1 = "pgrm-gate-l1"
RULE_L1 = (
    "Gate L1（底座生死线）：在至少 2/3 个棋盘（hexapawn4, four, c54）上，"
    "通用终局状态场（pgrm_l1）相比 naive_td 的 3 种子平均着法失分与三分类错判率"
    "同步下降 >= 15%，且第 3 个棋盘不显著恶化（< 5%）。"
)


def declare_l1_track(root: Path, device_label: str) -> None:
    path = root / "tracks"
    path.mkdir(parents=True, exist_ok=True)
    labels = {
        "pgrm_l1_move_regret": "通用终局场底座（pgrm_l1）末轮纯网络平均着法失分",
        "naive_td_move_regret": "1步无搜索回推基线（naive_td）末轮纯网络平均着法失分",
        "pgrm_l1_val_class_err": "通用终局场底座末轮三分类错判率均值",
        "naive_td_val_class_err": "1步无搜索回推基线末轮三分类错判率均值",
        "regret_drop_pct": "pgrm_l1 相对 naive_td 着法失分降幅（%）",
        "err_drop_pct": "pgrm_l1 相对 naive_td 错判率降幅（%）",
        "pgrm_l1_exploitability": "通用终局场底座末轮最差精确可被利用度",
        "naive_td_exploitability": "1步无搜索回推基线末轮最差精确可被利用度",
        "pgrm_l1_search16_regret": "通用终局场底座末轮全深度均匀256态 16-eval 搜索失分",
        "naive_td_search16_regret": "1步无搜索回推基线末轮全深度均匀256态 16-eval 搜索失分",
    }
    record._write_json(path / f"{TRACK_L1}.json", {
        "id": TRACK_L1,
        "title": "PGRM Gate L1 · 游戏无关通用终局状态场 vs naive_td",
        "description": "同预算同骨干对照：验证规范视角终局状态场辅助监督（零规则、零推理开销）能否稳定大幅超越 1 步 Polyak Soft-TD。",
        "device": device_label,
        "budget": {"value": 3, "unit": "固定种子 × 等神经网络前向评估预算"},
        "metric": {
            "key": "pgrm_l1_move_regret",
            "label": labels["pgrm_l1_move_regret"],
            "unit": "分",
            "direction": "lower",
        },
        "labels": labels,
        "noise": None,
    })


def run_game_l1(
    game_name: str,
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    run_prefix: str,
    field_weight: float,
    smoke: bool,
) -> dict:
    game = GAMES[game_name]
    b = dict(GAME_BUDGETS[game_name])
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = f"{run_prefix}-{game_name}"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title=f"{game.title} · PGRM Gate L1 底座验证",
        track=TRACK_L1,
        contributor="home-lab",
        backend="local",
        device=dev_label,
        kind="experiment",
        change=f"等预算双臂对照：naive_td vs pgrm_l1（规范视角通用终局状态场权重 alpha={field_weight}，含全深度均匀抽样 16-eval 搜索评测）。",
        idea="idea-0022",
        sources=["arxiv-1902.10565", "arxiv-2609.09094"],
    )
    prov = _provenance(device, seeds, {"budget": b, "smoke": smoke, "field_weight": field_weight})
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
                f"[{game_name}] arm={arm} seed={seed} round={last['round']} "
                f"expl={last['exploitability']:.3f} err={last['val_class_err']:.4f} "
                f"regret={last['move_regret']:.4f} search16_reg={search_metrics['search_move_regret']:.4f} "
                f"search16_acc={search_metrics['search_opt_move_acc']:.3f} time={last['wall_seconds']:.1f}s",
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
    l1_reg = float(np.mean([r["history"][-1]["move_regret"] for r in all_results["pgrm_l1"]]))
    td_reg = float(np.mean([r["history"][-1]["move_regret"] for r in all_results["naive_td"]]))
    l1_err = float(np.mean([r["history"][-1]["val_class_err"] for r in all_results["pgrm_l1"]]))
    td_err = float(np.mean([r["history"][-1]["val_class_err"] for r in all_results["naive_td"]]))
    l1_expl = float(max(r["history"][-1]["exploitability"] for r in all_results["pgrm_l1"]))
    td_expl = float(max(r["history"][-1]["exploitability"] for r in all_results["naive_td"]))
    l1_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["pgrm_l1"]]))
    td_s16 = float(np.mean([r["search16"]["search_move_regret"] for r in all_results["naive_td"]]))

    regret_drop_pct = float((td_reg - l1_reg) / max(td_reg, 1e-8) * 100.0)
    err_drop_pct = float((td_err - l1_err) / max(td_err, 1e-8) * 100.0)

    if smoke:
        decision = "inconclusive"
    elif regret_drop_pct >= 15.0 and err_drop_pct >= 15.0:
        decision = "pass"
    else:
        decision = "fail"

    metrics = {
        "pgrm_l1_move_regret": l1_reg,
        "naive_td_move_regret": td_reg,
        "pgrm_l1_val_class_err": l1_err,
        "naive_td_val_class_err": td_err,
        "regret_drop_pct": regret_drop_pct,
        "err_drop_pct": err_drop_pct,
        "pgrm_l1_exploitability": l1_expl,
        "naive_td_exploitability": td_expl,
        "pgrm_l1_search16_regret": l1_s16,
        "naive_td_search16_regret": td_s16,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "game": game_name,
        "states_total": len(truth),
        "eval_set_size": len(eval_set.states),
        "reference_baselines": ref_baselines,
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    note = (
        f"参照(rand_reg={ref_baselines['rand_move_regret']:.4f}, maj_err={ref_baselines['maj_val_class_err']:.4f})；"
        f"失分 naive_td={td_reg:.4f} -> pgrm_l1={l1_reg:.4f}（降 {regret_drop_pct:+.1f}%）；"
        f"错判率 naive_td={td_err:.4f} -> pgrm_l1={l1_err:.4f}（降 {err_drop_pct:+.1f}%）；"
        f"全深度16-eval搜索失分 naive_td={td_s16:.4f} vs pgrm_l1={l1_s16:.4f}"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。",
        verdict={"decision": decision, "note": note, "rule": RULE_L1},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--games", default="hexapawn4,four,c54")
    ap.add_argument("--seeds", default="17,43,97")
    ap.add_argument("--run-prefix", default="pgrm-l1")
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

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    games = [g.strip() for g in args.games.split(",") if g.strip()]

    declare_l1_track(args.records, _device_label(device))
    outs = []
    for g in games:
        out = run_game_l1(
            g, seeds, args.records, device,
            run_prefix=args.run_prefix, field_weight=args.field_weight, smoke=args.smoke,
        )
        outs.append(out)
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)

    if not args.smoke and len(outs) == 3:
        n_pass = sum(1 for o in outs if o["decision"] == "pass")
        no_regress = all(
            o["metrics"]["regret_drop_pct"] > -5.0 and o["metrics"]["err_drop_pct"] > -5.0
            for o in outs
        )
        gate_verdict = "GATE L1 PASS" if (n_pass >= 2 and no_regress) else "GATE L1 FAIL"
        print(f"=== OVERALL: {gate_verdict} ({n_pass}/3 >=15% drop, no_regress={no_regress}) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
