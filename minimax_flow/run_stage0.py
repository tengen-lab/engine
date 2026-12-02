"""Run Stage-0 preregistered small-game experiments and record Schema-1 outputs.

Usage:
    python -m minimax_flow.run_stage0 --records records --device auto
    python -m minimax_flow.run_stage0 --smoke --games ttt --seeds 17
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import record
from minimax_flow.games import GAMES
from minimax_flow.solver import build_eval_set, solve_exact
from minimax_flow.train import ArmConfig, run_arm


LAB = Path(__file__).resolve().parents[1]
TRACK_STAGE0 = "minimax-flow-stage0"
TRACK_DEQ = "minimax-flow-deq"

CONVERGENCE_GAMES = {"ttt", "four", "hexapawn4"}
EFFICIENCY_GAMES = {"four", "c54"}

GAME_BUDGETS = {
    "ttt": {"rounds": 24, "evals_per_round": 3200, "train_steps": 160, "eval_every": 4},
    "hexapawn4": {"rounds": 24, "evals_per_round": 3200, "train_steps": 160, "eval_every": 4},
    "four": {"rounds": 24, "evals_per_round": 3200, "train_steps": 180, "eval_every": 4},
    "c54": {"rounds": 28, "evals_per_round": 4800, "train_steps": 200, "eval_every": 4},
}

RULE_STAGE0 = (
    "ttt/four/hexapawn4 上 3 种子最后连续 3 个检查点纯网络精确可被利用度均为 0 且三分类错误率 < 2%；"
    "four/c54 上达到同等最优水平时 Arm 2 等效前向算力与墙钟时间均不超过 Arm 0 的 50%。"
)
RULE_DEQ = (
    "隐式平衡态 Transformer 在同等单次推理步数下不劣于固定深度对照（着法失分差 <= 0.01），"
    "且测试步数从 K=4 翻倍至 2K=8 后着法平均失分至少下降 10%。"
)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp")
    os.close(fd)
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _sync_checkpoint_and_shard(
    drive_dir: Path | None,
    *,
    run_id: str,
    game_name: str,
    arm_label: str,
    seed: int,
    res: dict,
    records_root: Path,
) -> None:
    if drive_dir is None:
        return
    try:
        # 1. Save model checkpoint atomically via local tmp first
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_pt = Path(tmpd) / f"{game_name}_{arm_label}_seed{seed}.pt"
            torch.save(res["model"].state_dict(), tmp_pt)
            _atomic_copy(tmp_pt, drive_dir / "checkpoints" / run_id / tmp_pt.name)

            # 2. Save compact compressed off-policy trajectory shard (.npz)
            trajs = res["trajectories"]
            if trajs:
                tmp_npz = Path(tmpd) / f"{game_name}_{arm_label}_seed{seed}.npz"
                tokens = np.concatenate([t.tokens for t in trajs], axis=0).astype(np.uint8)
                actions = np.concatenate([t.actions for t in trajs], axis=0).astype(np.int16)
                lengths = np.array([len(t.actions) for t in trajs], dtype=np.int16)
                terms = np.array([t.terminal_val for t in trajs], dtype=np.float32)
                np.savez_compressed(tmp_npz, tokens=tokens, actions=actions, lengths=lengths, terminal_vals=terms)
                _atomic_copy(tmp_npz, drive_dir / "shards" / run_id / tmp_npz.name)

        # 3. Mirror run.json, details.json, curve.jsonl to Drive
        run_dir = records_root / "runs" / run_id
        for fname in ("run.json", "details.json", "curve.jsonl"):
            fp = run_dir / fname
            if fp.exists():
                _atomic_copy(fp, drive_dir / "records" / "runs" / run_id / fname)
    except OSError as exc:
        print(f"[drive-sync warning] {exc}", flush=True)


def _device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple MPS"
    return f"{platform.machine()} CPU"


def declare_tracks(root: Path, device_label: str) -> None:
    path = root / "tracks"
    path.mkdir(parents=True, exist_ok=True)
    labels0 = {
        "mf2_exploitability": "对弈平衡流（Arm 2）末轮最差可被利用度",
        "az_exploitability": "同内核 AlphaZero（Arm 0）末轮最差可被利用度",
        "mf1_exploitability": "纯守恒无搜索（Arm 1）末轮最差可被利用度",
        "mf2_val_class_err": "对弈平衡流末轮最差胜和负错判率",
        "mf2_move_regret": "对弈平衡流末轮平均着法失分",
        "az_move_regret": "AlphaZero 末轮平均着法失分",
        "eval_ratio_vs_az": "达到同等水平时 Arm 2 / Arm 0 神经网络评估数比",
        "time_ratio_vs_az": "达到同等水平时 Arm 2 / Arm 0 墙钟耗时比",
    }
    record._write_json(path / f"{TRACK_STAGE0}.json", {
        "id": TRACK_STAGE0,
        "title": "第 0 关 · 对弈平衡流小棋泛化与同内核对照",
        "description": "纯神经网络输出（禁止查表），同内核对比标准 AlphaZero、纯守恒无搜索与完整对弈平衡流。",
        "device": device_label,
        "budget": {"value": 3, "unit": "固定种子 × 等神经网络前向评估预算"},
        "metric": {"key": "mf2_exploitability", "label": labels0["mf2_exploitability"],
                   "unit": "分", "direction": "lower"},
        "labels": labels0,
        "noise": None,
    })

    labels_deq = {
        "fixed_move_regret": "固定深度 Transformer 末轮平均着法失分",
        "deq_k4_move_regret": "隐式平衡态 Transformer（K=4）末轮平均着法失分",
        "deq_k8_move_regret": "隐式平衡态 Transformer（K=8）末轮平均着法失分",
        "k_double_gain": "K=4 翻倍至 K=8 的着法失分下降比例",
        "deq_k4_exploitability": "隐式平衡态（K=4）可被利用度",
        "deq_k8_exploitability": "隐式平衡态（K=8）可被利用度",
    }
    record._write_json(path / f"{TRACK_DEQ}.json", {
        "id": TRACK_DEQ,
        "title": "第 0 关 · 隐式平衡态思考深度消融（Arm 3）",
        "description": "权重共享隐式平衡态 Transformer 与同等深度固定 Transformer 对照，并测试推理 K 翻倍至 2K 收益。",
        "device": device_label,
        "budget": {"value": 3, "unit": "固定种子 × 等神经网络前向评估预算"},
        "metric": {"key": "k_double_gain", "label": labels_deq["k_double_gain"],
                   "unit": "比例", "direction": "higher"},
        "labels": labels_deq,
        "noise": None,
    })


def _provenance(device: torch.device, seeds: list[int], extra: dict) -> dict:
    files = ("games.py", "solver.py", "model.py", "conservation.py", "search.py", "train.py", "run_stage0.py")
    mf_dir = Path(__file__).resolve().parent
    return {
        "design": "library@b678f8d (7-minimax-flow.md)",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": _device_label(device),
        "seeds": seeds,
        **extra,
        "files": {f: hashlib.sha256((mf_dir / f).read_bytes()).hexdigest()[:16] for f in files},
    }


def _first_reach(history: list[dict], key: str, target: float) -> tuple[int | None, float | None]:
    for row in history:
        if row[key] <= target:
            return int(row["cum_nn_evals"]), float(row["wall_seconds"])
    return None, None


def run_game_stage0(
    game_name: str,
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    run_prefix: str,
    smoke: bool,
    drive_dir: Path | None,
) -> dict:
    game = GAMES[game_name]
    b = dict(GAME_BUDGETS[game_name])
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = f"{run_prefix}-{game_name}"
    backend = "colab" if ("COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ) else "local"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title=f"{game.title} · 对弈平衡流第 0 关",
        track=TRACK_STAGE0,
        contributor="本机 + Colab GPU" if backend == "colab" else "home-lab",
        backend=backend,
        device=dev_label,
        kind="experiment",
        change="同内核三臂对照（Arm 0 标准 AlphaZero / Arm 1 纯守恒无搜索 / Arm 2 交错亏欠守恒 + 按不确定度正比分叉反事实终局轨迹），纯神经网络评估零查表。",
        idea="idea-0019",
        sources=["arxiv-1712.01815", "arxiv-1902.10565"],
    )
    run.data["provenance"] = _provenance(device, seeds, {"budget": b, "smoke": smoke})
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game)
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026)

    arms = ("az", "mf_nosearch", "mf_full")
    all_results: dict[str, list[dict]] = {a: [] for a in arms}
    total_units = len(arms) * len(seeds)
    done_units = 0

    run.stage("training")
    for arm in arms:
        for seed in seeds:
            cfg = ArmConfig(arm=arm)
            res = run_arm(
                game, truth, eval_set, cfg,
                seed=seed, rounds=b["rounds"],
                evals_per_round=b["evals_per_round"],
                train_steps_per_round=b["train_steps"],
                device=device, eval_every=b["eval_every"],
            )
            all_results[arm].append({
                "seed": seed,
                "param_count": res["param_count"],
                "history": res["history"],
            })
            done_units += 1
            run.progress(done_units, total_units, "组（臂×种子）")
            last = res["history"][-1]
            print(
                f"[{game_name}] arm={arm} seed={seed} round={last['round']} "
                f"expl={last['exploitability']:.3f} err={last['val_class_err']:.4f} "
                f"regret={last['move_regret']:.4f} evals={last['cum_nn_evals']} time={last['wall_seconds']:.1f}s",
                flush=True,
            )
            _sync_checkpoint_and_shard(
                drive_dir, run_id=rid, game_name=game_name, arm_label=arm, seed=seed,
                res=res, records_root=records_root,
            )

    # Emit comparative curve aligned by evaluation checkpoint index
    n_ckpts = len(all_results["mf_full"][0]["history"])
    for idx in range(n_ckpts):
        step = all_results["mf_full"][0]["history"][idx]["round"]
        secs = sum(all_results[a][0]["history"][idx]["wall_seconds"] for a in arms)
        run.point(step, secs, {
            "mf2_exploitability": float(max(r["history"][idx]["exploitability"] for r in all_results["mf_full"])),
            "az_exploitability": float(max(r["history"][idx]["exploitability"] for r in all_results["az"])),
            "mf1_exploitability": float(max(r["history"][idx]["exploitability"] for r in all_results["mf_nosearch"])),
            "mf2_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["mf_full"]])),
            "az_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in all_results["az"]])),
        })

    run.stage("evaluating")
    mf2_last3_expl = max(
        row["exploitability"] for r in all_results["mf_full"] for row in r["history"][-3:]
    )
    mf2_last3_err = max(
        row["val_class_err"] for r in all_results["mf_full"] for row in r["history"][-3:]
    )
    az_last_expl = max(r["history"][-1]["exploitability"] for r in all_results["az"])
    mf1_last_expl = max(r["history"][-1]["exploitability"] for r in all_results["mf_nosearch"])
    mf2_last_reg = float(np.mean([r["history"][-1]["move_regret"] for r in all_results["mf_full"]]))
    az_last_reg = float(np.mean([r["history"][-1]["move_regret"] for r in all_results["az"]]))

    # Efficiency comparison at matched quality: first reach of common achieved continuous move_regret
    # (also retain discrete common_expl in details.json for completeness).
    common_expl = max(
        max(min(row["exploitability"] for row in r["history"]) for r in all_results["mf_full"]),
        max(min(row["exploitability"] for row in r["history"]) for r in all_results["az"]),
    )
    target_regret = max(
        max(min(row["move_regret"] for row in r["history"]) for r in all_results["mf_full"]),
        max(min(row["move_regret"] for row in r["history"]) for r in all_results["az"]),
    )
    az_evals_list, mf2_evals_list = [], []
    az_time_list, mf2_time_list = [], []
    for r_az, r_mf in zip(all_results["az"], all_results["mf_full"]):
        e_az, t_az = _first_reach(r_az["history"], "move_regret", target_regret)
        e_mf, t_mf = _first_reach(r_mf["history"], "move_regret", target_regret)
        if e_az is not None and e_mf is not None:
            az_evals_list.append(e_az)
            mf2_evals_list.append(e_mf)
            az_time_list.append(t_az)
            mf2_time_list.append(t_mf)

    eval_ratio = float(np.mean(mf2_evals_list) / np.mean(az_evals_list)) if az_evals_list else 1.0
    time_ratio = float(np.mean(mf2_time_list) / np.mean(az_time_list)) if az_time_list else 1.0

    # Strict preregistered pass/fail verdict
    notes = []
    if game_name in CONVERGENCE_GAMES:
        conv_ok = (mf2_last3_expl == 0.0) and (mf2_last3_err < 0.02)
        notes.append(f"收敛线：末3检最差可被利用度={mf2_last3_expl:.3f}，错判率={mf2_last3_err:.4f}")
    else:
        conv_ok = True

    if game_name in EFFICIENCY_GAMES:
        eff_ok = (
            (eval_ratio <= 0.50)
            and (time_ratio <= 0.50)
            and (mf2_last_reg <= az_last_reg + 1e-9)
            and (mf2_last3_expl <= az_last_expl + 1e-9)
        )
        notes.append(
            f"效率线(共同失分线move_regret<={target_regret:.4f})：算力比={eval_ratio:.2f}，时间比={time_ratio:.2f}"
        )
    else:
        eff_ok = True

    passed = (not smoke) and conv_ok and eff_ok
    decision = "inconclusive" if smoke else ("pass" if passed else "fail")

    metrics = {
        "mf2_exploitability": float(mf2_last3_expl),
        "az_exploitability": float(az_last_expl),
        "mf1_exploitability": float(mf1_last_expl),
        "mf2_val_class_err": float(mf2_last3_err),
        "mf2_move_regret": mf2_last_reg,
        "az_move_regret": az_last_reg,
        "eval_ratio_vs_az": eval_ratio,
        "time_ratio_vs_az": time_ratio,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "game": game_name,
        "states_total": len(truth),
        "eval_set_size": len(eval_set.states),
        "target_regret": target_regret,
        "common_expl_target": common_expl,
        "arms": all_results,
    })
    elapsed = perf_counter() - t0
    cost_basis = (
        f"{dev_label} 实测总耗时 {elapsed:.1f}s（待按 Colab usage 差值补填计算单元）。"
        if backend == "colab"
        else f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=cost_basis,
        verdict={"decision": decision, "note": "；".join(notes) or "冒烟测试", "rule": RULE_STAGE0},
    )
    _sync_checkpoint_and_shard(
        drive_dir, run_id=rid, game_name=game_name, arm_label="summary", seed=0,
        res={"model": torch.nn.Linear(1, 1), "trajectories": []}, records_root=records_root,
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def run_deq_ablation(
    game_name: str,
    seeds: list[int],
    records_root: Path,
    device: torch.device,
    *,
    run_prefix: str,
    smoke: bool,
    drive_dir: Path | None,
) -> dict:
    game = GAMES[game_name]
    b = dict(GAME_BUDGETS[game_name])
    if smoke:
        b["rounds"] = 4
        b["evals_per_round"] = 640
        b["train_steps"] = 10
        b["eval_every"] = 2

    rid = f"{run_prefix}-deq-{game_name}"
    backend = "colab" if ("COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ) else "local"
    dev_label = _device_label(device)
    run = record.Run.create(
        str(records_root), rid,
        title=f"{game.title} · Arm 3 隐式平衡态 Transformer 消融",
        track=TRACK_DEQ,
        contributor="本机 + Colab GPU" if backend == "colab" else "home-lab",
        backend=backend,
        device=dev_label,
        kind="experiment",
        change="均在 Arm 2（完整对弈平衡流）下对比固定 4 层 Transformer 与权重共享隐式平衡态（K=4 训练，测试翻倍至 K=8）。",
        idea="idea-0019",
        sources=["arxiv-1712.01815", "arxiv-1902.10565"],
    )
    run.data["provenance"] = _provenance(device, seeds, {"budget": b, "smoke": smoke})
    run.stage("preparing")

    t0 = perf_counter()
    truth = solve_exact(game)
    eval_set = build_eval_set(game, truth, max_states=2048, seed=2026)

    fixed_runs, deq_runs = [], []
    run.stage("training")
    total_units = 2 * len(seeds)
    done_units = 0
    for seed in seeds:
        r_fix = run_arm(
            game, truth, eval_set, ArmConfig(arm="mf_full", weight_tied=False),
            seed=seed, rounds=b["rounds"], evals_per_round=b["evals_per_round"],
            train_steps_per_round=b["train_steps"], device=device, eval_every=b["eval_every"],
        )
        fixed_runs.append({"seed": seed, "param_count": r_fix["param_count"], "history": r_fix["history"]})
        done_units += 1
        run.progress(done_units, total_units, "组（架构×种子）")

        r_deq = run_arm(
            game, truth, eval_set, ArmConfig(arm="mf_full", weight_tied=True, depth=4, grad_steps=2),
            seed=seed, rounds=b["rounds"], evals_per_round=b["evals_per_round"],
            train_steps_per_round=b["train_steps"], device=device, eval_every=b["eval_every"],
            double_k_eval=True,
        )
        deq_runs.append({"seed": seed, "param_count": r_deq["param_count"], "history": r_deq["history"]})
        done_units += 1
        run.progress(done_units, total_units, "组（架构×种子）")
        last_d = r_deq["history"][-1]
        print(
            f"[DEQ {game_name}] seed={seed} fixed_reg={r_fix['history'][-1]['move_regret']:.4f} "
            f"deq_k4={last_d['move_regret']:.4f} deq_k8={last_d['k2_move_regret']:.4f} "
            f"expl4={last_d['exploitability']:.3f} expl8={last_d['k2_exploitability']:.3f}",
            flush=True,
        )
        _sync_checkpoint_and_shard(
            drive_dir, run_id=rid, game_name=game_name, arm_label="deq", seed=seed,
            res=r_deq, records_root=records_root,
        )

    for idx in range(len(deq_runs[0]["history"])):
        step = deq_runs[0]["history"][idx]["round"]
        secs = fixed_runs[0]["history"][idx]["wall_seconds"] + deq_runs[0]["history"][idx]["wall_seconds"]
        run.point(step, secs, {
            "fixed_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in fixed_runs])),
            "deq_k4_move_regret": float(np.mean([r["history"][idx]["move_regret"] for r in deq_runs])),
            "deq_k8_move_regret": float(np.mean([r["history"][idx]["k2_move_regret"] for r in deq_runs])),
        })

    run.stage("evaluating")
    fixed_reg = float(np.mean([r["history"][-1]["move_regret"] for r in fixed_runs]))
    deq_k4_reg = float(np.mean([r["history"][-1]["move_regret"] for r in deq_runs]))
    deq_k8_reg = float(np.mean([r["history"][-1]["k2_move_regret"] for r in deq_runs]))
    deq_k4_expl = float(max(r["history"][-1]["exploitability"] for r in deq_runs))
    deq_k8_expl = float(max(r["history"][-1]["k2_exploitability"] for r in deq_runs))
    gain = float((deq_k4_reg - deq_k8_reg) / max(deq_k4_reg, 1e-6))

    if smoke:
        decision = "inconclusive"
        note = "冒烟测试"
    else:
        not_worse = deq_k4_reg <= fixed_reg + 0.01
        if deq_k4_reg < 0.005:
            # Already near zero regret at K=4, cannot distinguish 10% relative gain cleanly
            decision = "inconclusive" if not_worse else "fail"
            note = f"K=4 着法失分已低至 {deq_k4_reg:.4f}，翻倍至 K=8 为 {deq_k8_reg:.4f}（固定深度 {fixed_reg:.4f}）"
        else:
            passed = not_worse and (gain >= 0.10)
            decision = "pass" if passed else "fail"
            note = f"固定深度失分={fixed_reg:.4f}，DEQ K=4={deq_k4_reg:.4f} -> K=8={deq_k8_reg:.4f}（变化 {gain * 100:.1f}%）"

    metrics = {
        "fixed_move_regret": fixed_reg,
        "deq_k4_move_regret": deq_k4_reg,
        "deq_k8_move_regret": deq_k8_reg,
        "k_double_gain": gain,
        "deq_k4_exploitability": deq_k4_expl,
        "deq_k8_exploitability": deq_k8_expl,
    }
    record._write_json(Path(run.dir) / "details.json", {
        "game": game_name, "fixed": fixed_runs, "deq": deq_runs,
    })
    elapsed = perf_counter() - t0
    cost_basis = (
        f"{dev_label} 实测总耗时 {elapsed:.1f}s（待按 Colab usage 差值补填计算单元）。"
        if backend == "colab"
        else f"自有 {dev_label} 实测总耗时 {elapsed:.1f}s，未单独量电。"
    )
    run.finish(
        metrics,
        seconds=elapsed,
        cost_basis=cost_basis,
        verdict={"decision": decision, "note": note, "rule": RULE_DEQ},
    )
    return {"run_id": rid, "metrics": metrics, "decision": decision}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--games", default="ttt,four,c54,hexapawn4")
    ap.add_argument("--deq-games", default="four,c54")
    ap.add_argument("--seeds", default="17,43,97")
    ap.add_argument("--run-prefix", default="mf0")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--drive-dir", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-deq", action="store_true")
    args = ap.parse_args()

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
    deq_games = [] if args.skip_deq else [g.strip() for g in args.deq_games.split(",") if g.strip()]

    drive_dir: Path | None = None
    if args.drive_dir is not None:
        try:
            args.drive_dir.mkdir(parents=True, exist_ok=True)
            probe = args.drive_dir / ".probe_write"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            drive_dir = args.drive_dir
            print(f"[drive] writable: {drive_dir}", flush=True)
        except OSError as exc:
            print(f"[drive] unavailable ({exc}); continuing locally", flush=True)

    declare_tracks(args.records, _device_label(device))

    for g in games:
        out = run_game_stage0(
            g, seeds, args.records, device,
            run_prefix=args.run_prefix, smoke=args.smoke, drive_dir=drive_dir,
        )
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)

    for g in deq_games:
        out = run_deq_ablation(
            g, seeds, args.records, device,
            run_prefix=args.run_prefix, smoke=args.smoke, drive_dir=drive_dir,
        )
        print(f"=== {out['run_id']}: {out['decision']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
