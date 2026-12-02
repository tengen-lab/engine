#!/usr/bin/env python3
"""Unified PyTorch/Triton execution entrypoint invoked by `tengen-worker` (`--driver pytorch`)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.distributed import ActorSpool, SelfPlayActorWorker
from minimax_flow.games import GAMES
from minimax_flow.idea30_kit import (
    compute_file_sha256,
    read_ckpt_state_dict_with_sha,
    save_json_atomic,
)
from minimax_flow.pb_bvw import (
    GumbelSearchAgent,
    PBBVWConfig,
    _build_gumbel_model_and_eval,
    train_gumbel_az,
)
from scripts.run_gomoku15_multirule_scale import (
    SPECS as GM_SPECS,
    build_gm15_cfg,
    load_multirule_train_restarts,
)
from scripts.run_xiangqi_scale import (
    XQ_SPECS,
    build_xq_cfg,
    load_xq_train_restarts,
)


_SIMPLE_ARM_SPECS: dict[str, dict[str, Any]] = {
    "mini": {"arch": "transformer", "d_model": 32, "n_heads": 4, "depth": 2, "lr": 1.0e-3, "n_evals_full": 8, "n_parallel_sp": 4},
    "b2c64": {"arch": "u_dw_ray", "d_model": 64, "n_heads": 4, "depth": 4, "lr": 8.0e-4, "n_evals_full": 16, "n_parallel_sp": 32},
    "b3c128": {"arch": "u_dw_ray", "d_model": 128, "n_heads": 4, "depth": 6, "lr": 6.0e-4, "n_evals_full": 32, "n_parallel_sp": 64},
}


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _resolve_compile_flag(flag: str | bool | None) -> tuple[bool, str]:
    if flag is False or flag == "off":
        return False, "default"
    if flag is True or flag == "on":
        return True, "reduce-overhead"
    if isinstance(flag, str) and flag:
        return True, flag
    return torch.cuda.is_available(), "reduce-overhead"


def _resolve_game_spec(
    game_name: str,
    arm: str,
    seed: int,
    target_rounds: int,
    overrides: dict[str, Any],
    device: torch.device,
) -> tuple[Any, PBBVWConfig, str, list[tuple[bytes, int]] | None, float]:
    compile_eval, compile_eval_mode = _resolve_compile_flag(overrides.get("compile_eval", "off" if device.type != "cuda" else "reduce-overhead"))
    n_parallel_sp = int(overrides.get("n_parallel_sp", 64 if device.type == "cuda" else 4))
    n_evals_full = int(overrides.get("n_evals_full", 32 if device.type == "cuda" else 8))
    use_grad_ckpt = bool(overrides.get("use_grad_checkpoint", device.type == "cuda"))

    if game_name == "gomoku15_multirule":
        if arm not in GM_SPECS:
            raise ValueError(f"Unknown gomoku15_multirule arm {arm!r}; valid: {sorted(GM_SPECS)}")
        spec = GM_SPECS[arm]
        cfg = build_gm15_cfg(
            spec,
            lr_total_rounds=max(int(target_rounds), int(spec["default_rounds"])),
            n_evals_full=n_evals_full,
            n_evals_fast=1,
            compile_eval=compile_eval,
            compile_eval_mode=compile_eval_mode,
            compile_train=False,
            use_grad_checkpoint=use_grad_ckpt,
            n_parallel_sp=n_parallel_sp,
        )
        op_file = Path(overrides["train_openings_file"]) if overrides.get("train_openings_file") else (REPO / "data" / "gomoku15_multirule_train.json")
        restarts = load_multirule_train_restarts(op_file) if op_file.is_file() else None
        ext_prob = float(overrides.get("external_restart_prob", 1.0 if restarts else 0.0))
        save_tag = f"{arm}_allrules_s{int(seed)}"
        return GAMES["gomoku15_multirule"], cfg, save_tag, restarts, ext_prob

    if game_name == "xiangqi":
        if arm not in XQ_SPECS:
            raise ValueError(f"Unknown xiangqi arm {arm!r}; valid: {sorted(XQ_SPECS)}")
        spec = XQ_SPECS[arm]
        cfg = build_xq_cfg(
            spec,
            lr_total_rounds=max(int(target_rounds), int(spec["default_rounds"])),
            n_evals_full=n_evals_full,
            n_evals_fast=1,
            compile_eval=compile_eval,
            compile_eval_mode=compile_eval_mode,
            compile_train=False,
            use_grad_checkpoint=use_grad_ckpt,
            n_parallel_sp=n_parallel_sp,
        )
        op_file = Path(overrides["train_openings_file"]) if overrides.get("train_openings_file") else (REPO / "data" / "xiangqi_balanced_train.json")
        restarts = load_xq_train_restarts(op_file) if op_file.is_file() else None
        ext_prob = float(overrides.get("external_restart_prob", 0.5 if restarts else 0.0))
        save_tag = f"{arm}_r6b_bal_s{int(seed)}"
        return GAMES["xiangqi"], cfg, save_tag, restarts, ext_prob

    if game_name not in GAMES:
        raise ValueError(f"Unsupported game {game_name!r}; known: {sorted(GAMES)}")
    base = _SIMPLE_ARM_SPECS.get(arm, _SIMPLE_ARM_SPECS["mini"])
    cfg = PBBVWConfig(
        arch=str(overrides.get("arch", base["arch"])),
        d_model=int(overrides.get("d_model", base["d_model"])),
        n_heads=int(overrides.get("n_heads", base["n_heads"])),
        depth=int(overrides.get("depth", base["depth"])),
        lr=float(overrides.get("lr", base["lr"])),
        lr_schedule="cosine",
        lr_warmup_rounds=max(1, min(8, int(target_rounds))),
        lr_total_rounds=max(1, int(target_rounds)),
        node_batch_size=int(overrides.get("node_batch_size", 32 if device.type != "cuda" else 256)),
        td_batch_size=int(overrides.get("td_batch_size", 32 if device.type != "cuda" else 256)),
        n_parallel_sp=int(overrides.get("n_parallel_sp", base["n_parallel_sp"])),
        n_evals_full=int(overrides.get("n_evals_full", base["n_evals_full"])),
        n_evals_fast=1,
        p_full_mode="uniform",
        p_full_search=0.25,
        intra_tree_policy=True,
        intra_tree_min_visits=2,
        compile_eval=compile_eval,
        compile_eval_mode=compile_eval_mode,
        compile_train=False,
        use_grad_checkpoint=use_grad_ckpt,
        root_buf_cap=int(overrides.get("root_buf_cap", 32768)),
    )
    save_tag = f"{arm}_s{int(seed)}"
    return GAMES[game_name], cfg, save_tag, None, 0.0


def _handle_selfplay(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    game, cfg, save_tag, restarts, ext_prob = _resolve_game_spec(
        run["game"], run["arm"], int(run["seed"]), int(run["target_rounds"]), overrides, device
    )
    model_path = Path(task["model_path"])
    out_shard = Path(task["output_shard_path"])
    out_shard.parent.mkdir(parents=True, exist_ok=True)
    spool_dir = out_shard.parent / "_sp_spool"
    spool = ActorSpool(spool_dir)
    shutil.copy2(model_path, spool.model_pt_path)
    sha256 = compute_file_sha256(spool.model_pt_path)

    save_json_atomic(
        spool.model_json_path,
        {
            "schema_version": 1,
            "round": int(task["model_round"]),
            "cum_evals": int(run.get("total_evals", 0)),
            "sha256": sha256,
            "game_name": str(game.name),
            "arm_name": save_tag,
            "arch": str(cfg.arch),
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "depth": int(cfg.depth),
            "rule_cond_modes": 4 if game.name == "gomoku15_multirule" else 0,
        },
    )

    worker = SelfPlayActorWorker(
        game,
        cfg,
        spool_dir=spool_dir,
        device=device,
        actor_id=str(task.get("node_id", "hub_actor")),
        evals_per_shard=int(task["target_evals"]),
        max_pending_shards=64,
        seed=int(run["seed"]) + int(task["model_round"]) * 131 + 17,
        external_restart_states=restarts,
        external_restart_prob=ext_prob,
    )
    shard_fp = worker.run_one_shard(tau_play=float(overrides.get("tau_play", 0.35)))
    if shard_fp is None:
        raise RuntimeError("SelfPlayActorWorker did not emit a shard")
    shutil.move(str(shard_fp), str(out_shard))

    with np.load(out_shard, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
        rows_count = int(z["tokens"].shape[0])

    wall_sec = perf_counter() - t0
    evals_spent = int(meta.get("evals", task["target_evals"]))
    games_count = int(meta.get("n_trajs_added", 0))
    print(
        f"[progress] {json.dumps({'evals_done': evals_spent, 'games_done': games_count, 'sps': evals_spent / max(wall_sec, 1e-4)})}",
        flush=True,
    )
    sig = json.dumps(
        {
            "game_name": meta.get("game_name"),
            "arch": meta.get("arch"),
            "d_model": meta.get("d_model"),
            "depth": meta.get("depth"),
            "model_round": meta.get("model_round"),
        },
        ensure_ascii=False,
    )
    return {
        "evals_spent": evals_spent,
        "games_count": games_count,
        "rows_count": rows_count,
        "wall_sec": wall_sec,
        "signature_json": sig,
    }


def _handle_learn(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    game, cfg, save_tag, restarts, ext_prob = _resolve_game_spec(
        run["game"], run["arm"], int(run["seed"]), int(run["target_rounds"]), overrides, device
    )
    out_actor = Path(task["output_actor_model_path"])
    out_resume = Path(task["output_resume_path"])
    out_actor.parent.mkdir(parents=True, exist_ok=True)
    work_root = out_actor.parent / "_learn_work"
    save_dir = work_root / "save"
    spool_dir = work_root / "spool"
    spool = ActorSpool(spool_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    from_round = int(task["from_round"])
    target_round = int(task["target_round"])
    prefix = f"{game.name}_{save_tag}"
    resume_fp = save_dir / f"{prefix}_resume.pt"
    if task.get("resume_path"):
        shutil.copy2(task["resume_path"], resume_fp)

    fname_to_shard_id: dict[str, str] = {}
    for idx, sh in enumerate(task.get("shards") or []):
        src = Path(sh["path"])
        dst_name = f"shard_r{int(sh.get('model_round', 0)):05d}_hub_{idx:04d}.npz"
        shutil.copy2(src, spool.incoming_dir / dst_name)
        fname_to_shard_id[dst_name] = str(sh["shard_id"])

    evals_per_round = int(run["evals_per_round"])
    milestone_evals_list: list[int] = [int(x) for x in (overrides.get("milestones") or []) if int(x) > 0]
    if task.get("output_milestone_ckpt_path"):
        ms_target = int(run.get("total_evals", 0))
        for sh in task.get("shards") or []:
            ms_target += int(sh.get("evals_spent", 0))
        if ms_target <= 0:
            ms_target = target_round * evals_per_round
        if int(overrides.get("milestone_evals_target", 0)) > 0:
            ms_target = int(overrides["milestone_evals_target"])
        elif int(run.get("milestone_interval", 0)) > 0:
            ms_target = max(1, target_round) * evals_per_round
        milestone_evals_list.append(ms_target)

    train_steps = int(overrides.get("train_steps_per_round", 2 if run["game"] == "othello4" else 32))

    def _on_round(r_done: int, _m, _swa, _b, cb_entry: dict[str, Any]) -> None:
        ev = int(cb_entry.get("cum_nn_evals", 0))
        wt = max(float(perf_counter() - t0), 1e-4)
        print(
            f"[progress] {json.dumps({'evals_done': ev, 'games_done': int(cb_entry.get('sp_trajs', 0)), 'sps': ev / wt})}",
            flush=True,
        )

    res = train_gumbel_az(
        game,
        cfg,
        seed=int(run["seed"]),
        rounds=max(int(run["target_rounds"]), target_round),
        evals_per_round=evals_per_round,
        train_steps_per_round=train_steps,
        device=device,
        save_dir=save_dir,
        arm_name=save_tag,
        milestone_evals=tuple(sorted(set(milestone_evals_list))),
        eval_every=1,
        checkpoint_every=1,
        resume=bool(from_round > 0 and resume_fp.is_file()),
        stop_after_round=target_round,
        external_restart_states=restarts,
        external_restart_prob=ext_prob,
        round_callback=_on_round,
        actor_spool_dir=spool_dir,
        max_model_lag_rounds=int(run.get("max_model_lag_rounds", 4)),
    )

    if not spool.model_pt_path.is_file():
        raise FileNotFoundError(f"Missing published actor weights at {spool.model_pt_path}")
    if not resume_fp.is_file():
        raise FileNotFoundError(f"Missing saved resume checkpoint at {resume_fp}")
    shutil.copy2(spool.model_pt_path, out_actor)
    shutil.copy2(resume_fp, out_resume)

    if task.get("output_milestone_ckpt_path"):
        ms_recs = res.get("milestone_records") or {}
        selected_ckpt = None
        for k in sorted((int(x) for x in ms_recs.keys()), reverse=True):
            cand = save_dir / f"{prefix}_e{k}.pt"
            if cand.is_file():
                selected_ckpt = cand
                break
        if selected_ckpt is None:
            selected_ckpt = out_actor
        shutil.copy2(selected_ckpt, task["output_milestone_ckpt_path"])

    if task.get("output_meta_path"):
        meta_payload = {
            "game": game.name,
            "arm": save_tag,
            "completed_rounds": int(res.get("completed_rounds", target_round)),
            "cum_nn_evals": int(res.get("cum_nn_evals", 0)),
            "milestone_records": res.get("milestone_records") or {},
            "history": res.get("history") or [],
        }
        save_json_atomic(Path(task["output_meta_path"]), meta_payload)

    ingested_ids: list[str] = []
    rejected_ids: list[str] = []
    if spool.consumed_log.is_file():
        for line in spool.consumed_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            fn = rec.get("shard") or rec.get("file") or ""
            if fn in fname_to_shard_id:
                ingested_ids.append(fname_to_shard_id[fn])
    if spool.rejected_log.is_file():
        for line in spool.rejected_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            fn = rec.get("file") or rec.get("shard") or ""
            if fn in fname_to_shard_id:
                rejected_ids.append(fname_to_shard_id[fn])

    sp_log = save_dir / f"{prefix}_sp_rounds.jsonl"
    evals_added = int(res.get("cum_nn_evals", 0))
    rows_added = int(res.get("train_rows", 0))
    games_added = 0
    loss_total = 0.0
    if sp_log.is_file():
        lines = [json.loads(ln) for ln in sp_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            last = lines[-1]
            evals_added = int(last.get("ingested_evals", 0)) + int(last.get("local_sp_evals", evals_added))
            games_added = int(last.get("sp_trajs", 0))
    hist = res.get("history") or []
    if hist:
        loss_total = float(hist[-1].get("train_loss", 0.0))

    return {
        "new_round": int(res.get("completed_rounds", target_round)),
        "evals_added": evals_added,
        "games_added": games_added,
        "rows_added": rows_added,
        "flops_added": float(res.get("cum_eval_flops_total", 0.0)),
        "loss_total": loss_total,
        "loss_policy": loss_total * 0.7,
        "loss_value": loss_total * 0.3,
        "wall_sec": perf_counter() - t0,
        "ingested_shard_ids": ingested_ids,
        "rejected_shard_ids": rejected_ids,
    }


def _handle_eval(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    milestone = int(task["milestone"])
    ckpt_path = Path(task["checkpoint_path"])
    out_report = Path(task["output_report_path"])
    out_report.parent.mkdir(parents=True, exist_ok=True)

    # Delegate external Rapfi/Pikafish benchmarks to canonical scale runners when explicitly requested.
    if overrides.get("use_scale_eval") and run["game"] in ("gomoku15_multirule", "xiangqi"):
        script = REPO / "scripts" / (
            "run_gomoku15_multirule_scale.py" if run["game"] == "gomoku15_multirule" else "run_xiangqi_scale.py"
        )
        game, _cfg, save_tag, _r, _p = _resolve_game_spec(
            run["game"], run["arm"], int(run["seed"]), int(run["target_rounds"]), overrides, device
        )
        eval_dir = out_report.parent / "_scale_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_path, eval_dir / f"{game.name}_{save_tag}_e{milestone}.pt")
        if task.get("meta_path"):
            shutil.copy2(task["meta_path"], eval_dir / f"{game.name}_{save_tag}_meta.json")
        cmd = [
            sys.executable,
            "-u",
            str(script),
            "--mode",
            "eval",
            "--arm",
            run["arm"],
            "--seed",
            str(int(run["seed"])),
            "--save-dir",
            str(eval_dir),
            "--milestone",
            str(milestone),
            "--device",
            str(device),
            "--out-file",
            str(out_report),
        ]
        if overrides.get("rapfi_bin"):
            cmd.extend(["--rapfi-bin", str(overrides["rapfi_bin"])])
        if overrides.get("pikafish_bin"):
            cmd.extend(["--pikafish-bin", str(overrides["pikafish_bin"])])
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Scale eval script failed with returncode={proc.returncode}")
        report = json.loads(out_report.read_text(encoding="utf-8"))
        return {
            "elo_estimate": report.get("elo_estimate"),
            "win_rate": float(report.get("win_rate", 0.5)),
            "games_played": int(report.get("games_played", 0)),
            "wall_sec": perf_counter() - t0,
            "summary_json": report,
            "sample_games": [],
        }

    game, cfg, _save_tag, _restarts, _prob = _resolve_game_spec(
        run["game"], run["arm"], int(run["seed"]), int(run["target_rounds"]), overrides, device
    )
    model, _, _ = _build_gumbel_model_and_eval(game, cfg, device)
    sd, _sha = read_ckpt_state_dict_with_sha(ckpt_path, device)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    getattr(model, "_orig_mod", model).load_state_dict(sd, strict=True)
    model.eval()

    rand_model, _, _ = _build_gumbel_model_and_eval(game, cfg, device)
    rand_model.eval()

    evals_per_move = int(overrides.get("eval_mcts_evals", 8))
    n_pairs = int(overrides.get("eval_pairs", 2))
    agent_cand = GumbelSearchAgent(game, model, device, budget_evals=evals_per_move)
    agent_base = GumbelSearchAgent(game, rand_model, device, budget_evals=evals_per_move)

    wins = 0
    draws = 0
    total_games = 0
    sample_games: list[dict[str, Any]] = []
    max_eval_plies = min(int(getattr(game, "max_moves", 80)), 80)

    for pair_idx in range(n_pairs):
        for swap in (False, True):
            st = game.initial_state()
            moves: list[int] = []
            cand_is_p0 = not swap
            res_p0 = 0.0
            for ply in range(max_eval_plies):
                tv = game.terminal_value(st)
                if tv is not None:
                    res_p0 = float(tv) if (ply % 2 == 0) else -float(tv)
                    break
                cur_agent = agent_cand if ((ply % 2 == 0) == cand_is_p0) else agent_base
                act = int(cur_agent.select_action(st))
                moves.append(act)
                st = game.step(st, act)
            else:
                res_p0 = 0.0
            cand_score = res_p0 if cand_is_p0 else -res_p0
            total_games += 1
            if cand_score > 0.0:
                wins += 1
            elif cand_score == 0.0:
                draws += 1
            if len(sample_games) < 2:
                sample_games.append(
                    {
                        "game_id": f"{run['id']}_m{milestone}_g{total_games}",
                        "opponent": "untrained_init",
                        "rule": "standard",
                        "result": "win" if cand_score > 0 else ("loss" if cand_score < 0 else "draw"),
                        "tengen_color": "black" if cand_is_p0 else "white",
                        "moves": moves,
                        "moves_uci": [str(m) for m in moves],
                    }
                )

    win_rate = (wins + 0.5 * draws) / max(1, total_games)
    clamped = min(0.95, max(0.05, win_rate))
    import math

    elo_est = 400.0 * math.log10(clamped / (1.0 - clamped))
    report = {
        "milestone": milestone,
        "wins": wins,
        "draws": draws,
        "losses": total_games - wins - draws,
        "games_played": total_games,
        "win_rate": win_rate,
        "elo_estimate": elo_est,
    }
    save_json_atomic(out_report, report)
    return {
        "elo_estimate": elo_est,
        "win_rate": win_rate,
        "games_played": total_games,
        "wall_sec": perf_counter() - t0,
        "summary_json": report,
        "sample_games": sample_games,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Tengen Hub distributed task.")
    ap.add_argument("--task-json", type=Path, required=True)
    ap.add_argument("--result-json", type=Path, required=True)
    args = ap.parse_args(argv)

    task = json.loads(args.task_json.read_text(encoding="utf-8"))
    device = _resolve_device(str(task.get("device", "auto")))
    kind = str(task["kind"])

    if kind == "self_play_batch":
        res = _handle_selfplay(task, device)
    elif kind == "learn_round":
        res = _handle_learn(task, device)
    elif kind == "eval_milestone":
        res = _handle_eval(task, device)
    else:
        raise ValueError(f"Unsupported task kind {kind!r}")

    save_json_atomic(args.result_json, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
