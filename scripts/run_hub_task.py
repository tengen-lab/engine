#!/usr/bin/env python3
"""Unified PyTorch/Triton execution entrypoint invoked by `tengen-worker` (`--driver pytorch`).

Every Hub run trains with Continual Self-Play v2.1: the config comes from the `--continual` path of the scale
scripts. `run.target_rounds` never reaches this file's hyperparameters; it only tells the Hub when to stop
dispatching (0 = never).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.run_gomoku15_multirule_scale as gm_scale
import scripts.run_xiangqi_scale as xq_scale
from minimax_flow.distributed import ActorSpool, SelfPlayActorWorker, publish_actor_model_file
from minimax_flow.shard_verification import VerifierSelfTestFailed, verifier_self_test
from minimax_flow.device_check import DeviceCheckFailed, check_device, sample_roots
from minimax_flow.games import GAMES, Game
from minimax_flow.idea30_kit import read_ckpt_state_dict_with_sha, save_json_atomic
from minimax_flow.pb_bvw import (
    GumbelSearchAgent,
    PBBVWConfig,
    _build_gumbel_model_and_eval,
    train_gumbel_az,
)
from scripts.hub_external_eval import load_ladder, resolve_engine, run_external_ladder


def _small_arm(d_model: int, n_outer: int, *, lr: float) -> dict[str, Any]:
    """Scale the `u_dw_ray` layout of `XQ_SPECS` down: 64 channels per head, half-width inner blocks."""
    return {
        "arch": "u_dw_ray",
        "d_model": d_model,
        "n_heads": d_model // 64,
        "depth": 3 * n_outer,
        "n_outer_override": n_outer,
        "d_inner_override": d_model // 2,
        "ffn_hidden_override": d_model,
        "pos_mode": "edge_dist",
        "edge_dist_k": 5,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": lr,
        "lr_warmup_rounds": 8,
    }


# Networks for games without a scale script (go9, othello). An arm only defines the network; the training recipe
# is the one of the scale scripts.
_SMALL_ARMS: dict[str, dict[str, Any]] = {
    "mini": {**_small_arm(64, 2, lr=1.0e-3), "arch": "transformer", "d_model": 32, "n_heads": 4, "depth": 2, "cond_mode": "none"},
    "b2c64": _small_arm(64, 2, lr=8.0e-4),
    "b3c128": _small_arm(128, 3, lr=6.0e-4),
}

# `config_overrides` keys -> scale-script flags. Anything else is rejected, so that a typo or a retired key
# (static openings, fixed LR horizons) cannot silently train a different recipe.
_TRAIN_OVERRIDE_FLAGS: dict[str, str] = {
    "train_steps_per_round": "--train-steps",
    "n_parallel_sp": "--n-parallel-sp",
    "n_evals_full": "--n-evals-full",
    "root_buf_cap": "--root-buf-cap",
    "lr_decay_rounds": "--lr-decay-rounds",
    "compile_eval": "--compile-eval",
    "grad_checkpoint": "--grad-checkpoint",
}
# A resume checkpoint is mostly the replay buffer (sparse masks and policies), several GB uncompressed for Xiangqi.
_COPY_CHUNK = 16 * 1024 * 1024
_SMOKE_EVAL_OVERRIDES = frozenset({"eval_mcts_evals", "eval_pairs"})


@dataclass(frozen=True)
class RunSetup:
    game: Game
    cfg: PBBVWConfig
    save_tag: str
    rounds: int
    train_steps: int


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def resolve_run_setup(run: dict[str, Any], overrides: dict[str, Any], device: torch.device) -> RunSetup:
    """Derive the `--continual` training setup shared by this run's self-play, learning and evaluation tasks."""
    game_name, arm, seed = str(run["game"]), str(run["arm"]), int(run["seed"])
    unknown = sorted(set(overrides) - set(_TRAIN_OVERRIDE_FLAGS) - _SMOKE_EVAL_OVERRIDES)
    if unknown:
        raise ValueError(f"Unsupported config_overrides {unknown}; valid: {sorted({*_TRAIN_OVERRIDE_FLAGS, *_SMOKE_EVAL_OVERRIDES})}")
    argv = ["--mode", "train", "--continual", "--seed", str(seed)]
    for key, flag in _TRAIN_OVERRIDE_FLAGS.items():
        if key in overrides:
            argv += [flag, str(overrides[key])]

    if game_name in ("gomoku15_multirule", "xiangqi"):
        scale, arms = (gm_scale, gm_scale.SPECS) if game_name == "gomoku15_multirule" else (xq_scale, xq_scale.XQ_SPECS)
        if arm not in arms:
            raise ValueError(f"Unknown {game_name} arm {arm!r}; valid: {sorted(arms)}")
        args = scale.build_arg_parser().parse_args([*argv, "--arm", arm])
        cfg = scale.train_cfg_from_args(args, device)
        save_tag = scale.save_tag_for(arm, seed=seed, continual=True)
    elif game_name in GAMES:
        scale = xq_scale
        if arm not in _SMALL_ARMS:
            raise ValueError(f"Unknown {game_name} arm {arm!r}; valid: {sorted(_SMALL_ARMS)}")
        args = scale.build_arg_parser().parse_args(argv)
        cfg = scale.train_cfg_from_args(args, device, spec=_SMALL_ARMS[arm], game_name=game_name)
        if GAMES[game_name].action_mode == "place_pass":
            cfg.pass_token_mode = "cls"  # PASS has no board cell to read its logit from
        save_tag = f"{arm}_cont_s{seed}"
    else:
        raise ValueError(f"Unsupported game {game_name!r}; known: {sorted(GAMES)}")

    rounds, _ = scale.resolve_round_horizon(args)
    if "train_steps_per_round" in overrides:
        train_steps = int(args.train_steps)
    else:
        # The recipe fixes trained rows per new evaluation, so steps follow the run's round size.
        train_steps = max(1, round(int(args.train_steps) * int(run["evals_per_round"]) / int(args.evals_per_round)))
    return RunSetup(game=GAMES[game_name], cfg=cfg, save_tag=save_tag, rounds=rounds, train_steps=train_steps)


def _task_seed(task: dict[str, Any]) -> int:
    """Give every lease its own self-play stream; shards of one round share weights and would otherwise repeat games."""
    run = task["run"]
    key = f"{run['id']}|{int(run['seed'])}|{int(task['model_round'])}|{task['lease_id']}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


@contextlib.contextmanager
def _claim_unfinished_games(state_dir: str | None) -> Iterator[Path | None]:
    """Lock one unfinished-games file for this process (one file per concurrently running actor of the run)."""
    if not state_dir:
        yield None
        return
    root = Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    idx = 0
    while True:
        with (root / f"actor_{idx}.lock").open("a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                idx += 1
                continue
            yield root / f"actor_{idx}.games"
            return


def _handle_selfplay(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    setup = resolve_run_setup(run, dict(task.get("config_overrides") or {}), device)
    game, cfg = setup.game, setup.cfg
    model_round = int(task["model_round"])
    out_shard = Path(task["output_shard_path"])
    out_shard.parent.mkdir(parents=True, exist_ok=True)
    spool_dir = out_shard.parent / "_sp_spool"
    publish_actor_model_file(
        spool_dir,
        model_path=Path(task["model_path"]),
        round_idx=model_round,
        cum_evals=int(run.get("total_evals", 0)),
        game=game,
        arm_name=setup.save_tag,
        cfg=cfg,
        tau_play=float(cfg.tau_play_start),
    )

    worker = SelfPlayActorWorker(
        game,
        cfg,
        spool_dir=spool_dir,
        device=device,
        actor_id=str(task.get("node_id", "hub_actor")),
        evals_per_shard=int(task["target_evals"]),
        seed=_task_seed(task),
    )
    with _claim_unfinished_games(task.get("actor_state_dir")) as games_fp:
        if games_fp is not None:
            worker.load_unfinished_games(
                games_fp, current_round=model_round, max_model_lag_rounds=int(run["max_model_lag_rounds"])
            )
        with sample_roots() as samples:
            shard_fp = worker.run_one_shard()
        check_started = perf_counter()
        check_device(samples, _load_eval_model(setup, Path(task["model_path"]), torch.device("cpu")), cfg)
        self_check_sec = perf_counter()-check_started
        if shard_fp is None:
            raise RuntimeError("SelfPlayActorWorker did not emit a shard")
        if games_fp is not None:
            worker.save_unfinished_games(games_fp)
    shutil.move(str(shard_fp), str(out_shard))

    with np.load(out_shard, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
        rows_count = int(meta["rows"])

    wall_sec = perf_counter() - t0
    evals_spent = int(meta["evals"])
    games_count = int(meta["n_trajs_added"])
    _print_progress(evals_spent, games_count, wall_sec)
    sig = {k: meta[k] for k in ("game_name", "arch", "d_model", "depth", "continual", "tau_play", "model_round")}
    return {
        "self_check_sec": self_check_sec,
        "model_rounds": meta["model_rounds"],
        "evals_spent": evals_spent,
        "games_count": games_count,
        "rows_count": rows_count,
        "wall_sec": wall_sec,
        "signature_json": json.dumps({**sig, "n_evals_full": int(cfg.n_evals_full)}, ensure_ascii=False),
    }


def _print_progress(evals_done: int, games_done: int, wall_sec: float) -> None:
    payload = {"evals_done": int(evals_done), "games_done": int(games_done), "sps": evals_done / max(wall_sec, 1e-4)}
    print(f"[progress] {json.dumps(payload)}", flush=True)


def _handle_learn(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    setup = resolve_run_setup(run, dict(task.get("config_overrides") or {}), device)
    game, cfg, save_tag = setup.game, setup.cfg, setup.save_tag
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
        with gzip.open(task["resume_path"], "rb") as src, resume_fp.open("wb") as dst:
            shutil.copyfileobj(src, dst, _COPY_CHUNK)
    elif from_round > 0:
        raise ValueError(f"learn_round from_round={from_round} needs a resume checkpoint; refusing to restart training from scratch")

    shard_inputs = {}
    for idx, sh in enumerate(task.get("shards") or []):
        src = Path(sh["path"])
        dst_name = f"shard_r{int(sh.get('model_round', 0)):05d}_hub_{idx:04d}.npz"
        shutil.copy2(src, spool.incoming_dir / dst_name)
        shard_inputs[dst_name] = sh

    def _on_round(_r_done: int, _m, _swa, _b, entry: dict[str, Any]) -> None:
        _print_progress(entry["ingested_evals"] + entry["local_sp_evals"], entry["sp_trajs"], perf_counter() - t0)

    res = train_gumbel_az(
        game,
        cfg,
        seed=int(run["seed"]),
        rounds=setup.rounds,
        evals_per_round=int(run["evals_per_round"]),
        train_steps_per_round=setup.train_steps,
        device=device,
        save_dir=save_dir,
        arm_name=save_tag,
        eval_every=1,
        checkpoint_every=1,
        resume=from_round > 0,
        stop_after_round=target_round,
        round_callback=_on_round,
        actor_spool_dir=spool_dir, shard_inputs=shard_inputs,
        verify_models={m["round"]:Path(m["path"]) for m in task["verify_models"]},
        max_model_lag_rounds=int(run["max_model_lag_rounds"]),
    )

    if not spool.model_pt_path.is_file():
        raise FileNotFoundError(f"Missing published actor weights at {spool.model_pt_path}")
    shutil.copy2(spool.model_pt_path, out_actor)
    with resume_fp.open("rb") as src, gzip.open(out_resume, "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst, _COPY_CHUNK)
    if task.get("output_milestone_ckpt_path"):
        # Hub milestones are round numbers, so a milestone is the full-precision raw weights of this round.
        shutil.copy2(save_dir / f"{prefix}.pt", task["output_milestone_ckpt_path"])

    history = res["history"]
    last = history[-1]
    prev = history[-2] if len(history) > 1 else {}

    def _added(key: str) -> float:
        return last[key] - prev.get(key, 0)

    if task.get("output_meta_path"):
        save_json_atomic(
            Path(task["output_meta_path"]),
            {
                "game": game.name,
                "arm": save_tag,
                "continual": True,
                "completed_rounds": int(res["completed_rounds"]),
                "cum_nn_evals": int(res["cum_nn_evals"]),
                "history": history,
            },
        )

    return {
        "new_round": int(res["completed_rounds"]),
        "evals_added": int(last["ingested_evals"]) + int(last["local_sp_evals"]),
        "games_added": int(last["sp_trajs"]),
        "rows_added": int(_added("buf_rows_added")),
        "flops_added": float(_added("total_petaflops")) * 1e15,
        "loss_total": float(last["train_loss"]),
        "loss_policy": float(last["train_policy_loss"]),
        "loss_value": float(last["train_value_loss"]),
        "wall_sec": perf_counter() - t0,
        "shard_verdicts": res["shard_verdicts"], "verification_sec": last["verification_sec"],
    }


def _load_eval_model(setup: RunSetup, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model, _, _ = _build_gumbel_model_and_eval(setup.game, setup.cfg, device)
    sd, _sha = read_ckpt_state_dict_with_sha(ckpt_path, device)
    model.load_state_dict(sd, strict=True)
    return model.eval()


def _handle_eval(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    run = task["run"]
    overrides = dict(task.get("config_overrides") or {})
    milestone = int(task["milestone"])
    out_report = Path(task["output_report_path"])
    out_report.parent.mkdir(parents=True, exist_ok=True)
    setup = resolve_run_setup(run, overrides, device)
    ckpt_path = Path(task["checkpoint_path"])
    game_id_prefix = f"{run['id']}_m{milestone}"

    ladder = load_ladder()
    if setup.game.name in ladder["games"]:
        engine = resolve_engine(setup.game.name, ladder)
        with sample_roots() as samples:
            report, sample_games = run_external_ladder(
            setup.game.name,
            _load_eval_model(setup, ckpt_path, device),
            device,
            engine=engine,
            ladder=ladder,
            game_id_prefix=game_id_prefix,
            on_tier_done=lambda games, evals: _print_progress(evals, games, perf_counter() - t0),
        )
        # Ratings are computed by the Hub from the per-tier rows; a single Elo over mixed opponents means nothing.
        elo = None
    elif setup.game.name.startswith("othello"):
        report, sample_games, samples = _eval_vs_untrained(setup, ckpt_path, device, overrides, game_id_prefix)
        elo = report["elo_estimate"]
    else:
        raise ValueError(f"No evaluation ladder is defined for {setup.game.name!r}")

    check_started = perf_counter()
    check_device(samples, _load_eval_model(setup, ckpt_path, torch.device("cpu")), setup.cfg)
    self_check_sec = perf_counter()-check_started
    report.update(milestone=milestone, elo_estimate=elo, sample_games=sample_games)
    save_json_atomic(out_report, report)
    return {"wall_sec": perf_counter() - t0, "self_check_sec": self_check_sec}


def _eval_vs_untrained(
    setup: RunSetup,
    ckpt_path: Path,
    device: torch.device,
    overrides: dict[str, Any],
    game_id_prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Othello has no external engine: only verify the pipeline against an untrained network."""
    game = setup.game
    model = _load_eval_model(setup, ckpt_path, device)
    rand_model, _, _ = _build_gumbel_model_and_eval(game, setup.cfg, device)
    rand_model.eval()

    evals_per_move = int(overrides.get("eval_mcts_evals", 8))
    n_pairs = int(overrides.get("eval_pairs", 2))
    agent_cand = GumbelSearchAgent(game, model, device, budget_evals=evals_per_move)
    agent_base = GumbelSearchAgent(game, rand_model, device, budget_evals=evals_per_move)

    wins = 0
    draws = 0
    total_games = 0
    games: list[dict[str, Any]] = []

    samples = []
    for opening_id in range(n_pairs):
        for swap in (False, True):
            st = game.initial_state()
            moves: list[int] = []
            cand_is_p0 = not swap
            while (tv := game.terminal_value(st)) is None:
                cur_agent = agent_cand if ((len(moves) % 2 == 0) == cand_is_p0) else agent_base
                if cur_agent is agent_cand and len(samples) < 4:
                    with sample_roots() as picked:
                        act = int(cur_agent.select_action(st))
                    samples.extend(picked)
                else:
                    act = int(cur_agent.select_action(st))
                moves.append(act)
                st = game.step(st, act)
            res_p0 = float(tv) if len(moves) % 2 == 0 else -float(tv)
            cand_score = res_p0 if cand_is_p0 else -res_p0
            total_games += 1
            if cand_score > 0.0:
                wins += 1
            elif cand_score == 0.0:
                draws += 1
            games.append(
                {
                    "game_id": f"{game_id_prefix}_g{total_games}",
                    "tier": 0, "opening_id": opening_id,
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
    elo_est = 400.0 * math.log10(clamped / (1.0 - clamped))
    report = {
        "game": game.name,
        "opponent": "untrained_init",
        "our_evals": evals_per_move,
        "wins": wins,
        "draws": draws,
        "losses": total_games - wins - draws,
        "games_played": total_games,
        "win_rate": win_rate,
        "elo_estimate": elo_est,
    }
    report["games"] = games
    return report, [{k: v for k, v in g.items() if k not in ("tier", "opening_id")} for g in games[:2]], samples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Tengen Hub distributed task.")
    ap.add_argument("--task-json", type=Path, required=True)
    ap.add_argument("--result-json", type=Path, required=True)
    args = ap.parse_args(argv)

    version = int((REPO / "hub_client_version").read_text())
    if int(os.environ.get("TENGEN_BINARY_VERSION", version)) != version:
        raise RuntimeError("Rebuild tengen to match this checkout before running tasks")
    task = json.loads(args.task_json.read_text(encoding="utf-8"))
    device = _resolve_device(str(task.get("device", "auto")))
    kind = str(task["kind"])

    if kind == "self_play_batch":
        res = _handle_selfplay(task, device)
    elif kind == "learn_round":
        res = _handle_learn(task, device)
    elif kind == "verify_eval":
        from scripts.hub_verify_eval import verify_report
        setup = resolve_run_setup(task["run"], task["config_overrides"], device)
        model = _load_eval_model(setup, Path(task["checkpoint_path"]), device)
        verifier_self_test(setup.game,setup.cfg,model,device)
        res = verify_report(Path(task["report_path"]), setup.game.name, task["run"]["id"],
                            task["milestone"], load_ladder(), model, device)
    elif kind == "eval_milestone":
        res = _handle_eval(task, device)
    else:
        raise ValueError(f"Unsupported task kind {kind!r}")

    save_json_atomic(args.result_json, res)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DeviceCheckFailed,VerifierSelfTestFailed) as exc:
        sys.exit(str(exc))
