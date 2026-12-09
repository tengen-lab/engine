#!/usr/bin/env python3
"""Standalone self-play Actor worker that hot-reloads Learner weights and drops compressed `.npz` shards."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.distributed import SelfPlayActorWorker
from minimax_flow.games import GAMES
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


def _resolve_compile_eval(flag: str) -> tuple[bool, str]:
    if flag == "off":
        return False, "default"
    if flag == "on":
        return True, "reduce-overhead"
    return True, flag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a decoupled self-play Actor worker feeding a Learner spool.")
    ap.add_argument("--game", choices=["gomoku15_multirule", "xiangqi"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--spool-dir", type=Path, required=True)
    ap.add_argument("--actor-id", default="")
    ap.add_argument("--evals-per-shard", type=int, default=32768)
    ap.add_argument("--max-pending-shards", type=int, default=8)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--poll-sec", type=float, default=5.0)
    ap.add_argument("--tau-play", type=float, default=-1.0, help="Self-play temperature (<0 tracks Learner meta tau_play).")
    ap.add_argument("--n-parallel-sp", type=int, default=256)
    ap.add_argument("--n-evals-full", type=int, default=32)
    ap.add_argument("--n-evals-fast", type=int, default=1)
    ap.add_argument("--max-considered-actions", type=int, default=16)
    ap.add_argument("--external-restart-prob", type=float, default=-1.0)
    ap.add_argument("--train-openings-file", default="")
    ap.add_argument("--continual", action="store_true", help="Enable horizon-free continual self-play opening diversification and RGSC.")
    ap.add_argument("--lr-decay-rounds", type=int, default=256)
    ap.add_argument("--compile-eval", choices=["on", "off", "default", "reduce-overhead"], default="reduce-overhead")
    ap.add_argument("--stop-sentinel", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    if int(args.n_evals_fast) < 1:
        raise ValueError(f"--n-evals-fast must be >= 1, got {args.n_evals_fast!r}")
    if int(args.max_considered_actions) < 2:
        raise ValueError(f"--max-considered-actions must be >= 2, got {args.max_considered_actions!r}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    compile_eval, compile_eval_mode = _resolve_compile_eval(args.compile_eval)
    continual = bool(args.continual)
    if continual and float(args.external_restart_prob) > 0.0:
        print(
            f"[WARN] --continual running with explicit external_restart_prob={args.external_restart_prob} (ablation override)",
            flush=True,
        )

    if args.game == "gomoku15_multirule":
        if args.arm not in GM_SPECS:
            raise ValueError(f"Unknown gomoku15_multirule arm {args.arm!r}; valid: {sorted(GM_SPECS)}")
        spec = GM_SPECS[args.arm]
        cfg = build_gm15_cfg(
            spec,
            lr_total_rounds=int(spec["default_rounds"]),
            n_evals_full=int(args.n_evals_full),
            n_evals_fast=int(args.n_evals_fast),
            max_considered_actions=int(args.max_considered_actions),
            compile_eval=compile_eval,
            compile_eval_mode=compile_eval_mode,
            compile_train=False,
            use_grad_checkpoint=False,
            n_parallel_sp=int(args.n_parallel_sp),
            continual=continual,
            lr_decay_rounds=int(args.lr_decay_rounds),
        )
        ext_prob = (
            max(0.0, float(args.external_restart_prob))
            if float(args.external_restart_prob) >= 0.0
            else (0.0 if continual else 1.0)
        )
        op_file = Path(args.train_openings_file) if args.train_openings_file else (REPO / "data" / "gomoku15_multirule_train.json")
        restarts = load_multirule_train_restarts(op_file) if ext_prob > 0.0 else None
    else:
        if args.arm not in XQ_SPECS:
            raise ValueError(f"Unknown xiangqi arm {args.arm!r}; valid: {sorted(XQ_SPECS)}")
        spec = XQ_SPECS[args.arm]
        cfg = build_xq_cfg(
            spec,
            lr_total_rounds=int(spec["default_rounds"]),
            n_evals_full=int(args.n_evals_full),
            n_evals_fast=int(args.n_evals_fast),
            max_considered_actions=int(args.max_considered_actions),
            compile_eval=compile_eval,
            compile_eval_mode=compile_eval_mode,
            compile_train=False,
            use_grad_checkpoint=False,
            n_parallel_sp=int(args.n_parallel_sp),
            continual=continual,
            lr_decay_rounds=int(args.lr_decay_rounds),
        )
        ext_prob = (
            max(0.0, float(args.external_restart_prob))
            if float(args.external_restart_prob) >= 0.0
            else (0.0 if continual else 0.5)
        )
        op_file = Path(args.train_openings_file) if args.train_openings_file else (REPO / "data" / "xiangqi_balanced_train.json")
        restarts = load_xq_train_restarts(op_file) if ext_prob > 0.0 else None

    game = GAMES[args.game]
    actor_id = args.actor_id.strip() or f"{args.game}_{args.arm}_{dev}"
    worker = SelfPlayActorWorker(
        game,
        cfg,
        spool_dir=args.spool_dir,
        device=dev,
        actor_id=actor_id,
        evals_per_shard=int(args.evals_per_shard),
        max_pending_shards=int(args.max_pending_shards),
        seed=int(args.seed),
        external_restart_states=restarts,
        external_restart_prob=ext_prob,
    )
    print(
        f"[actor:{actor_id}] Started on {dev} spool={args.spool_dir} "
        f"evals_per_shard={args.evals_per_shard} compile_eval={compile_eval}:{compile_eval_mode}",
        flush=True,
    )
    produced = worker.run_loop(
        max_shards=int(args.max_shards),
        poll_sec=float(args.poll_sec),
        stop_sentinel=args.stop_sentinel,
        tau_play=float(args.tau_play),
    )
    print(f"[actor:{actor_id}] Exited cleanly after producing {produced} shards.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
