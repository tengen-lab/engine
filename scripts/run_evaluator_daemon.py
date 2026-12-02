#!/usr/bin/env python3
"""Sidecar milestone evaluator daemon that keeps heavy GPU/CPU evals off the Learner's critical path."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.distributed import EvaluatorDaemon


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sidecar EvaluatorDaemon for asynchronous milestone evaluation.")
    ap.add_argument("--game", choices=["gomoku15_multirule", "xiangqi"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rapfi-bin", default="")
    ap.add_argument("--pikafish-bin", default="")
    ap.add_argument("--poll-sec", type=float, default=30.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--stop-at-milestone", type=int, default=0)
    ap.add_argument("--stop-sentinel", type=Path, default=None)
    args, unknown_extra = ap.parse_known_args(argv)

    extra_args = list(unknown_extra)
    if args.rapfi_bin:
        extra_args.extend(["--rapfi-bin", str(args.rapfi_bin)])
    if args.pikafish_bin:
        extra_args.extend(["--pikafish-bin", str(args.pikafish_bin)])

    daemon = EvaluatorDaemon(
        save_dir=args.save_dir,
        game_kind=args.game,
        arm=args.arm,
        seed=int(args.seed),
        extra_args=extra_args,
        device=str(args.device),
    )

    if args.once:
        done = daemon.run_pending_evaluations()
        print(f"[eval_daemon:{daemon.save_tag}] --once evaluated milestones={done}", flush=True)
        return 0

    print(
        f"[eval_daemon:{daemon.save_tag}] Watching {args.save_dir} (device={args.device}, "
        f"poll={args.poll_sec}s, stop_at={args.stop_at_milestone})",
        flush=True,
    )
    done = daemon.run_loop(
        poll_sec=float(args.poll_sec),
        stop_at_milestone=int(args.stop_at_milestone),
        stop_sentinel=args.stop_sentinel,
    )
    print(f"[eval_daemon:{daemon.save_tag}] Exited cleanly; evaluated milestones={done}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
