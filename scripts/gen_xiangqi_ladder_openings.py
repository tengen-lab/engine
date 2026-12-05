"""Extend the 50 held-out Xiangqi evaluation openings to the public ladder's 124.

The first 50 are copied unchanged from data/xiangqi_balanced_eval_50.json, so games already played on
openings 0..49 keep their meaning. The rest are 4-ply lines that Pikafish rates within the same
centipawn bound. None of them starts with a training opening's first two plies or reaches a position
(up to left-right mirroring) used by the training or evaluation sets, and no 2-ply start is used more
than twice. Every balanced 2-ply opening is already in one of the two sets, hence the 4-ply lines.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.external_binaries import engine_binary  # noqa: E402
import minimax_flow.games  # noqa: E402,F401
from minimax_flow.xiangqi import XiangqiGame  # noqa: E402
from minimax_flow.xiangqi_external import PikafishUCIPlayer  # noqa: E402
from scripts.gen_xiangqi_balanced_openings import _canon_2ply_key, _canon_state_z2  # noqa: E402

LADDER_OPENINGS = 124  # the Hub records each pair's openings in a 124-bit mask
PER_START = 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pikafish-bin", default=str(engine_binary("pikafish")))
    ap.add_argument("--eval-nodes", type=int, default=400)
    ap.add_argument("--cp-bound", type=int, default=80)
    ap.add_argument("--count", type=int, default=LADDER_OPENINGS)
    ap.add_argument("--seed", type=int, default=2042)
    ap.add_argument("--eval", type=Path, default=REPO / "data" / "xiangqi_balanced_eval_50.json")
    ap.add_argument("--train", type=Path, default=REPO / "data" / "xiangqi_balanced_train.json")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "xiangqi_ladder_openings_124.json")
    args = ap.parse_args()

    game = XiangqiGame()
    s0 = game.initial_state()
    base = json.loads(args.eval.read_text(encoding="utf-8"))
    train = json.loads(args.train.read_text(encoding="utf-8"))
    taken_states = {_canon_state_z2(game, bytes.fromhex(r["state_hex"])) for r in base["openings"] + train["openings"]}
    train_starts = {_canon_2ply_key(*r["moves"][:2]) for r in train["openings"]}
    per_start: dict[tuple[str, str], int] = {}
    extra: list[dict] = []
    rng = random.Random(args.seed)
    attempts = 0
    with PikafishUCIPlayer(binary_path=args.pikafish_bin, nodes=args.eval_nodes, threads=1) as pf:
        while len(base["openings"]) + len(extra) < args.count:
            attempts += 1
            if attempts > 200_000:
                raise RuntimeError(f"only {len(extra)} extra openings after {attempts} attempts")
            moves, state = [], s0
            for _ in range(4):
                legal = game.legal_actions(state)
                if not legal or game.terminal_value(state) is not None:
                    break
                action = legal[rng.randrange(len(legal))]
                moves.append(game.action_to_uci(state, action))
                state = game.step(state, action)
            if len(moves) < 4 or game.terminal_value(state) is not None:
                continue
            start = _canon_2ply_key(moves[0], moves[1])
            key = _canon_state_z2(game, state)
            if start in train_starts or per_start.get(start, 0) >= PER_START or key in taken_states:
                continue
            _, cp = pf.search_position(moves_uci=moves)
            if cp is None or abs(int(cp)) > args.cp_bound:
                continue
            taken_states.add(key)
            per_start[start] = per_start.get(start, 0) + 1
            extra.append({"moves": moves, "cp": int(cp), "state_hex": state.hex(), "plies": 4})

    payload = {
        "game": "xiangqi",
        "cp_bound": args.cp_bound,
        "eval_nodes": args.eval_nodes,
        "seed": args.seed,
        "count": len(base["openings"]) + len(extra),
        "first_from": args.eval.name,
        "openings": base["openings"] + extra,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[xq_ladder_openings] {payload['count']} openings ({len(extra)} new, {attempts} attempts) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
