"""Generate balanced 2-ply & 4-ply Chinese Xiangqi openings filtered by Pikafish evaluation."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.external_binaries import engine_binary
import minimax_flow.games  # noqa: F401
from minimax_flow.xiangqi import XiangqiGame  # noqa: E402
from minimax_flow.xiangqi_external import PikafishUCIPlayer  # noqa: E402


def _mirror_uci_move(uci: str) -> str:
    ff = ord(uci[0]) - ord("a")
    tf = ord(uci[2]) - ord("a")
    return f"{chr(ord('a') + (8 - ff))}{uci[1]}{chr(ord('a') + (8 - tf))}{uci[3]}"


def _canon_2ply_key(m1: str, m2: str) -> tuple[str, str]:
    a = (m1, m2)
    b = (_mirror_uci_move(m1), _mirror_uci_move(m2))
    return a if a <= b else b


def _canon_state_z2(game: XiangqiGame, st: bytes) -> tuple[int, tuple[int, ...]]:
    stm = int(game.state_info(st)[0])
    tok = game.encode_tokens(st).reshape(10, 9)
    a = tuple(int(x) for x in tok.reshape(-1))
    b = tuple(int(x) for x in tok[:, ::-1].reshape(-1))
    return (stm, a if a <= b else b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pikafish-bin", default=str(engine_binary("pikafish")))
    ap.add_argument("--eval-nodes", type=int, default=400)
    ap.add_argument("--cp-bound", type=int, default=80)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--n-4ply-sample", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2041)
    ap.add_argument("--out-dir", default=str(REPO / "data"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    game = XiangqiGame()
    s0 = game.initial_state()
    red_acts = game.legal_actions(s0)

    # Deduplicate 1st ply by z2_h mirror symmetry cleanly before 2nd ply expansion
    seen_1ply: dict[str, str] = {}
    for a1 in red_acts:
        u1 = game.action_to_uci(s0, a1)
        m1 = _mirror_uci_move(u1)
        key1 = u1 if u1 <= m1 else m1
        if key1 not in seen_1ply:
            seen_1ply[key1] = u1

    seen_2ply: dict[tuple[str, str], tuple[str, str, bytes]] = {}
    for u1 in sorted(seen_1ply.values()):
        a1 = game.uci_to_action(s0, u1)
        s1 = game.step(s0, a1)
        for a2 in game.legal_actions(s1):
            u2 = game.action_to_uci(s1, a2)
            ck = _canon_2ply_key(u1, u2)
            if ck not in seen_2ply:
                s2 = game.step(s1, a2)
                if game.terminal_value(s2) is None:
                    seen_2ply[ck] = (u1, u2, s2)

    all_2ply = list(seen_2ply.values())
    rng = random.Random(int(args.seed))
    rng.shuffle(all_2ply)

    balanced_2ply: list[dict] = []
    with PikafishUCIPlayer(binary_path=args.pikafish_bin, nodes=args.eval_nodes, threads=1) as pf:
        for u1, u2, s2 in all_2ply:
            _, cp = pf.search_position(moves_uci=[u1, u2])
            if cp is not None and abs(int(cp)) <= int(args.cp_bound):
                balanced_2ply.append({"moves": [u1, u2], "cp": int(cp), "state_hex": s2.hex(), "plies": 2})

        if len(balanced_2ply) < int(args.n_eval) + 64:
            raise RuntimeError(
                f"Too few balanced 2-ply Xiangqi openings ({len(balanced_2ply)}); raise cp-bound={args.cp_bound}"
            )

        rng.shuffle(balanced_2ply)
        eval_50 = balanced_2ply[: int(args.n_eval)]
        train_pool = list(balanced_2ply[int(args.n_eval) :])
        eval_state_keys = {_canon_state_z2(game, bytes.fromhex(row["state_hex"])) for row in eval_50}
        seen_4ply_states: set[tuple[int, tuple[int, ...]]] = set()

        # Sample balanced 4-ply extensions strictly from train_pool (Z2 board+stm disjoint from eval_50)
        cand_4ply_pool = list(train_pool)
        added_4ply = 0
        attempts = 0
        seen_4ply: set[tuple[str, str, str, str]] = set()
        while added_4ply < int(args.n_4ply_sample) and attempts < int(args.n_4ply_sample) * 12:
            attempts += 1
            base = cand_4ply_pool[rng.randrange(len(cand_4ply_pool))]
            m1, m2 = base["moves"]
            s2 = bytes.fromhex(base["state_hex"])
            a3s = game.legal_actions(s2)
            if not a3s:
                continue
            a3 = a3s[rng.randrange(len(a3s))]
            m3 = game.action_to_uci(s2, a3)
            s3 = game.step(s2, a3)
            if game.terminal_value(s3) is not None:
                continue
            a4s = game.legal_actions(s3)
            if not a4s:
                continue
            a4 = a4s[rng.randrange(len(a4s))]
            m4 = game.action_to_uci(s3, a4)
            s4 = game.step(s3, a4)
            if game.terminal_value(s4) is not None:
                continue
            k4 = (m1, m2, m3, m4)
            st4_key = _canon_state_z2(game, s4)
            if k4 in seen_4ply or st4_key in eval_state_keys or st4_key in seen_4ply_states:
                continue
            seen_4ply.add(k4)
            seen_4ply_states.add(st4_key)
            _, cp4 = pf.search_position(moves_uci=[m1, m2, m3, m4])
            if cp4 is not None and abs(int(cp4)) <= int(args.cp_bound):
                train_pool.append({"moves": [m1, m2, m3, m4], "cp": int(cp4), "state_hex": s4.hex(), "plies": 4})
                added_4ply += 1

    eval_payload = {
        "game": "xiangqi",
        "cp_bound": int(args.cp_bound),
        "eval_nodes": int(args.eval_nodes),
        "count": len(eval_50),
        "openings": eval_50,
    }
    train_payload = {
        "game": "xiangqi",
        "cp_bound": int(args.cp_bound),
        "eval_nodes": int(args.eval_nodes),
        "count": len(train_pool),
        "n_2ply": sum(1 for r in train_pool if r["plies"] == 2),
        "n_4ply": sum(1 for r in train_pool if r["plies"] == 4),
        "openings": train_pool,
    }
    eval_fp = out_dir / "xiangqi_balanced_eval_50.json"
    train_fp = out_dir / "xiangqi_balanced_train.json"
    eval_fp.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    train_fp.write_text(json.dumps(train_payload, indent=2), encoding="utf-8")
    print(
        f"[xq_opengen] total_2ply_unique={len(all_2ply)} balanced_2ply={len(balanced_2ply)} "
        f"eval_50={eval_fp} train={train_fp} (2ply={train_payload['n_2ply']}, 4ply={train_payload['n_4ply']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
