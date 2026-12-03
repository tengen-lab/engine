"""Generate D4-disjoint balanced & pro-opening training/eval pools for Freestyle + Standard + Renju."""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pgrm_core  # noqa: E402
from minimax_flow.external_binaries import engine_binary
from minimax_flow.games import GAMES  # noqa: E402
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_NAMES, RULE_RENJU, RULE_STANDARD  # noqa: E402
from minimax_flow.gomoku_opening import OpeningRule, canonical_rif_openings, legal_opening_candidates  # noqa: E402
from minimax_flow.symmetry import BoardSymmetry  # noqa: E402

_MOVE_RE = re.compile(r"([a-o])(\d+)")


def canonical_d4_key_for_moves(rule: int, moves: list[int], sym: BoardSymmetry) -> tuple[int, int, int] | None:
    game = GAMES["gomoku15_multirule"]
    try:
        st = game.state_from_moves(rule, moves)
    except Exception:
        return None
    if game.terminal_value(st) is not None:
        return None
    black_bb = 0
    white_bb = 0
    for idx, mv in enumerate(moves):
        if idx % 2 == 0:
            black_bb |= 1 << int(mv)
        else:
            white_bb |= 1 << int(mv)
    best: tuple[int, int] | None = None
    for g in range(sym.n_elems):
        gb = 0
        gw = 0
        m = black_bb
        while m:
            b = m & -m
            gb |= 1 << int(sym.cell_forward[g, b.bit_length() - 1])
            m ^= b
        w = white_bb
        while w:
            b = w & -w
            gw |= 1 << int(sym.cell_forward[g, b.bit_length() - 1])
            w ^= b
        cand = (gb, gw)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return (int(rule), int(best[0]), int(best[1]))


def parse_rapfi_line(line: str) -> list[int]:
    moves: list[int] = []
    for ch, num_s in _MOVE_RE.findall(line.strip().lower()):
        col = ord(ch) - ord("a")
        row = int(num_s) - 1
        if not (0 <= row < 15 and 0 <= col < 15):
            return []
        act = row * 15 + col
        if act in moves:
            return []
        moves.append(act)
    return moves


def run_rapfi_opengen(
    rapfi_bin: Path,
    *,
    rule_str: str,
    num: int,
    plies: int,
    bal1: int,
    bal2: int,
    window: int,
    threads: int,
) -> list[str]:
    with tempfile.NamedTemporaryFile(mode="r+", prefix=f"opengen_{rule_str}_{plies}p_", suffix=".txt") as tf:
        cmd = [
            str(rapfi_bin),
            "opengen",
            "-n", str(num),
            "-o", tf.name,
            "--min-move", str(plies),
            "--max-move", str(plies),
            "--balance1-node", str(bal1),
            "--balance2-node", str(bal2),
            "--balance-window", str(window),
            "-s", "15",
            "-r", str(rule_str),
            "-t", str(threads),
            "-q",
        ]
        subprocess.run(cmd, cwd=str(rapfi_bin.parent), check=True)
        return [ln.strip() for ln in Path(tf.name).read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_taraguchi_like_openings(rule: int, count: int, seed: int) -> list[list[int]]:
    game = GAMES["gomoku15_multirule"]
    rng = random.Random(seed)
    out: list[list[int]] = []
    for _ in range(count * 8):
        if len(out) >= count:
            break
        st = game.initial_state(rule)
        seq: list[int] = []
        n_plies = 4 if (len(out) % 2 == 0) else 5
        ok = True
        for p in range(n_plies):
            cands = legal_opening_candidates(st, OpeningRule.TARAGUCHI10, dedup_sym=(p < 3))
            if not cands:
                ok = False
                break
            mv = int(rng.choice(cands))
            st = game.step(st, mv)
            if game.terminal_value(st) is not None:
                ok = False
                break
            seq.append(mv)
        if ok:
            out.append(seq)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapfi-bin", default=str(engine_binary("rapfi")))
    args = ap.parse_args()
    rapfi_bin = Path(args.rapfi_bin).expanduser().resolve()
    if not rapfi_bin.exists():
        raise FileNotFoundError(f"Missing Rapfi binary: {rapfi_bin}")
    data_dir = REPO / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sym = BoardSymmetry(15, 15, 225, group="d4", action_mode="place")
    rng = np.random.default_rng(20261203)

    train_records: list[dict] = []
    rif_3ply = canonical_rif_openings()

    for rule_id, rule_str in ((RULE_FREESTYLE, "freestyle"), (RULE_STANDARD, "standard"), (RULE_RENJU, "renju")):
        print(f"[multi_opengen] Generating balanced 4-ply and 6-ply openings for rule={rule_str}...", flush=True)
        raw4 = run_rapfi_opengen(rapfi_bin, rule_str=rule_str, num=700, plies=4, bal1=800, bal2=1600, window=55, threads=8)
        raw6 = run_rapfi_opengen(rapfi_bin, rule_str=rule_str, num=700, plies=6, bal1=800, bal2=1600, window=55, threads=8)

        seen: set[tuple[int, int, int]] = set()
        u4: list[dict] = []
        for ln in raw4:
            mvs = parse_rapfi_line(ln)
            if len(mvs) != 4:
                continue
            k = canonical_d4_key_for_moves(rule_id, mvs, sym)
            if k is None or k in seen:
                continue
            seen.add(k)
            u4.append({"rule": rule_id, "rule_name": rule_str, "moves": mvs, "plies": 4, "source": "rapfi_opengen", "_key": k})

        u6: list[dict] = []
        for ln in raw6:
            mvs = parse_rapfi_line(ln)
            if len(mvs) != 6:
                continue
            k = canonical_d4_key_for_moves(rule_id, mvs, sym)
            if k is None or k in seen:
                continue
            seen.add(k)
            u6.append({"rule": rule_id, "rule_name": rule_str, "moves": mvs, "plies": 6, "source": "rapfi_opengen", "_key": k})

        print(f"[multi_opengen:{rule_str}] D4-unique 4ply={len(u4)} 6ply={len(u6)}", flush=True)
        assert len(u4) >= 350, f"Insufficient unique 4-ply for {rule_str}: {len(u4)}"
        assert len(u6) >= 300, f"Insufficient unique 6-ply for {rule_str}: {len(u6)}"

        u4 = [u4[int(i)] for i in rng.permutation(len(u4))]
        u6 = [u6[int(i)] for i in rng.permutation(len(u6))]

        eval_50 = u4[:50]
        eval_keys = {rec["_key"] for rec in eval_50}

        # Training balanced/pro slice for this rule: 300 (4p) + 300 (6p) + 75 (RIF-26 + Taraguchi-4/5p) = 675
        bal_train = u4[50:350] + u6[:300]
        pro_train: list[dict] = []
        for mvs in rif_3ply:
            k = canonical_d4_key_for_moves(rule_id, mvs, sym)
            if k is not None and k not in eval_keys:
                seen.add(k)
                pro_train.append({"rule": rule_id, "rule_name": rule_str, "moves": mvs, "plies": len(mvs), "source": "rif26", "_key": k})
        for mvs in build_taraguchi_like_openings(rule_id, 60, seed=1000 + rule_id):
            if len(pro_train) >= 75:
                break
            k = canonical_d4_key_for_moves(rule_id, mvs, sym)
            if k is not None and k not in eval_keys and k not in seen:
                seen.add(k)
                pro_train.append({"rule": rule_id, "rule_name": rule_str, "moves": mvs, "plies": len(mvs), "source": "taraguchi_box", "_key": k})
        # If extra needed to reach exact 675, top up from remaining u4/u6
        extra_pool = u4[350:] + u6[300:]
        non_empty_train = bal_train + pro_train
        for rec in extra_pool:
            if len(non_empty_train) >= 675:
                break
            non_empty_train.append(rec)
        non_empty_train = non_empty_train[:675]

        # Strict D4 disjointness check against eval_50
        train_keys_rule = {rec["_key"] for rec in non_empty_train}
        assert not (eval_keys & train_keys_rule), f"D4 collision between eval and train for {rule_str}"

        # 25% empty board (`225` rows) + 75% balanced/pro (`675` rows) = `900` rows per rule -> `2,700` total
        empty_rows = [{"rule": rule_id, "rule_name": rule_str, "moves": [], "plies": 0, "source": "empty"} for _ in range(225)]

        for rec in eval_50:
            rec.pop("_key", None)
        for rec in non_empty_train:
            rec.pop("_key", None)

        eval_fp = data_dir / f"gomoku15_eval_{rule_str}_50.json"
        eval_fp.write_text(json.dumps({"game": "gomoku15_multirule", "rule": rule_id, "rule_name": rule_str, "count": len(eval_50), "openings": eval_50}, indent=2), encoding="utf-8")
        print(f"[multi_opengen] SAVED {eval_fp} ({len(eval_50)})", flush=True)

        train_records.extend(empty_rows)
        train_records.extend(non_empty_train)

    perm = rng.permutation(len(train_records))
    train_records = [train_records[int(i)] for i in perm]
    train_fp = data_dir / "gomoku15_multirule_train.json"
    train_fp.write_text(
        json.dumps(
            {
                "game": "gomoku15_multirule",
                "count": len(train_records),
                "rule_counts": {RULE_NAMES[r]: sum(1 for x in train_records if x["rule"] == r) for r in (0, 1, 2)},
                "empty_count": sum(1 for x in train_records if x["plies"] == 0),
                "openings": train_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[multi_opengen] SAVED {train_fp} ({len(train_records)} total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
