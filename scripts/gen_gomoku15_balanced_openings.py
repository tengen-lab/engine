"""Generate D4-disjoint balanced 15x15 Freestyle Gomoku training & eval opening sets using Rapfi opengen."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.external_binaries import engine_binary
from minimax_flow.games import Gomoku15Game  # noqa: E402
from minimax_flow.symmetry import BoardSymmetry  # noqa: E402


_MOVE_RE = re.compile(r"([a-o])(\d+)")


def parse_rapfi_opening(line: str, game: Gomoku15Game, sym: BoardSymmetry) -> tuple[list[int], tuple[int, int], tuple[int, int]]:
    moves: list[int] = []
    st = game.initial_state()
    for ch, num_s in _MOVE_RE.findall(line.strip().lower()):
        col = ord(ch) - ord("a")
        row = int(num_s) - 1
        if not (0 <= row < 15 and 0 <= col < 15):
            raise ValueError(f"Out of bounds move {ch}{num_s} in {line!r}")
        act = row * 15 + col
        if act in moves:
            raise ValueError(f"Duplicate move {act} in {line!r}")
        if game.terminal_value(st) is not None:
            raise ValueError(f"Terminal state reached before end of opening {line!r}")
        st = game.step(st, act)
        moves.append(act)
    if not moves or game.terminal_value(st) is not None:
        raise ValueError(f"Invalid/terminal opening {line!r}")

    # Canonical D4 key of unordered color sets so all 8 symmetries collapse identically
    me, opp = st
    best: tuple[int, int] | None = None
    for g in range(sym.n_elems):
        g_me = 0
        g_opp = 0
        m = me
        while m:
            b = m & -m
            sq = b.bit_length() - 1
            nsq = int(sym.cell_forward[g, sq])
            g_me |= 1 << nsq
            m ^= b
        o = opp
        while o:
            b = o & -o
            sq = b.bit_length() - 1
            nsq = int(sym.cell_forward[g, sq])
            g_opp |= 1 << nsq
            o ^= b
        cand = (g_me, g_opp)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return moves, st, best


def run_rapfi_opengen(rapfi_bin: Path, *, num: int, plies: int, bal1: int, bal2: int, window: int, threads: int) -> list[str]:
    with tempfile.NamedTemporaryFile(mode="r+", prefix=f"opengen_{plies}p_", suffix=".txt") as tf:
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
            "-r", "freestyle",
            "-t", str(threads),
            "-q",
        ]
        subprocess.run(cmd, cwd=str(rapfi_bin.parent), check=True)
        lines = [ln.strip() for ln in Path(tf.name).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines


def main() -> int:
    rapfi_bin = engine_binary("rapfi")
    data_dir = REPO / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    game = Gomoku15Game()
    sym = BoardSymmetry(15, 15, 225, group="d4", action_mode="place")

    print("[opengen] Generating balanced 4-ply and 6-ply Freestyle 15x15 openings...", flush=True)
    raw_4p = run_rapfi_opengen(rapfi_bin, num=1600, plies=4, bal1=1500, bal2=3000, window=45, threads=8)
    raw_6p = run_rapfi_opengen(rapfi_bin, num=1600, plies=6, bal1=1500, bal2=3000, window=45, threads=8)

    seen_keys: set[tuple[int, int]] = set()
    uniq_4p: list[dict] = []
    for ln in raw_4p:
        try:
            moves, (me, opp), key = parse_rapfi_opening(ln, game, sym)
        except ValueError:
            continue
        if len(moves) != 4 or key in seen_keys:
            continue
        seen_keys.add(key)
        uniq_4p.append({"moves": moves, "plies": 4, "me": str(me), "opp": str(opp), "raw": ln, "d4_key": [str(key[0]), str(key[1])]})

    uniq_6p: list[dict] = []
    for ln in raw_6p:
        try:
            moves, (me, opp), key = parse_rapfi_opening(ln, game, sym)
        except ValueError:
            continue
        if len(moves) != 6 or key in seen_keys:
            continue
        seen_keys.add(key)
        uniq_6p.append({"moves": moves, "plies": 6, "me": str(me), "opp": str(opp), "raw": ln, "d4_key": [str(key[0]), str(key[1])]})

    print(f"[opengen] D4-unique counts: 4ply={len(uniq_4p)}, 6ply={len(uniq_6p)}", flush=True)
    assert len(uniq_4p) >= 1124, f"Need >=1124 unique 4-ply openings, got {len(uniq_4p)}"
    assert len(uniq_6p) >= 1024, f"Need >=1024 unique 6-ply openings, got {len(uniq_6p)}"

    rng = np.random.default_rng(20261202)
    perm4 = rng.permutation(len(uniq_4p))
    uniq_4p = [uniq_4p[int(i)] for i in perm4]
    perm6 = rng.permutation(len(uniq_6p))
    uniq_6p = [uniq_6p[int(i)] for i in perm6]

    eval_100 = uniq_4p[:100]
    train_2048 = uniq_4p[100:1124] + uniq_6p[:1024]
    train_perm = rng.permutation(len(train_2048))
    train_2048 = [train_2048[int(i)] for i in train_perm]

    eval_keys = {(x["d4_key"][0], x["d4_key"][1]) for x in eval_100}
    train_keys = {(x["d4_key"][0], x["d4_key"][1]) for x in train_2048}
    assert not (eval_keys & train_keys), "D4 collision between eval_100 and train_2048!"

    # Strip d4_key strings to keep files compact while keeping exact (me, opp, moves, plies)
    for rec in eval_100 + train_2048:
        rec.pop("d4_key", None)

    eval_fp = data_dir / "gomoku15_freestyle_balanced_eval_100.json"
    train_fp = data_dir / "gomoku15_freestyle_balanced_train_2048.json"
    eval_fp.write_text(json.dumps({"game": "gomoku15", "rule": "freestyle", "count": len(eval_100), "openings": eval_100}, indent=2), encoding="utf-8")
    train_fp.write_text(json.dumps({"game": "gomoku15", "rule": "freestyle", "count": len(train_2048), "openings": train_2048}, indent=2), encoding="utf-8")
    print(f"[opengen] SAVED {eval_fp} ({len(eval_100)}) and {train_fp} ({len(train_2048)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
