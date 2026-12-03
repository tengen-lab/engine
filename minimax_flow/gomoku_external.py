"""External 15x15 Freestyle Gomoku anchor harness (Rapfi Gomocup protocol with deadline I/O)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import tempfile
from time import monotonic, perf_counter

import torch

from minimax_flow.games import GAMES
from minimax_flow.idea30_kit import paired_stats_full
from minimax_flow.pb_bvw import GumbelSearchAgent, PBSearchAgent
from minimax_flow.run_pbbvw import _load_model
from minimax_flow.run_stage0 import _device_label


class RapfiGomocupPlayer:
    """Managed persistent Rapfi process via standard Gomocup stdin/stdout protocol."""

    def __init__(
        self,
        *,
        binary_path: str | Path,
        work_dir: str | Path | None = None,
        max_node: int = 16,
        timeout_turn_ms: int = 5000,
        threads: int = 1,
        rule: int = 0,  # 0 = Freestyle Gomoku (5 or more wins)
        cmd_timeout: float = 30.0,
    ) -> None:
        self.binary_path = str(Path(binary_path).resolve())
        self.work_dir = str(Path(work_dir).resolve() if work_dir is not None else Path(self.binary_path).parent)
        self.max_node = int(max_node)
        self.timeout_turn_ms = int(timeout_turn_ms)
        self.threads = int(threads)
        self.rule = int(rule)
        self.cmd_timeout = float(cmd_timeout)

        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_tmp = tempfile.NamedTemporaryFile(mode="w+", prefix="rapfi_err_", suffix=".log", delete=False)
        self._stderr_path = Path(self._stderr_tmp.name)
        self._rx_buf = bytearray()
        try:
            self.proc = subprocess.Popen(
                [self.binary_path],
                cwd=self.work_dir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_tmp,
                bufsize=0,
            )
            ok = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="START 15")
            if not ok.upper().startswith("OK"):
                raise RuntimeError(f"Rapfi rejected START 15: {ok!r}")
            self._configure()
        except BaseException:
            self.close()
            raise

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        if self.proc.poll() is not None:
            raise RuntimeError(f"Rapfi exited unexpectedly with code {self.proc.returncode}")
        self.proc.stdin.write((line.strip() + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _readline_timeout(self, deadline: float, cmd: str | None) -> str:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._rx_buf[:nl + 1]).decode("utf-8", errors="replace")
                del self._rx_buf[:nl + 1]
                return line
            rem = deadline - monotonic()
            if rem <= 0:
                self.proc.kill()
                raise TimeoutError(f"Rapfi timed out waiting for response to {cmd!r}")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                self.proc.kill()
                raise TimeoutError(f"Rapfi timed out waiting for response to {cmd!r}")
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._rx_buf:
                    line = bytes(self._rx_buf).decode("utf-8", errors="replace")
                    self._rx_buf.clear()
                    return line
                raise RuntimeError(f"Rapfi EOF while awaiting response to {cmd!r}")
            self._rx_buf.extend(chunk)

    def _expect_line(self, *, prefix_filter: tuple[str, ...], timeout: float, send: str | None = None) -> str:
        if send is not None:
            self._send(send)
        deadline = monotonic() + timeout
        while True:
            raw = self._readline_timeout(deadline, send)
            s = raw.strip()
            if not s:
                continue
            up = s.upper()
            if any(up.startswith(p) for p in prefix_filter):
                continue
            if up.startswith("ERROR") or up.startswith("UNKNOWN"):
                raise RuntimeError(f"Rapfi protocol error on {send!r}: {s}")
            return s

    def _configure(self) -> None:
        self._send(f"INFO rule {self.rule}")
        self._send(f"INFO thread_num {self.threads}")
        self._send(f"INFO timeout_turn {self.timeout_turn_ms}")
        self._send("INFO timeout_match 0")
        if self.max_node > 0:
            self._send(f"INFO max_node {self.max_node}")

    def new_game(self) -> None:
        ok = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="RESTART")
        if not ok.upper().startswith("OK"):
            raise RuntimeError(f"Rapfi rejected RESTART: {ok!r}")
        self._configure()

    def _parse_coord(self, resp: str) -> int:
        parts = resp.strip().split(",")
        if len(parts) != 2:
            raise RuntimeError(f"Unrecognized Rapfi move response: {resp!r}")
        x, y = int(parts[0]), int(parts[1])
        if not (0 <= x < 15 and 0 <= y < 15):
            raise RuntimeError(f"Rapfi move out of bounds: {x},{y}")
        return y * 15 + x

    def begin(self) -> int:
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="BEGIN")
        return self._parse_coord(resp)

    def turn(self, opp_act: int) -> int:
        x, y = int(opp_act) % 15, int(opp_act) // 15
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send=f"TURN {x},{y}")
        return self._parse_coord(resp)

    def play_board_openings(self, moves: list[int]) -> int:
        """Send full alternating history `[m0, m1, ...]` where it is now Rapfi's turn; returns Rapfi's reply."""
        self._send("BOARD")
        # In Gomocup `BOARD`: 1 = engine's own stone (side to move at DONE!), 2 = opponent's stone.
        # Since players alternate starting with idx=0, whoever moved at `idx` matches Rapfi iff
        # `(len(moves) - idx) % 2 == 0`!
        n = len(moves)
        for idx, mv in enumerate(moves):
            x, y = int(mv) % 15, int(mv) // 15
            stone_code = 1 if ((n - idx) % 2 == 0) else 2
            self._send(f"{x},{y},{stone_code}")
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="DONE")
        return self._parse_coord(resp)

    def close(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self._send("END")
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
        finally:
            for stream in (
                (getattr(self.proc, "stdin", None) if self.proc is not None else None),
                (getattr(self.proc, "stdout", None) if self.proc is not None else None),
            ):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._stderr_tmp.close()
                self._stderr_path.unlink(missing_ok=True)
            except Exception:
                pass

    def __enter__(self) -> "RapfiGomocupPlayer":
        return self

    def yxshowforbid(self, black_sqs: list[int], white_sqs: list[int]) -> set[int]:
        """Query exact Rapfi forbidden points under current rule (must be Black's turn in YXBOARD)."""
        if self.rule != 4:
            raise ValueError(f"YXSHOWFORBID expects Rapfi rule=4 (Renju), got rule={self.rule}")
        self._send("YXBOARD")
        n_b, n_w = len(black_sqs), len(white_sqs)
        n_min = min(n_b, n_w)
        # First stone sets selfColor=BLACK when piece=1. Alternate B(1), W(2) cleanly.
        for i in range(n_min):
            bx, by = int(black_sqs[i]) % 15, int(black_sqs[i]) // 15
            wx, wy = int(white_sqs[i]) % 15, int(white_sqs[i]) // 15
            self._send(f"{bx},{by},1")
            self._send(f"{wx},{wy},2")
        for i in range(n_min, n_b):
            bx, by = int(black_sqs[i]) % 15, int(black_sqs[i]) // 15
            self._send(f"{bx},{by},1")
        if n_b > n_w and n_b > 0:
            # Put one harmless PASS via extra opponent if needed? No, Rapfi handles piece=1/2 directly,
            # though caller should ensure even ply so sideToMove() == BLACK!
            pass
        for i in range(n_min, n_w):
            wx, wy = int(white_sqs[i]) % 15, int(white_sqs[i]) // 15
            self._send(f"{wx},{wy},2")
        self._send("DONE")
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="YXSHOWFORBID")
        up = resp.strip().upper()
        if not up.startswith("FORBID"):
            raise RuntimeError(f"Unexpected YXSHOWFORBID response: {resp!r}")
        payload = resp.strip()[6:].strip()
        if payload.endswith("."):
            payload = payload[:-1]
        out: set[int] = set()
        if len(payload) % 4 != 0:
            raise RuntimeError(f"Malformed FORBID coordinate string: {resp!r}")
        for k in range(0, len(payload), 4):
            cx = int(payload[k : k + 2])
            cy = int(payload[k + 2 : k + 4])
            out.add(cy * 15 + cx)
        return out

    def swap2board(self, moves: list[int]) -> tuple[str, list[int]]:
        """Send Gomocup SWAP2BOARD with existing moves and return ('SWAP'|'MOVE'|'ADD2'|'OPEN3', coords)."""
        self._send("SWAP2BOARD")
        # First move in SWAP2BOARD is BLACK (piece=1), then alternating (2, 1, ...)
        for idx, mv in enumerate(moves):
            x, y = int(mv) % 15, int(mv) // 15
            piece = 1 if (idx % 2 == 0) else 2
            self._send(f"{x},{y},{piece}")
        resp = self._expect_line(prefix_filter=("MESSAGE", "DEBUG", "INFO"), timeout=self.cmd_timeout, send="DONE").strip()
        up = resp.upper()
        if up == "SWAP":
            return "SWAP", []
        parts = [p for p in resp.split() if p]
        coords = [self._parse_coord(p) for p in parts]
        if len(coords) == 3 and len(moves) == 0:
            return "OPEN3", coords
        if len(coords) == 2:
            return "ADD2", coords
        return "MOVE", coords

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def play_paired_rapfi_multirule(
    our_agent,
    rapfi: RapfiGomocupPlayer,
    *,
    rule: int,
    openings_moves: list[list[int]],
    games_out: list[dict] | None = None,
) -> dict:
    """Color-balanced multi-rule (Freestyle=0 / Standard=1 / Renju=2) match against Rapfi.

    `games_out` receives one record per game with the full action list from the empty board.
    """
    from minimax_flow.gomoku_multirule import Gomoku15MultiRuleGame

    expected_rapfi_rule = {0: 0, 1: 1, 2: 4}[int(rule)]
    if rapfi.rule != expected_rapfi_rule:
        raise ValueError(f"Rapfi rule={rapfi.rule} does not match gomoku rule={rule} (expected {expected_rapfi_rule})")
    game = Gomoku15MultiRuleGame()
    if hasattr(our_agent, "reset_stats"):
        our_agent.reset_stats()
    if hasattr(our_agent, "_cache") and isinstance(our_agent._cache, dict):
        our_agent._cache.clear()
    wins = draws = losses = total_plies = 0
    fingerprints: set[str] = set()
    opening_scores: list[float] = []

    for op_moves in openings_moves:
        pair_pts = 0.0
        s0 = game.state_from_moves(rule, op_moves)
        if game.terminal_value(s0) is not None:
            raise ValueError(f"Terminated opening position not allowed in paired match (rule={rule}, moves={op_moves})")
        for our_first in (True, False):
            rapfi.new_game()
            state = s0
            hist = [int(m) for m in op_moves]
            seq = [str(m) for m in hist]
            our_turn = our_first
            board_sent = False
            pending_mv: int | None = None
            if not our_turn:
                pending_mv = rapfi.play_board_openings(hist) if hist else rapfi.begin()
                board_sent = True
            while True:
                term = game.terminal_value(state)
                if term is not None:
                    our_res = float(term) if our_turn else -float(term)
                    break
                legal = set(game.legal_actions(state))
                if our_turn:
                    act = int(our_agent.select_action(state))
                    if act not in legal:
                        raise RuntimeError(f"Our agent returned illegal rule={rule} move {act}")
                    state = game.step(state, act)
                    hist.append(act)
                    seq.append(f"U:{act}")
                    our_turn = False
                    if game.terminal_value(state) is None:
                        if not board_sent:
                            pending_mv = rapfi.play_board_openings(hist)
                            board_sent = True
                        else:
                            pending_mv = rapfi.turn(act)
                else:
                    assert pending_mv is not None
                    act = int(pending_mv)
                    pending_mv = None
                    if act not in legal:
                        raise RuntimeError(f"Rapfi returned illegal rule={rule} move {act} at hist={hist}")
                    state = game.step(state, act)
                    hist.append(act)
                    seq.append(f"R:{act}")
                    our_turn = True
            if our_res > 0.5:
                wins += 1
                pair_pts += 1.0
            elif our_res < -0.5:
                losses += 1
            else:
                draws += 1
                pair_pts += 0.5
            total_plies += len(seq)
            fingerprints.add(hashlib.sha1(";".join(seq).encode()).hexdigest()[:12])
            if games_out is not None:
                # Black moves on even plies, so an even-length opening leaves Black to move.
                games_out.append(
                    {
                        "our_is_black": bool(our_first == (len(op_moves) % 2 == 0)),
                        "our_res": float(our_res),
                        "moves": list(hist),
                    }
                )
        opening_scores.append(pair_pts / 2.0)

    played = wins + draws + losses
    if played == 0:
        sc = 0.0
        elo = 0.0
    else:
        sc = (wins + 0.5 * draws) / played
        elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else max(-400.0, min(400.0, 400.0 * math.log10(sc / (1.0 - sc)))))
    p_stats = paired_stats_full(opening_scores)
    return {
        "rule": int(rule),
        "games": int(played),
        "pairs": int(len(openings_moves)),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score": float(sc),
        "elo_diff": float(elo),
        "avg_plies": float(total_plies / max(1, played)),
        "distinct_games": int(len(fingerprints)),
        "opening_scores": opening_scores,
        "paired_se": p_stats["paired_se"],
        "paired_lcb95": p_stats["paired_lcb95"],
        "paired_lcb95_normal": p_stats["paired_lcb95_normal"],
        "paired_lcb95_conservative": p_stats["paired_lcb95_conservative"],
    }


def play_vs_rapfi(
    our_agent,
    rapfi: RapfiGomocupPlayer,
    n_games: int,
    *,
    opening_plies: int = 2,
    seed: int = 2026,
) -> dict:
    """Play color-balanced 15x15 Freestyle Gomoku games against Rapfi with randomized diverse legal openings."""
    import numpy as np

    game = GAMES["gomoku15"]
    rng = np.random.default_rng(seed)
    n_pairs = max(1, (n_games + 1) // 2)
    wins = 0
    draws = 0
    losses = 0
    total_plies = 0
    fingerprints: set[str] = set()

    for p_idx in range(n_pairs):
        # Build symmetric random legal opening near center (radius 3) so all games stay distinct
        s0 = game.initial_state()
        op_moves: list[int] = []
        for _ in range(opening_plies):
            legal = set(game.legal_actions(s0))
            cands = [r * 15 + c for r in range(4, 11) for c in range(4, 11) if (r * 15 + c) in legal]
            mv = int(rng.choice(cands if cands else list(legal)))
            op_moves.append(mv)
            s0 = game.step(s0, mv)

        for our_first_in_open in (True, False):
            if wins + draws + losses >= n_games:
                break
            rapfi.new_game()
            state = s0
            hist = list(op_moves)
            seq = [str(m) for m in op_moves]
            our_turn = our_first_in_open
            board_sent = False
            pending_rapfi_mv: int | None = None

            if not our_turn:
                pending_rapfi_mv = rapfi.play_board_openings(hist) if hist else rapfi.begin()
                board_sent = True

            while True:
                term = game.terminal_value(state)
                if term is not None:
                    our_res = float(term) if our_turn else -float(term)
                    break
                legal = set(game.legal_actions(state))
                if our_turn:
                    act = int(our_agent.select_action(state))
                    if act not in legal:
                        raise RuntimeError(f"Our agent returned illegal Gomoku15 move {act}")
                    state = game.step(state, act)
                    hist.append(act)
                    seq.append(f"U:{act}")
                    our_turn = False
                    if game.terminal_value(state) is None:
                        if not board_sent:
                            pending_rapfi_mv = rapfi.play_board_openings(hist)
                            board_sent = True
                        else:
                            pending_rapfi_mv = rapfi.turn(act)
                else:
                    assert pending_rapfi_mv is not None
                    act = int(pending_rapfi_mv)
                    pending_rapfi_mv = None
                    if act not in legal:
                        raise RuntimeError(f"Rapfi returned illegal Gomoku15 move {act}")
                    state = game.step(state, act)
                    hist.append(act)
                    seq.append(f"R:{act}")
                    our_turn = True

            if our_res > 0.5:
                wins += 1
            elif our_res < -0.5:
                losses += 1
            else:
                draws += 1
            total_plies += len(seq)
            fingerprints.add(hashlib.sha1(";".join(seq).encode()).hexdigest()[:12])

    played = wins + draws + losses
    sc = (wins + 0.5 * draws) / max(1, played)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else max(-400.0, min(400.0, 400.0 * math.log10(sc / (1.0 - sc)))))
    return {
        "games": int(played),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score": float(sc),
        "elo_diff": float(elo),
        "avg_plies": float(total_plies / max(1, played)),
        "distinct_games": int(len(fingerprints)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rapfi-bin", type=Path, required=True)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--arm", default="pb_bvw")
    ap.add_argument("--arch", default="auto", choices=["auto", "transformer", "hybrid"])
    ap.add_argument("--value-bins", type=int, default=-1)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--nodes", default="1,16,100")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--our-evals", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-file", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    game = GAMES["gomoku15"]
    ckpt = args.save_dir / f"gomoku15_{args.arm}.pt"
    meta_fp = args.save_dir / f"gomoku15_{args.arm}_meta.json"
    meta = json.loads(meta_fp.read_text(encoding="utf-8")) if meta_fp.exists() else {}
    is_hl_arm = ("hl" in args.arm) or (args.arm == "pb_gumbel_dag") or ("dag" in args.arm)
    arch = meta.get("arch", "hybrid" if is_hl_arm else "transformer") if args.arch == "auto" else args.arch
    value_bins = int(meta.get("value_bins", 31 if is_hl_arm else 0)) if args.value_bins < 0 else args.value_bins
    enable_work = bool(meta.get("enable_work_head", meta.get("use_ews_flow", args.arm in ("pb_bvw", "pb_gumbel_dag") or "ews" in args.arm)))
    detach_wh = bool(meta.get("detach_work_head", not enable_work))
    use_dag = bool(meta.get("use_dag", args.arm == "pb_gumbel_dag" or "_dag" in args.arm))
    m = _load_model(
        game, ckpt, args.d_model, args.depth, enable_work, dev,
        arch=arch, value_bins=value_bins, detach_work_head=detach_wh,
        pass_token_mode=str(meta.get("pass_token_mode", "legacy")),
        enable_aux_heads=bool(meta.get("enable_aux_heads", False)),
        score_bins=int(meta.get("score_bins", 21)),
        cond_mode=str(meta.get("cond_mode", "none")),
        cond_start_layer=int(meta.get("cond_start_layer", 0)),
        n_experts=int(meta.get("n_experts", 4)),
        lora_rank=int(meta.get("lora_rank", 8)),
        n_buckets=int(meta.get("n_buckets", 8)),
    )
    if args.arm == "pb_bvw":
        agent = PBSearchAgent(game, m, dev, budget_evals=args.our_evals)
    else:
        agent = GumbelSearchAgent(
            game, m, dev, budget_evals=args.our_evals,
            use_proof_bounds=bool(meta.get("use_proof_bounds", args.arm.startswith("pb_gumbel"))),
            use_dag=use_dag,
        )

    node_list = [int(x.strip()) for x in args.nodes.split(",") if x.strip()]
    rows = []
    t0 = perf_counter()
    for max_n in node_list:
        agent._cache.clear()
        with RapfiGomocupPlayer(binary_path=args.rapfi_bin, max_node=max_n) as rp:
            res = play_vs_rapfi(agent, rp, args.games)
            rows.append({"arm": args.arm, "our_evals": args.our_evals, "rapfi_max_node": max_n, **res})
            print(
                f"[eval_rapfi] {args.arm}(M={args.our_evals}) vs Rapfi(nodes={max_n}): "
                f"{res['score']*100:.1f}% (W{res['wins']}-D{res['draws']}-L{res['losses']}, Elo {res['elo_diff']:+.1f}, plies={res['avg_plies']:.1f})",
                flush=True,
            )

    if args.out_file is not None:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(
            json.dumps({"device": _device_label(dev), "seconds": perf_counter() - t0, "rows": rows}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
