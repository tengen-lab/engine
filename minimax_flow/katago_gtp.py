"""Real KataGo GTP client and color-balanced Go9 match evaluator."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import select
import subprocess
import tempfile
from time import monotonic

from minimax_flow.go9 import Go9Game


def load_tengen_ld_library_path(env_sh: str | Path | None = None) -> str | None:
    """Parse LD_LIBRARY_PATH exported in ~/tengen/env.sh without touching or importing shell state."""
    path = Path(env_sh) if env_sh is not None else (Path.home() / "tengen" / "env.sh")
    if not path.exists():
        return os.environ.get("LD_LIBRARY_PATH")
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"export\s+LD_LIBRARY_PATH=([^\n]+)", text)
    if not m:
        return os.environ.get("LD_LIBRARY_PATH")
    val = m.group(1).strip().strip('"').strip("'")
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    val = val.replace("$LD_LIBRARY_PATH", cur)
    return val.strip(":") or None


class KataGoGTPPlayer:
    """Managed persistent KataGo GTP engine process for exact Tromp-Taylor 9x9 matches."""

    def __init__(
        self,
        *,
        katago_bin: str | Path,
        model_path: str | Path,
        visits: int = 1,
        gpu_id: int | str = 0,
        work_dir: str | Path | None = None,
        early_temp: float = 0.60,
        late_temp: float = 0.20,
        komi: float = 7.0,
        nn_randomize: bool = True,
        env_sh: str | Path | None = None,
    ) -> None:
        self.katago_bin = str(katago_bin)
        self.model_path = str(model_path)
        self.visits = int(visits)
        self.gpu_id = gpu_id
        self.komi = float(komi)
        self.nn_randomize = bool(nn_randomize)
        self._tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
        self.work_dir = Path(work_dir) if work_dir is not None else Path(self._tmp_ctx.name)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        cfg_path = self.work_dir / "gtp.cfg"
        cfg_text = "\n".join([
            f"logDir = {self.work_dir / 'gtp_logs'}",
            "logAllGTPCommunication = false",
            "logToStderr = false",
            "logSearchInfo = false",
            "logSearchInfoForChosenMove = false",
            "rules = tromp-taylor",
            "allowResignation = false",
            "resignThreshold = -0.99",
            "resignConsecTurns = 10",
            "ponderingEnabled = false",
            "maxTimePondering = 1.0",
            "lagBuffer = 0.0",
            "numSearchThreads = 1",
            "searchFactorAfterOnePass = 1.0",
            "searchFactorAfterTwoPass = 1.0",
            "searchFactorWhenWinning = 1.0",
            "searchFactorWhenWinningThreshold = 0.99",
            f"maxVisits = {self.visits}",
            f"chosenMoveTemperatureEarly = {early_temp}",
            f"chosenMoveTemperature = {late_temp}",
            f"nnRandomize = {'true' if self.nn_randomize else 'false'}",
            "nnMaxBatchSize = 16",
            "nnCacheSizePowerOfTwo = 18",
        ]) + "\n"
        cfg_path.write_text(cfg_text, encoding="utf-8")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        ld_path = load_tengen_ld_library_path(env_sh)
        if ld_path:
            env["LD_LIBRARY_PATH"] = ld_path

        self._stderr_file = open(self.work_dir / "katago_gtp_stderr.log", "w", encoding="utf-8")
        self._rx_buf = bytearray()
        self.proc = subprocess.Popen(
            [self.katago_bin, "gtp", "-model", self.model_path, "-config", str(cfg_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            bufsize=0,
            env=env,
        )
        # Verify readiness immediately via `name`
        self._cmd("name")

    def _readline_timeout(self, deadline: float, line_cmd: str) -> str:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                res = bytes(self._rx_buf[:nl + 1]).decode("utf-8", errors="replace")
                del self._rx_buf[:nl + 1]
                return res
            rem = deadline - monotonic()
            if rem <= 0:
                self.proc.kill()
                raise TimeoutError(f"KataGo timed out awaiting response to {line_cmd!r}")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                self.proc.kill()
                raise TimeoutError(f"KataGo timed out awaiting response to {line_cmd!r}")
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._rx_buf:
                    res = bytes(self._rx_buf).decode("utf-8", errors="replace")
                    self._rx_buf.clear()
                    return res
                return ""
            self._rx_buf.extend(chunk)

    def _cmd(self, line: str, timeout: float = 60.0) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            raise RuntimeError(f"KataGo exited unexpectedly with code {self.proc.returncode}")
        self.proc.stdin.write((line.strip() + "\n").encode("utf-8"))
        self.proc.stdin.flush()

        deadline = monotonic() + timeout
        chunks: list[str] = []
        while True:
            raw = self._readline_timeout(deadline, line)
            if raw == "":
                raise RuntimeError(f"KataGo EOF while awaiting response to {line!r}")
            stripped = raw.rstrip("\r\n")
            if stripped == "":
                if chunks:
                    break
                continue
            chunks.append(stripped)

        full = "\n".join(chunks)
        if full.startswith("="):
            return full[1:].strip()
        raise RuntimeError(f"KataGo GTP error for {line!r}: {full}")

    def new_game(self) -> None:
        self._cmd("boardsize 9")
        self._cmd("clear_board")
        self._cmd(f"komi {self.komi:g}")
        self._cmd("kata-set-rules tromp-taylor")

    def play(self, color: str, gtp_move: str) -> None:
        self._cmd(f"play {color} {gtp_move}")

    def genmove(self, color: str) -> str:
        return self._cmd(f"genmove {color}")

    def final_score(self) -> str:
        return self._cmd("final_score")

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self._cmd("quit", timeout=5.0)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._stderr_file.close()
            except Exception:
                pass
            if self._tmp_ctx is not None:
                self._tmp_ctx.cleanup()

    def __enter__(self) -> "KataGoGTPPlayer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _parse_gtp_score_sign(score_str: str) -> int:
    s = score_str.strip().upper()
    if s in ("0", "0.0", "DRAW", "JIGO"):
        return 0
    if s.startswith("B+"):
        val_s = s[2:]
        try:
            return 1 if float(val_s) > 0 else (-1 if float(val_s) < 0 else 0)
        except ValueError:
            return 1
    if s.startswith("W+"):
        val_s = s[2:]
        try:
            return -1 if float(val_s) > 0 else (1 if float(val_s) < 0 else 0)
        except ValueError:
            return -1
    raise ValueError(f"Unrecognized GTP final_score string: {score_str!r}")


def _parse_gtp_score_value(score_str: str) -> float:
    s = score_str.strip().upper()
    if s in ("0", "0.0", "DRAW", "JIGO"):
        return 0.0
    if s.startswith("B+"):
        try:
            return float(s[2:])
        except ValueError:
            return 1.0
    if s.startswith("W+"):
        try:
            return -float(s[2:])
        except ValueError:
            return -1.0
    raise ValueError(f"Unrecognized GTP final_score string: {score_str!r}")


def _strip_dead_stones(game_eval: Go9Game, state, dead_str: str):
    me, opp, is_black, consec_passes, ply, history = state
    dead_bits = 0
    for tok in dead_str.split():
        act = game_eval.gtp_to_action(tok)
        if act < 81:
            dead_bits |= 1 << act
    return (me & ~dead_bits, opp & ~dead_bits, is_black, consec_passes, ply, history)


def play_vs_katago(
    game_eval: Go9Game,
    our_agent,
    katago_player: KataGoGTPPlayer,
    n_games: int,
    *,
    verify_score: bool = True,
    openings_moves: list[list[int]] | None = None,
) -> dict:
    """Play alternating-color or paired-opening Go9 games against `katago_player` with per-game score logs."""
    wins = 0
    draws = 0
    losses = 0
    total_plies = 0
    verified_games = 0
    capped_games = 0
    score_mismatches = 0
    dead_stone_diffs = 0
    fingerprints: set[str] = set()
    per_game: list[dict] = []
    opening_scores: list[float] = []

    schedule: list[tuple[int, bool, list[int]]] = []
    if openings_moves is not None:
        for op_idx, op_mvs in enumerate(openings_moves):
            schedule.append((op_idx, True, list(op_mvs)))
            schedule.append((op_idx, False, list(op_mvs)))
    else:
        for g_idx in range(n_games):
            schedule.append((g_idx // 2, (g_idx % 2) == 0, []))

    pair_accum: dict[int, list[float]] = {}
    for g_idx, (op_id, our_is_black, op_mvs) in enumerate(schedule):
        katago_player.new_game()
        state = game_eval.initial_state()
        moves_seq: list[str] = []
        for mv in op_mvs:
            is_black = state[2] == 1
            color = "B" if is_black else "W"
            act_mv = int(mv)
            if act_mv not in game_eval.legal_actions(state):
                raise RuntimeError(f"Opening {op_id} has illegal move {act_mv} at ply {state[4]}")
            gtp_mv = game_eval.action_to_gtp(act_mv)
            katago_player.play(color, gtp_mv)
            moves_seq.append(f"{color}:{gtp_mv}")
            state = game_eval.step(state, act_mv)

        while True:
            term = game_eval.terminal_value(state)
            if term is not None:
                break
            is_black = state[2] == 1
            color = "B" if is_black else "W"
            if is_black == our_is_black:
                act = int(our_agent.select_action(state))
                gtp_mv = game_eval.action_to_gtp(act)
                katago_player.play(color, gtp_mv)
            else:
                gtp_mv = katago_player.genmove(color)
                if gtp_mv.strip().lower() == "resign":
                    state = None  # marker
                    moves_seq.append(f"{color}:resign")
                    break
                act = game_eval.gtp_to_action(gtp_mv)
                if act not in game_eval.legal_actions(state):
                    raise RuntimeError(
                        f"KataGo returned illegal move {gtp_mv!r} (act={act}) at ply {state[4]}"
                    )
            moves_seq.append(f"{color}:{gtp_mv}")
            state = game_eval.step(state, act)

        py_margin: float | None = None
        kg_score_str: str | None = None
        kg_margin: float | None = None
        dead_str = ""
        dead_explained = False
        capped = False
        if state is None:
            our_res = 1.0
        else:
            diff_b = game_eval.tromp_taylor_score(state)
            py_margin = float(diff_b)
            our_res = (1.0 if diff_b > 0 else (-1.0 if diff_b < 0 else 0.0)) if our_is_black else (
                -1.0 if diff_b > 0 else (1.0 if diff_b < 0 else 0.0)
            )
            if state[3] >= 2:  # ended cleanly via consecutive passes
                if verify_score:
                    verified_games += 1
                    kg_score_str = katago_player.final_score()
                    kg_sign = _parse_gtp_score_sign(kg_score_str)
                    kg_margin = _parse_gtp_score_value(kg_score_str)
                    py_sign = 1 if diff_b > 0 else (-1 if diff_b < 0 else 0)
                    if kg_sign != py_sign:
                        dead_str = katago_player._cmd("final_status_list dead").strip()
                        if dead_str:
                            clean_state = _strip_dead_stones(game_eval, state, dead_str)
                            clean_diff = game_eval.tromp_taylor_score(clean_state)
                            clean_sign = 1 if clean_diff > 0 else (-1 if clean_diff < 0 else 0)
                            if clean_sign == kg_sign and abs(clean_diff - kg_margin) <= 1e-6:
                                dead_stone_diffs += 1
                                dead_explained = True
                            else:
                                score_mismatches += 1
                        else:
                            score_mismatches += 1
            else:
                capped_games += 1
                capped = True

        if our_res > 0.5:
            wins += 1
            sc_g = 1.0
        elif our_res < -0.5:
            losses += 1
            sc_g = 0.0
        else:
            draws += 1
            sc_g = 0.5
        pair_accum.setdefault(op_id, []).append(sc_g)
        total_plies += len(moves_seq)
        fingerprints.add(hashlib.sha1(";".join(moves_seq).encode()).hexdigest()[:12])
        per_game.append({
            "game_idx": int(g_idx),
            "opening_id": int(op_id),
            "our_is_black": bool(our_is_black),
            "py_margin": py_margin,
            "kg_score_str": kg_score_str,
            "kg_margin": kg_margin,
            "dead_explained": bool(dead_explained), "dead": dead_str.split(),
            "capped": bool(capped),
            "plies": int(len(moves_seq)),
            "our_res": float(our_res),
            "moves": moves_seq,
        })

    if openings_moves is not None:
        opening_scores = [float(sum(pair_accum[i]) / len(pair_accum[i])) for i in sorted(pair_accum) if len(pair_accum[i]) == 2]
    n_total = len(schedule)
    score = (wins + 0.5 * draws) / max(1, n_total)
    return {
        "games": int(n_total),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score": float(score),
        "avg_plies": float(total_plies / max(1, n_total)),
        "distinct_games": int(len(fingerprints)),
        "verified_games": int(verified_games),
        "capped_games": int(capped_games),
        "score_mismatches": int(score_mismatches),
        "dead_stone_diffs": int(dead_stone_diffs),
        "opening_scores": opening_scores,
        "per_game": per_game,
    }
