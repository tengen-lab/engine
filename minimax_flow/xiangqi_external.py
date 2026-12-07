"""External Chinese Xiangqi engine harness (Pikafish UCI protocol with deadline I/O)."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import select
import subprocess
import tempfile
from time import monotonic

import minimax_flow.games  # noqa: F401
from minimax_flow.idea30_kit import paired_stats_full
from minimax_flow.xiangqi import XiangqiGame

_RE_SCORE_CP = re.compile(r"\bscore\s+cp\s+(-?\d+)")
_RE_SCORE_MATE = re.compile(r"\bscore\s+mate\s+(-?\d+)")


class PikafishUCIPlayer:
    """Managed persistent Pikafish UCI process."""

    def __init__(
        self,
        *,
        binary_path: str | Path,
        work_dir: str | Path | None = None,
        nodes: int = 500,
        threads: int = 1,
        hash_mb: int = 32,
        eval_file: str | Path | None = None,
        cmd_timeout: float = 30.0,
    ) -> None:
        self.binary_path = str(Path(binary_path).resolve())
        bin_dir = Path(self.binary_path).parent
        self.work_dir = str(Path(work_dir).resolve() if work_dir is not None else bin_dir)
        self.nodes = int(nodes)
        self.threads = int(threads)
        self.hash_mb = int(hash_mb)
        self.cmd_timeout = float(cmd_timeout)

        if eval_file is None:
            cand = Path(self.work_dir) / "pikafish.nnue"
            if not cand.exists():
                cand = bin_dir / "pikafish.nnue"
            self.eval_file = str(cand) if cand.exists() else "pikafish.nnue"
        else:
            self.eval_file = str(eval_file)

        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_tmp = tempfile.NamedTemporaryFile(mode="a+", prefix="pikafish_err_", suffix=".log", delete=False)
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
            self._send("uci")
            self._read_until_prefix("uciok")
            self._send(f"setoption name Threads value {self.threads}")
            self._send(f"setoption name Hash value {self.hash_mb}")
            if self.eval_file:
                self._send(f"setoption name EvalFile value {self.eval_file}")
            self._send("isready")
            self._read_until_prefix("readyok")
        except BaseException:
            self.close()
            raise

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        if self.proc.poll() is not None:
            raise RuntimeError(f"Pikafish exited unexpectedly with code {self.proc.returncode}")
        self.proc.stdin.write((line.strip() + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _readline_timeout(self, deadline: float, cmd: str | None) -> str:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._rx_buf[: nl + 1]).decode("utf-8", errors="replace")
                del self._rx_buf[: nl + 1]
                return line
            rem = deadline - monotonic()
            if rem <= 0:
                self.proc.kill()
                raise TimeoutError(f"Pikafish timed out waiting for response to {cmd!r}")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                self.proc.kill()
                raise TimeoutError(f"Pikafish timed out waiting for response to {cmd!r}")
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._rx_buf:
                    line = bytes(self._rx_buf).decode("utf-8", errors="replace")
                    self._rx_buf.clear()
                    return line
                raise RuntimeError(f"Pikafish EOF while awaiting response to {cmd!r}")
            self._rx_buf.extend(chunk)

    def _read_until_prefix(self, prefix: str, *, cmd: str | None = None) -> list[str]:
        deadline = monotonic() + self.cmd_timeout
        lines: list[str] = []
        while True:
            s = self._readline_timeout(deadline, cmd or prefix).strip()
            if not s:
                continue
            lines.append(s)
            if s.startswith(prefix):
                return lines

    def new_game(self) -> None:
        try:
            self._stderr_tmp.seek(0)
            self._stderr_tmp.truncate(0)
        except OSError:
            pass
        self._send("ucinewgame")
        self._send("isready")
        self._read_until_prefix("readyok", cmd="isready")

    def search_position(
        self,
        *,
        moves_uci: list[str] | tuple[str, ...] = (),
        fen: str | None = None,
        nodes: int | None = None,
    ) -> tuple[str | None, int | None]:
        pos_cmd = f"position fen {fen}" if fen else "position startpos"
        if moves_uci:
            pos_cmd += " moves " + " ".join(moves_uci)
        n_nodes = self.nodes if nodes is None else int(nodes)
        self._send(pos_cmd)
        self._send(f"go nodes {n_nodes}")
        lines = self._read_until_prefix("bestmove", cmd=f"go nodes {n_nodes}")
        last_cp: int | None = None
        for ln in lines:
            if ln.startswith("info "):
                m_cp = _RE_SCORE_CP.search(ln)
                if m_cp:
                    last_cp = int(m_cp.group(1))
                else:
                    m_mate = _RE_SCORE_MATE.search(ln)
                    if m_mate:
                        mv = int(m_mate.group(1))
                        last_cp = (30000 - abs(mv)) if mv >= 0 else -(30000 - abs(mv))
        bm_toks = lines[-1].split()
        best = bm_toks[1] if len(bm_toks) >= 2 and bm_toks[1] != "(none)" else None
        return best, last_cp

    def perft(self, depth: int, *, fen: str | None = None, moves_uci: tuple[str, ...] = ()) -> int:
        pos_cmd = f"position fen {fen}" if fen else "position startpos"
        if moves_uci:
            pos_cmd += " moves " + " ".join(moves_uci)
        self._send(pos_cmd)
        self._send(f"go perft {int(depth)}")
        lines = self._read_until_prefix("Nodes searched:", cmd=f"go perft {int(depth)}")
        return int(lines[-1].split(":")[-1].strip())

    def close(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self._send("quit")
                    self.proc.wait(timeout=2.0)
                except Exception:
                    self.proc.kill()
                    try:
                        self.proc.wait(timeout=2.0)
                    except Exception:
                        pass
        finally:
            for stream in (
                (self.proc.stdin if self.proc is not None else None),
                (self.proc.stdout if self.proc is not None else None),
            ):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._stderr_tmp.close()
            except Exception:
                pass
            if self._stderr_path.exists():
                try:
                    self._stderr_path.unlink()
                except Exception:
                    pass

    def __enter__(self) -> PikafishUCIPlayer:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def play_paired_pikafish_openings(
    agent,
    player: PikafishUCIPlayer,
    game: XiangqiGame,
    openings_moves: list[list[str]],
    *,
    opening_seed: int = 2040,
    eval_max_moves: int = 0,
    games_out: list[dict] | None = None,
) -> dict:
    """Play each UCI opening twice (swapping Red vs Black) against Pikafish under official competition rules.

    `games_out` receives one record per game with the full move list from the start position
    (`moves` are mover-relative action ids, `moves_uci` absolute coordinates; `our_is_black` means first mover, i.e. Red).
    """
    del opening_seed, game
    if hasattr(agent, "reset_stats"):
        agent.reset_stats()
    if hasattr(agent, "_cache") and isinstance(agent._cache, dict):
        agent._cache.clear()
    eval_game = XiangqiGame(max_moves=int(eval_max_moves))
    has_agent_game_mm = hasattr(agent, "game") and hasattr(agent.game, "max_moves")
    orig_agent_mm = int(agent.game.max_moves) if has_agent_game_mm else None

    wins = 0
    draws = 0
    losses = 0
    pts_first = 0.0
    n_first = 0
    pts_second = 0.0
    n_second = 0
    pts_red = 0.0
    n_red = 0
    pts_black = 0.0
    n_black = 0
    lengths: list[int] = []
    opening_scores: list[float] = []

    try:
        if has_agent_game_mm:
            agent.game.max_moves = int(eval_max_moves)
        for op_uci in openings_moves:
            pair_pts = 0.0
            base_state = eval_game.initial_state()
            op_acts: list[int] = []
            for mv_str in op_uci:
                act = eval_game.uci_to_action(base_state, mv_str)
                op_acts.append(int(act))
                base_state = eval_game.step(base_state, act)
                if eval_game.terminal_value(base_state) is not None:
                    raise ValueError(f"Opening {op_uci!r} is already terminal")
            base_stm = int(eval_game.state_info(base_state)[0])  # 0=Red, 1=Black

            for side_idx in range(2):
                player.new_game()
                agent_is_first = (side_idx == 0)
                agent_is_red = (agent_is_first and base_stm == 0) or ((not agent_is_first) and base_stm == 1)
                st = base_state
                hist_uci = list(op_uci)
                hist_acts = list(op_acts)
                plies = 0
                turn_is_agent = agent_is_first

                while True:
                    tv = eval_game.terminal_value(st)
                    if tv is None and plies >= 20000:
                        raise RuntimeError("Exceeded 20000 plies without termination in paired Xiangqi match")
                    if tv is not None:
                        agent_score = (0.5 + 0.5 * float(tv)) if turn_is_agent else (0.5 - 0.5 * float(tv))
                        if agent_score > 0.75:
                            wins += 1
                        elif agent_score < 0.25:
                            losses += 1
                        else:
                            draws += 1
                        if agent_is_first:
                            pts_first += agent_score
                            n_first += 1
                        else:
                            pts_second += agent_score
                            n_second += 1
                        if agent_is_red:
                            pts_red += agent_score
                            n_red += 1
                        else:
                            pts_black += agent_score
                            n_black += 1
                        pair_pts += float(agent_score)
                        lengths.append(plies)
                        if games_out is not None:
                            games_out.append(
                                {
                                    "our_is_black": bool(agent_is_red),
                                    "our_res": float(2.0 * agent_score - 1.0),
                                    "moves": hist_acts,
                                    "moves_uci": hist_uci,
                                }
                            )
                        break

                    if turn_is_agent:
                        act = int(agent.select_action(st))
                        uci_mv = eval_game.action_to_uci(st, act)
                    else:
                        bm, _ = player.search_position(moves_uci=hist_uci)
                        if bm is None:
                            raise RuntimeError(f"Pikafish returned no move from moves={hist_uci}")
                        uci_mv = bm
                        act = eval_game.uci_to_action(st, uci_mv)

                    st = eval_game.step(st, act)
                    hist_uci.append(uci_mv)
                    hist_acts.append(int(act))
                    plies += 1
                    turn_is_agent = not turn_is_agent
            opening_scores.append(pair_pts / 2.0)
    finally:
        if has_agent_game_mm and orig_agent_mm is not None:
            agent.game.max_moves = orig_agent_mm
            if int(orig_agent_mm) != int(eval_max_moves) and hasattr(agent, "_cache") and isinstance(agent._cache, dict):
                agent._cache.clear()

    games = wins + draws + losses
    score = (wins + 0.5 * draws) / games if games > 0 else 0.0
    if games == 0:
        elo_diff = 0.0
    else:
        s_clamp = min(max(score, 1e-4), 1.0 - 1e-4)
        elo_diff = 400.0 * math.log10(s_clamp / (1.0 - s_clamp))
    p_stats = paired_stats_full(opening_scores)
    return {
        "games": int(games),
        "pairs": int(len(openings_moves)),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score": float(score),
        "score_first": float(pts_first / max(1, n_first)),
        "score_second": float(pts_second / max(1, n_second)),
        "score_red": float(pts_red / max(1, n_red)),
        "score_black": float(pts_black / max(1, n_black)),
        "elo_diff": float(elo_diff),
        "mean_plies": float(sum(lengths) / max(1, len(lengths))),
        "opening_scores": opening_scores,
        "paired_se": p_stats["paired_se"],
        "paired_lcb95": p_stats["paired_lcb95"],
        "paired_lcb95_normal": p_stats["paired_lcb95_normal"],
        "paired_lcb95_conservative": p_stats["paired_lcb95_conservative"],
    }
