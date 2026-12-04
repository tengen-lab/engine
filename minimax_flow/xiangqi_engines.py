"""Third-party Xiangqi engines (UCI and UCCI) behind one move interface, refereed by `XiangqiGame`."""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_external import PikafishUCIPlayer

START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
_MOVE = re.compile(r"([a-i])(\d{1,2})([a-i])(\d{1,2})")


def shift_ranks(move: str, delta: int) -> str:
    """Translate between rank numbering 0-9 (UCCI, Pikafish) and 1-10 (Fairy-Stockfish)."""
    match = _MOVE.fullmatch(move)
    if match is None:
        raise ValueError(f"Malformed Xiangqi move {move!r}")
    a, b, c, d = match.groups()
    return f"{a}{int(b) + delta}{c}{int(d) + delta}"


def board_fen(moves: list[str]) -> str:
    """FEN after `moves` from the start position, with the counters reset."""
    rows = [list(re.sub(r"\d", lambda m: "." * int(m[0]), row)) for row in START_FEN.split()[0].split("/")]
    for x0, y0, x1, y1 in moves:
        source, target = (9 - int(y0), ord(x0) - ord("a")), (9 - int(y1), ord(x1) - ord("a"))
        rows[target[0]][target[1]], rows[source[0]][source[1]] = rows[source[0]][source[1]], "."
    board = "/".join(re.sub(r"\.+", lambda m: str(len(m[0])), "".join(row)) for row in rows)
    return f"{board} {'wb'[len(moves) % 2]} - - 0 1"


@dataclass(frozen=True)
class EngineSpec:
    """How to start one engine and how much it may search per move."""

    command: list[str]
    limit: str  # arguments of `go`: "nodes 1000" or "depth 5"
    protocol: str = "uci"
    options: dict[str, str] = field(default_factory=dict)
    first_rank: int = 0
    cwd: str | None = None


class EnginePlayer(PikafishUCIPlayer):
    """One engine process that searches a fixed amount per move."""

    def __init__(self, spec: EngineSpec, *, cmd_timeout: float = 120.0) -> None:
        if spec.protocol not in ("uci", "ucci"):
            raise ValueError(f"Unsupported protocol {spec.protocol!r}")
        self.spec = spec
        self.cmd_timeout = float(cmd_timeout)
        self.proc = None
        self._rx_buf = bytearray()
        self._stderr_tmp = tempfile.NamedTemporaryFile(mode="w+", prefix="xq_engine_", suffix=".log", delete=False)
        self._stderr_path = Path(self._stderr_tmp.name)
        try:
            self.proc = subprocess.Popen(
                spec.command, cwd=spec.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._stderr_tmp, bufsize=0,
            )
            self._send(spec.protocol)
            self._read_until_prefix(f"{spec.protocol}ok")
            for name, value in spec.options.items():
                self._send(f"setoption name {name} value {value}" if spec.protocol == "uci" else f"setoption {name} {value}")
            self._send("isready")
            self._read_until_prefix("readyok")
        except BaseException:
            self.close()
            raise

    def new_game(self) -> None:
        self._send("ucinewgame" if self.spec.protocol == "uci" else "setoption newgame")
        self._send("isready")
        self._read_until_prefix("readyok", cmd="isready")

    def best_move(self, moves: list[str]) -> str | None:
        """Best move after `moves` from the start position, or None when the engine resigns."""
        if self.spec.protocol == "uci":
            shift = self.spec.first_rank
            history = " ".join(shift_ranks(m, shift) if shift else m for m in moves)
            move = self._search(f"position startpos moves {history}" if moves else "position startpos")
            return shift_ranks(move, -shift) if move and shift else move
        move = self._search(f"position fen {START_FEN}" + (" moves " + " ".join(moves) if moves else ""))
        # ElephantEye stops moving when its own rules call a draw. The referee decides draws, so ask again without history.
        return move or self._search(f"position fen {board_fen(moves)}")

    def _search(self, position: str) -> str | None:
        self._send(position)
        self._send(f"go {self.spec.limit}")
        words = self._read_until_prefix(("bestmove", "nobestmove"), cmd=f"go {self.spec.limit}")[-1].split()
        return words[1] if words[0] == "bestmove" and len(words) > 1 and _MOVE.fullmatch(words[1]) else None


def play_game(game: XiangqiGame, red: EnginePlayer, black: EnginePlayer, opening: list[str]) -> dict:
    """Play one game. An engine that offers no move resigns, and an illegal move forfeits."""
    state, moves, actions = game.initial_state(), [], []
    for move in opening:
        actions.append(int(game.uci_to_action(state, move)))
        state = game.step(state, actions[-1])
        moves.append(move)
    players = (red, black)
    for player in players:
        player.new_game()
    seconds, turns = [0.0, 0.0], [0, 0]
    end = "rules"
    while (value := game.terminal_value(state)) is None:
        side = len(moves) % 2
        started = perf_counter()
        move = players[side].best_move(moves)
        seconds[side] += perf_counter() - started
        turns[side] += 1
        if move is None:
            value, end = -1.0, "resign"
            break
        try:
            action = int(game.uci_to_action(state, move))
            state = game.step(state, action)
        except ValueError:
            value, end = -1.0, "illegal_move"
            break
        moves.append(move)
        actions.append(action)
    mover_score = 0.5 + 0.5 * float(value)
    return {
        "red_score": mover_score if len(moves) % 2 == 0 else 1.0 - mover_score,
        "end": end, "moves": moves, "actions": actions,
        "red_ms": round(1000 * seconds[0] / max(1, turns[0]), 1),
        "black_ms": round(1000 * seconds[1] / max(1, turns[1]), 1),
    }
