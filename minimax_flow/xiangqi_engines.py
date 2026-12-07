"""Third-party Xiangqi engines (UCI and UCCI) behind one move interface, refereed by `XiangqiGame`."""
from __future__ import annotations

import re
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Iterator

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
    device: str = "cpu"
    max_instances: int | None = None

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "gpu"):
            raise ValueError(f"Unsupported engine device {self.device!r}")
        if self.max_instances is not None and self.max_instances < 1:
            raise ValueError(f"max_instances must be >= 1 (got {self.max_instances})")

    def process_key(self) -> tuple[object, ...]:
        return (
            tuple(self.command),
            self.protocol,
            tuple(sorted(self.options.items())),
            self.first_rank,
            self.cwd,
            self.device,
        )


class EnginePlayer(PikafishUCIPlayer):
    """One engine process that searches a fixed amount per move."""

    def __init__(self, spec: EngineSpec, *, cmd_timeout: float = 120.0) -> None:
        if spec.protocol not in ("uci", "ucci"):
            raise ValueError(f"Unsupported protocol {spec.protocol!r}")
        self.spec = spec
        self.cmd_timeout = float(cmd_timeout)
        self.proc = None
        self._rx_buf = bytearray()
        self._stderr_tmp = tempfile.NamedTemporaryFile(mode="a+", prefix="xq_engine_", suffix=".log", delete=False)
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

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def new_game(self) -> None:
        try:
            self._stderr_tmp.seek(0)
            self._stderr_tmp.truncate(0)
        except OSError:
            pass
        self._send("ucinewgame" if self.spec.protocol == "uci" else "setoption newgame")
        self._send("isready")
        self._read_until_prefix("readyok", cmd="isready")

    def best_move(self, moves: list[str], *, limit: str | None = None) -> str | None:
        """Best move after `moves` from the start position, or None when the engine resigns."""
        if self.spec.protocol == "uci":
            shift = self.spec.first_rank
            history = " ".join(shift_ranks(m, shift) if shift else m for m in moves)
            pos = f"position startpos moves {history}" if moves else "position startpos"
            move = self._search(pos) if limit is None else self._search(pos, limit=limit)
            return shift_ranks(move, -shift) if move and shift else move
        pos = f"position fen {START_FEN}" + (" moves " + " ".join(moves) if moves else "")
        move = self._search(pos) if limit is None else self._search(pos, limit=limit)
        # ElephantEye stops moving when its own rules call a draw. The referee decides draws, so ask again without history.
        if move:
            return move
        no_hist = f"position fen {board_fen(moves)}"
        return self._search(no_hist) if limit is None else self._search(no_hist, limit=limit)

    def _search(self, position: str, *, limit: str | None = None) -> str | None:
        active_limit = self.spec.limit if limit is None else limit
        self._send(position)
        self._send(f"go {active_limit}")
        words = self._read_until_prefix(("bestmove", "nobestmove"), cmd=f"go {active_limit}")[-1].split()
        return words[1] if words[0] == "bestmove" and len(words) > 1 and _MOVE.fullmatch(words[1]) else None


class _EngineBucket:
    def __init__(self, key: tuple[object, ...], template: EngineSpec, max_instances: int | None) -> None:
        self.key = key
        self.template = template
        self.max_instances = max_instances
        self.cond = threading.Condition()
        self.idle: list[EnginePlayer] = []
        self.in_use = 0
        self.closed = False


class _PooledPlayer:
    def __init__(self, bucket: _EngineBucket, player: EnginePlayer, spec: EngineSpec) -> None:
        self._bucket = bucket
        self._player = player
        self.spec = spec
        self.tainted = False

    def new_game(self) -> None:
        try:
            self._player.new_game()
        except BaseException:
            self.tainted = True
            raise

    def best_move(self, moves: list[str]) -> str | None:
        try:
            return self._player.best_move(moves, limit=self.spec.limit)
        except BaseException:
            self.tainted = True
            raise


class EnginePool:
    """Thread-safe, deadlock-free warm subprocess pool for UCI/UCCI external engines."""

    def __init__(self, specs: dict[str, EngineSpec], *, cmd_timeout: float = 120.0) -> None:
        self._cmd_timeout = float(cmd_timeout)
        grouped: dict[tuple[object, ...], tuple[EngineSpec, int | None]] = {}
        for spec in specs.values():
            key = spec.process_key()
            if key not in grouped:
                grouped[key] = (spec, spec.max_instances)
            else:
                tmpl, prev_max = grouped[key]
                merged_max = (
                    min(prev_max, spec.max_instances)
                    if prev_max is not None and spec.max_instances is not None
                    else (prev_max if prev_max is not None else spec.max_instances)
                )
                grouped[key] = (tmpl, merged_max)

        buckets_by_key: dict[tuple[object, ...], _EngineBucket] = {}
        for key, (tmpl, explicit_max) in grouped.items():
            eff_max = explicit_max if explicit_max is not None else (2 if tmpl.device == "gpu" else None)
            buckets_by_key[key] = _EngineBucket(key, tmpl, eff_max)

        self._buckets = list(buckets_by_key.values())
        self._by_id: dict[str, tuple[_EngineBucket, EngineSpec]] = {
            pid: (buckets_by_key[spec.process_key()], spec)
            for pid, spec in specs.items()
        }

    def __contains__(self, player_id: object) -> bool:
        return player_id in self._by_id

    def _reserve(self, bucket: _EngineBucket, needed: int) -> list[EnginePlayer]:
        if bucket.max_instances is not None and needed > bucket.max_instances:
            raise ValueError(
                f"Cannot check out {needed} concurrent instances of engine with max_instances={bucket.max_instances}"
            )
        stale: list[EnginePlayer] = []
        popped: list[EnginePlayer] = []
        with bucket.cond:
            while not bucket.closed and bucket.max_instances is not None and bucket.in_use + needed > bucket.max_instances:
                bucket.cond.wait(timeout=0.5)
            if bucket.closed:
                raise RuntimeError("EnginePool is closed")
            bucket.in_use += needed
            while len(popped) < needed and bucket.idle:
                proc = bucket.idle.pop()
                if proc.is_alive():
                    popped.append(proc)
                else:
                    stale.append(proc)
        for proc in stale:
            proc.close()
        return popped

    def _release_slots(self, bucket: _EngineBucket, count: int) -> None:
        if count <= 0:
            return
        with bucket.cond:
            bucket.in_use = max(0, bucket.in_use - count)
            bucket.cond.notify_all()

    def _release_player(self, bucket: _EngineBucket, proc: EnginePlayer, *, tainted: bool) -> None:
        reusable = (not tainted) and proc.is_alive()
        discard: EnginePlayer | None = None
        if not reusable:
            proc.close()
            with bucket.cond:
                bucket.in_use = max(0, bucket.in_use - 1)
                bucket.cond.notify_all()
            return
        with bucket.cond:
            if not bucket.closed:
                bucket.in_use = max(0, bucket.in_use - 1)
                bucket.idle.append(proc)
                bucket.cond.notify_all()
            else:
                discard = proc
        if discard is not None:
            discard.close()
            with bucket.cond:
                bucket.in_use = max(0, bucket.in_use - 1)
                bucket.cond.notify_all()

    def _spawn_one(self, bucket: _EngineBucket) -> EnginePlayer:
        return EnginePlayer(bucket.template, cmd_timeout=self._cmd_timeout)

    @contextmanager
    def player(self, player_id: str) -> Iterator[_PooledPlayer]:
        bucket, spec = self._by_id[player_id]
        idle = self._reserve(bucket, 1)
        proc: EnginePlayer | None = idle.pop() if idle else None
        if proc is None:
            try:
                proc = self._spawn_one(bucket)
            except BaseException:
                self._release_slots(bucket, 1)
                raise
        handle = _PooledPlayer(bucket, proc, spec)
        try:
            yield handle
        except BaseException:
            handle.tainted = True
            raise
        finally:
            self._release_player(bucket, proc, tainted=handle.tainted)

    @contextmanager
    def pair(self, first: str, second: str) -> Iterator[tuple[_PooledPlayer, _PooledPlayer]]:
        bucket_a, spec_a = self._by_id[first]
        bucket_b, spec_b = self._by_id[second]
        if bucket_a is bucket_b:
            idle = self._reserve(bucket_a, 2)
            proc_a: EnginePlayer | None = None
            proc_b: EnginePlayer | None = None
            reserved = 2
            try:
                proc_a = idle.pop() if idle else self._spawn_one(bucket_a)
                proc_b = idle.pop() if idle else self._spawn_one(bucket_a)
            except BaseException:
                for leftover in idle:
                    leftover.close()
                if proc_a is not None:
                    self._release_player(bucket_a, proc_a, tainted=False)
                    reserved -= 1
                self._release_slots(bucket_a, reserved)
                raise
            ha = _PooledPlayer(bucket_a, proc_a, spec_a)
            hb = _PooledPlayer(bucket_a, proc_b, spec_b)
            try:
                yield ha, hb
            except BaseException:
                ha.tainted = True
                hb.tainted = True
                raise
            finally:
                self._release_player(bucket_a, proc_a, tainted=ha.tainted)
                self._release_player(bucket_a, proc_b, tainted=hb.tainted)
        elif bucket_a.key <= bucket_b.key:
            with self.player(first) as ha, self.player(second) as hb:
                yield ha, hb
        else:
            with self.player(second) as hb, self.player(first) as ha:
                yield ha, hb

    def close(self) -> None:
        to_close: list[EnginePlayer] = []
        for bucket in self._buckets:
            with bucket.cond:
                bucket.closed = True
                to_close.extend(bucket.idle)
                bucket.idle.clear()
                bucket.cond.notify_all()
        for proc in to_close:
            proc.close()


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
