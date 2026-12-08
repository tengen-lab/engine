"""Unified rule-only game interfaces with zero game-specific heuristics or features."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class Game:
    """Abstract two-player zero-sum perfect-information game in canonical turn-to-move form."""

    name: str
    title: str
    rows: int
    cols: int
    action_mode: str  # "place" | "place_pass" | "move"
    n_piece_types: int = 3  # 0=empty, 1=current player, 2=opponent
    symmetry_group: str = "id"

    @property
    def n_cells(self) -> int:
        return self.rows * self.cols

    @property
    def n_actions(self) -> int:
        if self.action_mode == "place":
            return self.n_cells
        if self.action_mode == "place_pass":
            return self.n_cells + 1
        if self.action_mode == "move_table":
            return int(len(self.move_table_src))
        return self.n_cells * self.n_cells

    def initial_state(self) -> tuple[int, int]:
        raise NotImplementedError

    def sample_initial_state(self, rng: np.random.Generator):
        """Sample a rule-legal initial state without consuming RNG unless the game bundles multiple rule modes."""
        return self.initial_state()

    def legal_actions(self, state: tuple[int, int]) -> tuple[int, ...]:
        raise NotImplementedError

    def legal_mask(self, state: tuple[int, int]) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=bool)
        acts = self.legal_actions(state)
        if acts:
            mask[list(acts)] = True
        return mask

    def step(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        raise NotImplementedError

    def terminal_value(self, state: tuple[int, int]) -> float | None:
        """Exact rule value in {-1.0, 0.0, +1.0} from the current player's perspective, or None."""
        raise NotImplementedError

    def encode_tokens(self, state: tuple[int, int]) -> np.ndarray:
        """Returns int64 board tokens of shape (n_cells,) with values in {0, 1, 2}."""
        me, opp = state
        tokens = np.zeros(self.n_cells, dtype=np.int64)
        m = me
        while m:
            b = m & -m
            tokens[b.bit_length() - 1] = 1
            m ^= b
        o = opp
        while o:
            b = o & -o
            tokens[b.bit_length() - 1] = 2
            o ^= b
        return tokens

    def flip_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """Flip canonical board perspective across 1 ply (1 <-> 2)."""
        flipped = tokens.copy()
        flipped[tokens == 1] = 2
        flipped[tokens == 2] = 1
        return flipped

    def terminal_field_tokens(self, state: tuple[int, int]) -> np.ndarray:
        """Canonical 3-class stone tokens {0=empty, 1=my, 2=opp} for Layer 1 auxiliary field."""
        return self.encode_tokens(state)

    def terminal_ownership_tokens(self, state) -> np.ndarray:
        """Canonical 3-class terminal cell ownership {0=neutral, 1=my, 2=opp} for UOS."""
        return self.terminal_field_tokens(state)

    def terminal_score_margin(self, state) -> float:
        """Normalized terminal score margin in [-1.0, 1.0] from the current player's perspective."""
        val = self.terminal_value(state)
        return 0.0 if val is None else float(val)

    def is_voluntary_termination(self, prev_state, action: int, next_state) -> bool:
        """True iff `action` voluntarily ended the game rather than board-fill or move-cap."""
        return False

    def is_voluntary_end_step(
        self, state, action: int, legal_mask: np.ndarray | None = None
    ) -> bool:
        """True iff `action` is a non-forced voluntary pass/end action when other moves exist."""
        return False

    def piece_count(self, state) -> int:
        """Total number of pieces currently on the board."""
        return int(np.count_nonzero(self.terminal_field_tokens(state)))

    def admissible_fast_masks(self, states: list, legal_masks: np.ndarray) -> np.ndarray:
        """Universal 1-ply terminal-rule admissibility mask D(s) for M=1 fast moves and e1 evaluation.

        Returns a bool array of shape `(len(states), self.n_actions)`:
        - Immediate 1-ply wins (`child.terminal_value < -0.5`) take priority if any exist.
        - Otherwise immediate 1-ply losses (`child.terminal_value > 0.5`) are excluded if any safe/draw move exists.
        - Otherwise (every legal action loses immediately in 1 ply) the full legal mask is preserved.
        """
        masks = np.asarray(legal_masks, dtype=bool)
        n = len(states)
        if n == 0:
            return np.empty((0, self.n_actions), dtype=bool)
        out = np.zeros((n, self.n_actions), dtype=bool)
        for row_i, st in enumerate(states):
            row_mask = masks[row_i]
            acts = np.flatnonzero(row_mask).tolist()
            if len(acts) <= 1:
                out[row_i] = row_mask
                continue
            wins: list[int] = []
            safe: list[int] = []
            for a in acts:
                tv = self.terminal_value(self.step(st, a))
                if tv is not None and tv < -0.5:
                    wins.append(a)
                elif tv is None or tv <= 0.5:
                    safe.append(a)
            if wins:
                out[row_i, wins] = True
            elif safe:
                out[row_i, safe] = True
            else:
                out[row_i] = row_mask
        return out


@dataclass
class LineGame(Game):
    """Generic m,n,k line-making game (with optional gravity)."""

    name: str
    title: str
    rows: int
    cols: int
    win_len: int
    gravity: bool = False
    action_mode: str = "place"
    n_piece_types: int = 3
    symmetry_group: str = "id"

    def __post_init__(self) -> None:
        self.symmetry_group = "z2_h" if self.gravity else ("d4" if self.rows == self.cols else "id")
        self.full = (1 << (self.rows * self.cols)) - 1
        self.bottom = ((1 << self.cols) - 1) << ((self.rows - 1) * self.cols)
        lines = []
        for r in range(self.rows):
            for c in range(self.cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er = r + dr * (self.win_len - 1)
                    ec = c + dc * (self.win_len - 1)
                    if 0 <= er < self.rows and 0 <= ec < self.cols:
                        mask = 0
                        for i in range(self.win_len):
                            mask |= 1 << ((r + dr * i) * self.cols + (c + dc * i))
                        lines.append(mask)
        self.lines = tuple(lines)

    def initial_state(self) -> tuple[int, int]:
        return (0, 0)

    def _empty_playable_mask(self, state: tuple[int, int]) -> int:
        me, opp = state
        occ = me | opp
        empty = self.full ^ occ
        if self.gravity:
            empty &= self.bottom | (occ >> self.cols)
        return empty

    def legal_actions(self, state: tuple[int, int]) -> tuple[int, ...]:
        empty = self._empty_playable_mask(state)
        acts = []
        while empty:
            b = empty & -empty
            acts.append(b.bit_length() - 1)
            empty ^= b
        return tuple(acts)

    def step(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        me, opp = state
        return (opp, me | (1 << action))

    def piece_count(self, state: tuple[int, int]) -> int:
        return int((state[0] | state[1]).bit_count())

    def terminal_value(self, state: tuple[int, int]) -> float | None:
        me, opp = state
        for line in self.lines:
            if (opp & line) == line:
                return -1.0
        if (me | opp) == self.full:
            return 0.0
        return None


@dataclass
class HexapawnGame(Game):
    """Generic HxW Hexapawn in canonical upward-moving perspective."""

    name: str
    title: str
    rows: int
    cols: int
    action_mode: str = "move"
    n_piece_types: int = 3
    symmetry_group: str = "z2_h"

    def __post_init__(self) -> None:
        self.top_rank = (1 << self.cols) - 1
        self.back_rank = self.top_rank << ((self.rows - 1) * self.cols)
        self._row_masks = [self.top_rank << (r * self.cols) for r in range(self.rows)]

    def _flip(self, bits: int) -> int:
        out = 0
        for r in range(self.rows):
            row_bits = (bits >> (r * self.cols)) & self.top_rank
            out |= row_bits << ((self.rows - 1 - r) * self.cols)
        return out

    def initial_state(self) -> tuple[int, int]:
        return (self.back_rank, self.top_rank)

    def legal_actions(self, state: tuple[int, int]) -> tuple[int, ...]:
        me, opp = state
        if opp & self.back_rank:
            return ()
        occ = me | opp
        acts = []
        m = me
        while m:
            b = m & -m
            m ^= b
            src = b.bit_length() - 1
            r, c = divmod(src, self.cols)
            if r == 0:
                continue
            dst_fwd = (r - 1) * self.cols + c
            if not (occ & (1 << dst_fwd)):
                acts.append(src * self.n_cells + dst_fwd)
            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < self.cols:
                    dst_diag = (r - 1) * self.cols + nc
                    if opp & (1 << dst_diag):
                        acts.append(src * self.n_cells + dst_diag)
        return tuple(acts)

    def step(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        me, opp = state
        src, dst = divmod(action, self.n_cells)
        new_me = (me ^ (1 << src)) | (1 << dst)
        new_opp = opp & ~(1 << dst)
        return (self._flip(new_opp), self._flip(new_me))

    def flip_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """Flip both piece perspective (1 <-> 2) and vertical rank direction (r -> rows - 1 - r)."""
        flipped = super().flip_tokens(tokens)
        return flipped.reshape(self.rows, self.cols)[::-1].reshape(-1).copy()

    def terminal_value(self, state: tuple[int, int]) -> float | None:
        _, opp = state
        if opp & self.back_rank:
            return -1.0
        if not self.legal_actions(state):
            return -1.0
        return None


@dataclass
class OthelloGame(Game):
    """Generic RxC Othello/Reversi in canonical turn-to-move form with explicit PASS action."""

    name: str
    title: str
    rows: int
    cols: int
    action_mode: str = "place_pass"
    n_piece_types: int = 3

    def __post_init__(self) -> None:
        self.symmetry_group = "d4" if self.rows == self.cols else "id"
        self.full = (1 << self.n_cells) - 1
        self.pass_action = self.n_cells
        dirs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        rays_per_sq: list[tuple[tuple[int, ...], ...]] = []
        for sq in range(self.n_cells):
            r, c = divmod(sq, self.cols)
            sq_rays = []
            for dr, dc in dirs:
                ray = []
                nr, nc = r + dr, c + dc
                while 0 <= nr < self.rows and 0 <= nc < self.cols:
                    ray.append(1 << (nr * self.cols + nc))
                    nr += dr
                    nc += dc
                if len(ray) >= 2:
                    sq_rays.append(tuple(ray))
            rays_per_sq.append(tuple(sq_rays))
        self._rays = tuple(rays_per_sq)

    def _flips(self, me: int, opp: int, sq: int) -> int:
        flips = 0
        for ray in self._rays[sq]:
            cand = 0
            for bit in ray:
                if opp & bit:
                    cand |= bit
                elif me & bit:
                    flips |= cand
                    break
                else:
                    break
        return flips

    def _placement_actions(self, me: int, opp: int) -> tuple[int, ...]:
        empty = self.full ^ (me | opp)
        acts = []
        while empty:
            b = empty & -empty
            sq = b.bit_length() - 1
            empty ^= b
            if self._flips(me, opp, sq):
                acts.append(sq)
        return tuple(acts)

    def initial_state(self) -> tuple[int, int]:
        r0 = self.rows // 2 - 1
        c0 = self.cols // 2 - 1
        me = (1 << (r0 * self.cols + c0 + 1)) | (1 << ((r0 + 1) * self.cols + c0))
        opp = (1 << (r0 * self.cols + c0)) | (1 << ((r0 + 1) * self.cols + c0 + 1))
        return (me, opp)

    def legal_actions(self, state: tuple[int, int]) -> tuple[int, ...]:
        me, opp = state
        acts = self._placement_actions(me, opp)
        if acts:
            return acts
        if self._placement_actions(opp, me):
            return (self.pass_action,)
        return ()

    def step(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        me, opp = state
        if action == self.pass_action:
            return (opp, me)
        flips = self._flips(me, opp, action)
        if flips == 0:
            raise ValueError(f"Illegal Othello action {action} on state {state}")
        return (opp & ~flips, me | (1 << action) | flips)

    def piece_count(self, state: tuple[int, int]) -> int:
        return int((state[0] | state[1]).bit_count())

    def terminal_value(self, state: tuple[int, int]) -> float | None:
        me, opp = state
        if self._placement_actions(me, opp) or self._placement_actions(opp, me):
            return None
        diff = me.bit_count() - opp.bit_count()
        return 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)

    def terminal_score_margin(self, state: tuple[int, int]) -> float:
        me, opp = state
        diff = float(me.bit_count() - opp.bit_count())
        return max(-1.0, min(1.0, diff / max(1.0, 0.5 * float(self.n_cells))))


from minimax_flow.go9 import Go9Game

_G15_NOT_R14 = 0
_G15_NOT_L0 = 0
for _sq in range(225):
    if (_sq % 15) != 14:
        _G15_NOT_R14 |= 1 << _sq
    if (_sq % 15) != 0:
        _G15_NOT_L0 |= 1 << _sq


@dataclass
class Gomoku15Game(Game):
    """Freestyle 15x15 Gomoku (first 5+ in a row wins, exact 225-bit bitboard)."""

    name: str = "gomoku15"
    title: str = "15×15 无禁手五子棋"
    rows: int = 15
    cols: int = 15
    action_mode: str = "place"
    n_piece_types: int = 3
    symmetry_group: str = "d4"

    def __post_init__(self) -> None:
        self.full = (1 << 225) - 1

    def initial_state(self) -> tuple[int, int]:
        return (0, 0)

    @staticmethod
    def _has_five(bb: int) -> bool:
        h = bb & ((bb >> 1) & _G15_NOT_R14)
        h = h & ((h >> 1) & _G15_NOT_R14)
        h = h & ((h >> 1) & _G15_NOT_R14)
        if h & ((h >> 1) & _G15_NOT_R14):
            return True

        v = bb & (bb >> 15)
        v = v & (v >> 15)
        v = v & (v >> 15)
        if v & (v >> 15):
            return True

        d1 = bb & ((bb >> 16) & _G15_NOT_R14)
        d1 = d1 & ((d1 >> 16) & _G15_NOT_R14)
        d1 = d1 & ((d1 >> 16) & _G15_NOT_R14)
        if d1 & ((d1 >> 16) & _G15_NOT_R14):
            return True

        d2 = bb & ((bb >> 14) & _G15_NOT_L0)
        d2 = d2 & ((d2 >> 14) & _G15_NOT_L0)
        d2 = d2 & ((d2 >> 14) & _G15_NOT_L0)
        return bool(d2 & ((d2 >> 14) & _G15_NOT_L0))

    def legal_actions(self, state: tuple[int, int]) -> tuple[int, ...]:
        me, opp = state
        if self._has_five(opp) or self._has_five(me):
            return ()
        empty = self.full ^ (me | opp)
        acts = []
        while empty:
            b = empty & -empty
            acts.append(b.bit_length() - 1)
            empty ^= b
        return tuple(acts)

    def step(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        me, opp = state
        return (opp, me | (1 << action))

    def piece_count(self, state: tuple[int, int]) -> int:
        return int((state[0] | state[1]).bit_count())

    def terminal_value(self, state: tuple[int, int]) -> float | None:
        me, opp = state
        if self._has_five(opp):
            return -1.0
        if self._has_five(me):
            return 1.0
        if (me | opp) == self.full:
            return 0.0
        return None

    def immediate_win(self, state: tuple[int, int]) -> int | None:
        me, opp = state
        if me.bit_count() < 4 or self._has_five(opp) or self._has_five(me):
            return None
        empty = self.full ^ (me | opp)
        while empty:
            b = empty & -empty
            if self._has_five(me | b):
                return b.bit_length() - 1
            empty ^= b
        return None


GAMES: dict[str, Game] = {
    "ttt": LineGame("ttt", "3×3 井字棋", 3, 3, 3, gravity=False),
    "four": LineGame("four", "4×4 重力四子棋", 4, 4, 4, gravity=True),
    "c54": LineGame("c54", "5×4 重力四子棋", 5, 4, 4, gravity=True),
    "hexapawn4": HexapawnGame("hexapawn4", "4×4 走子兵棋", 4, 4),
    "othello4": OthelloGame("othello4", "4×4 黑白棋", 4, 4),
    "othello6": OthelloGame("othello6", "6×6 黑白棋", 6, 6),
    "othello8": OthelloGame("othello8", "8×8 黑白棋", 8, 8),
    "gomoku15": Gomoku15Game(),
    "go9": Go9Game(),
}

import sys as _sys  # noqa: E402

if "minimax_flow.xiangqi" not in _sys.modules:
    from minimax_flow.xiangqi import XiangqiGame  # noqa: E402

    GAMES["xiangqi"] = XiangqiGame()

if "minimax_flow.gomoku_multirule" not in _sys.modules:
    from minimax_flow.gomoku_multirule import Gomoku15MultiRuleGame  # noqa: E402

    GAMES["gomoku15_multirule"] = Gomoku15MultiRuleGame()
