"""Exact 9x9 Tromp-Taylor Go environment matching the frozen go9-v2 rules (positional superko,
area scoring, multi-stone suicide legal, komi 7.0) with zero game-specific heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from minimax_flow.games import Game

_ROWS = 9
_COLS = 9
_N_CELLS = 81
_PASS_ACTION = 81
_FULL81 = (1 << _N_CELLS) - 1
_COLS_GTP = "ABCDEFGHJ"

_NOT_LEFT = 0
_NOT_RIGHT = 0
_ADJ_LIST: list[int] = []
for _idx in range(_N_CELLS):
    _r, _c = divmod(_idx, _COLS)
    if _c != 0:
        _NOT_LEFT |= 1 << _idx
    if _c != _COLS - 1:
        _NOT_RIGHT |= 1 << _idx
    _adj = 0
    if _r > 0:
        _adj |= 1 << (_idx - _COLS)
    if _r < _ROWS - 1:
        _adj |= 1 << (_idx + _COLS)
    if _c > 0:
        _adj |= 1 << (_idx - 1)
    if _c < _COLS - 1:
        _adj |= 1 << (_idx + 1)
    _ADJ_LIST.append(_adj)
_ADJ = tuple(_ADJ_LIST)

GoState = tuple[int, int, int, int, int, frozenset[int]]


def _neighbors(mask: int) -> int:
    return (
        ((mask & _NOT_LEFT) >> 1)
        | ((mask & _NOT_RIGHT) << 1)
        | (mask >> _COLS)
        | ((mask << _COLS) & _FULL81)
    )


def _flood_group(stones: int, seed_bit: int) -> int:
    grp = seed_bit
    while True:
        nxt = (grp | _neighbors(grp)) & stones
        if nxt == grp:
            return grp
        grp = nxt


def _apply_move_raw(me: int, opp: int, bit: int) -> tuple[int, int]:
    """Place `bit` for `me`, capture 0-liberty adjacent `opp` groups, then remove 0-liberty `me` group."""
    new_me = me | bit
    new_opp = opp
    occ = new_me | new_opp
    empty = _FULL81 ^ occ

    idx = bit.bit_length() - 1
    adj_opp = new_opp & _ADJ[idx]
    checked = 0
    while adj_opp:
        seed = adj_opp & -adj_opp
        if seed & checked:
            adj_opp ^= seed
            continue
        grp = _flood_group(new_opp, seed)
        checked |= grp
        adj_opp &= ~grp
        if (_neighbors(grp) & empty) == 0:
            new_opp ^= grp
            empty |= grp

    my_grp = _flood_group(new_me, bit)
    if (_neighbors(my_grp) & empty) == 0:
        new_me ^= my_grp
    return new_me, new_opp


@dataclass
class Go9Game(Game):
    """Canonical turn-to-move 9x9 Go with frozen Tromp-Taylor komi-7 rules."""

    name: str = "go9"
    title: str = "9×9 围棋 (Tromp-Taylor)"
    rows: int = 9
    cols: int = 9
    action_mode: str = "place_pass"
    n_piece_types: int = 12
    symmetry_group: str = "d4"
    komi: float = 7.0
    max_moves: int = 160
    pass_action: int = _PASS_ACTION

    def initial_state(self) -> GoState:
        # (me_bb, opp_bb, to_move_is_black, consec_passes, ply, history_board_keys)
        return (0, 0, 1, 0, 0, frozenset({0}))

    @staticmethod
    def _board_key(me_bb: int, opp_bb: int, is_black: int) -> int:
        if is_black:
            return (me_bb << _N_CELLS) | opp_bb
        return (opp_bb << _N_CELLS) | me_bb

    @staticmethod
    def _opp_atari_liberties(opp: int, empty: int) -> int:
        atari_libs = 0
        rem = opp
        while rem:
            seed = rem & -rem
            grp = _flood_group(opp, seed)
            rem ^= grp
            libs = _neighbors(grp) & empty
            if libs and (libs & (libs - 1)) == 0:
                atari_libs |= libs
        return atari_libs

    def legal_actions(self, state: GoState) -> tuple[int, ...]:
        me, opp, is_black, consec_passes, ply, history = state
        if consec_passes >= 2 or ply >= self.max_moves:
            return ()

        occ = me | opp
        empty = _FULL81 ^ occ
        atari_libs = self._opp_atari_liberties(opp, empty)
        nxt_is_black = 1 - is_black

        acts: list[int] = []
        rem = empty
        while rem:
            bit = rem & -rem
            rem ^= bit
            idx = bit.bit_length() - 1
            if (bit & atari_libs) == 0 and (_ADJ[idx] & empty) != 0:
                new_me, new_opp = me | bit, opp
            else:
                new_me, new_opp = _apply_move_raw(me, opp, bit)
            # Board key for next player (who owns new_opp)
            key = self._board_key(new_opp, new_me, nxt_is_black)
            if key not in history:
                acts.append(idx)

        acts.append(_PASS_ACTION)
        return tuple(acts)

    def step(self, state: GoState, action: int) -> GoState:
        me, opp, is_black, consec_passes, ply, history = state
        nxt_is_black = 1 - is_black
        if action == _PASS_ACTION:
            return (opp, me, nxt_is_black, consec_passes + 1, ply + 1, history)

        bit = 1 << action
        if (me | opp) & bit:
            raise ValueError(f"Illegal Go9 move {action}: cell already occupied")
        new_me, new_opp = _apply_move_raw(me, opp, bit)
        key = self._board_key(new_opp, new_me, nxt_is_black)
        if key in history:
            raise ValueError(f"Illegal Go9 move {action}: violates positional superko")
        return (new_opp, new_me, nxt_is_black, 0, ply + 1, history | {key})

    def _area_masks(self, state: GoState) -> tuple[int, int]:
        """Exact canonical area masks (my_area, opp_area) combining stones and surrounded empty territory."""
        me, opp = state[0], state[1]
        empty = _FULL81 ^ (me | opp)
        my_terr = 0
        opp_terr = 0
        rem = empty
        while rem:
            seed = rem & -rem
            comp = _flood_group(empty, seed)
            rem ^= comp
            nb = _neighbors(comp)
            t_me = (nb & me) != 0
            t_opp = (nb & opp) != 0
            if t_me and not t_opp:
                my_terr |= comp
            elif t_opp and not t_me:
                opp_terr |= comp
        return (me | my_terr, opp | opp_terr)

    def tromp_taylor_score(self, state: GoState) -> float:
        """Exact Black-minus-White Tromp-Taylor area score minus komi."""
        my_area, opp_area = self._area_masks(state)
        is_black = state[2]
        b_area = my_area.bit_count() if is_black else opp_area.bit_count()
        w_area = opp_area.bit_count() if is_black else my_area.bit_count()
        return float(b_area - w_area) - float(self.komi)

    def terminal_ownership_tokens(self, state: GoState) -> np.ndarray:
        """Canonical 3-class terminal cell ownership {0=neutral/dame, 1=my_area, 2=opp_area}."""
        my_area, opp_area = self._area_masks(state)
        tokens = np.zeros(_N_CELLS, dtype=np.int64)
        m = my_area
        while m:
            b = m & -m
            tokens[b.bit_length() - 1] = 1
            m ^= b
        o = opp_area
        while o:
            b = o & -o
            tokens[b.bit_length() - 1] = 2
            o ^= b
        return tokens

    def terminal_score_margin(self, state: GoState) -> float:
        """Normalized Tromp-Taylor net score margin in [-1.0, 1.0] from current player's perspective."""
        diff_b = self.tromp_taylor_score(state)
        diff_me = diff_b if state[2] else -diff_b
        return max(-1.0, min(1.0, diff_me / (0.5 * float(_N_CELLS))))

    def terminal_value(self, state: GoState) -> float | None:
        _, _, is_black, consec_passes, ply, _ = state
        if consec_passes < 2 and ply < self.max_moves:
            return None
        diff_b = self.tromp_taylor_score(state)
        if diff_b == 0.0:
            return 0.0
        b_sign = 1.0 if diff_b > 0.0 else -1.0
        return b_sign if is_black else -b_sign

    def is_voluntary_termination(self, prev_state: GoState, action: int, next_state: GoState) -> bool:
        return int(next_state[3]) >= 2

    def is_voluntary_end_step(
        self, state: GoState, action: int, legal_mask: np.ndarray | None = None
    ) -> bool:
        """True iff Go9 chooses PASS while at least one non-pass board move is also legal."""
        if int(action) != _PASS_ACTION:
            return False
        if legal_mask is not None:
            return int(np.count_nonzero(legal_mask)) > 1
        return len(self.legal_actions(state)) > 1

    def piece_count(self, state: GoState) -> int:
        return int(state[0].bit_count() + state[1].bit_count())

    def encode_tokens(self, state: GoState) -> np.ndarray:
        me, opp, is_black, consec_passes, _, _ = state
        tokens = self.terminal_field_tokens((me, opp))
        offset = (0 if is_black else 3) + (6 if consec_passes > 0 else 0)
        if offset:
            tokens = tokens + offset
        return tokens

    def terminal_field_tokens(self, state: GoState | tuple[int, int]) -> np.ndarray:
        """Canonical 3-class stone tokens {0=empty, 1=my_stone, 2=opp_stone}."""
        me, opp = state[0], state[1]
        tokens = np.zeros(_N_CELLS, dtype=np.int64)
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

    @staticmethod
    def action_to_gtp(action: int) -> str:
        if action == _PASS_ACTION:
            return "pass"
        r, c = divmod(action, _COLS)
        return f"{_COLS_GTP[c]}{_ROWS - r}"

    @staticmethod
    def gtp_to_action(move_str: str) -> int:
        s = move_str.strip().lower()
        if s == "pass":
            return _PASS_ACTION
        if len(s) < 2:
            raise ValueError(f"Invalid GTP coordinate: {move_str!r}")
        col_ch = s[0].upper()
        c = _COLS_GTP.index(col_ch)
        row_num = int(s[1:])
        r = _ROWS - row_num
        if not (0 <= r < _ROWS and 0 <= c < _COLS):
            raise ValueError(f"Out of range GTP coordinate: {move_str!r}")
        return r * _COLS + c
