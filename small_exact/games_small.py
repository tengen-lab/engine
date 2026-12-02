"""Small exact-solvable board games implementing the minimax_flow.games.Game interface."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from minimax_flow.games import GAMES, Game, HexapawnGame

_GO3_ROWS = 3
_GO3_COLS = 3
_GO3_N_CELLS = 9
_GO3_PASS_ACTION = 9
_GO3_FULL = (1 << _GO3_N_CELLS) - 1

_GO3_NOT_LEFT = 0
_GO3_NOT_RIGHT = 0
_GO3_ADJ_LIST: list[int] = []
for _idx in range(_GO3_N_CELLS):
    _r, _c = divmod(_idx, _GO3_COLS)
    if _c != 0:
        _GO3_NOT_LEFT |= 1 << _idx
    if _c != _GO3_COLS - 1:
        _GO3_NOT_RIGHT |= 1 << _idx
    _adj = 0
    if _r > 0:
        _adj |= 1 << (_idx - _GO3_COLS)
    if _r < _GO3_ROWS - 1:
        _adj |= 1 << (_idx + _GO3_COLS)
    if _c > 0:
        _adj |= 1 << (_idx - 1)
    if _c < _GO3_COLS - 1:
        _adj |= 1 << (_idx + 1)
    _GO3_ADJ_LIST.append(_adj)
_GO3_ADJ = tuple(_GO3_ADJ_LIST)

Go3State = tuple[int, int, int, int, int, int]  # (me_bb, opp_bb, is_black, consec_passes, ply, ko_prev_key)


def _neighbors(mask: int) -> int:
    return (
        ((mask & _GO3_NOT_LEFT) >> 1)
        | ((mask & _GO3_NOT_RIGHT) << 1)
        | (mask >> _GO3_COLS)
        | ((mask << _GO3_COLS) & _GO3_FULL)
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
    empty = _GO3_FULL ^ (new_me | new_opp)

    idx = bit.bit_length() - 1
    adj_opp = new_opp & _GO3_ADJ[idx]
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
class Go3Game(Game):
    """Exact 3x3 Tromp-Taylor Go matching Go9Game encoding/area/pass semantics with Markov ko state."""

    name: str = "go3"
    title: str = "3×3 围棋 (Tromp-Taylor)"
    rows: int = 3
    cols: int = 3
    action_mode: str = "place_pass"
    n_piece_types: int = 12
    symmetry_group: str = "d4"
    komi: float = 1.0
    max_moves: int = 18
    pass_action: int = _GO3_PASS_ACTION

    def initial_state(self) -> Go3State:
        return (0, 0, 1, 0, 0, -1)

    @staticmethod
    def _board_key(me_bb: int, opp_bb: int, is_black: int) -> int:
        if is_black:
            return (me_bb << _GO3_N_CELLS) | opp_bb
        return (opp_bb << _GO3_N_CELLS) | me_bb

    def legal_actions(self, state: Go3State) -> tuple[int, ...]:
        me, opp, is_black, consec_passes, ply, ko_prev = state
        if consec_passes >= 2 or ply >= self.max_moves:
            return ()

        empty = _GO3_FULL ^ (me | opp)
        nxt_is_black = 1 - is_black
        cur_same_board = (opp << _GO3_N_CELLS) | me if nxt_is_black else (me << _GO3_N_CELLS) | opp
        acts: list[int] = []
        rem = empty
        while rem:
            bit = rem & -rem
            rem ^= bit
            idx = bit.bit_length() - 1
            new_me, new_opp = _apply_move_raw(me, opp, bit)
            key = self._board_key(new_opp, new_me, nxt_is_black)
            if key == cur_same_board or key == ko_prev:
                continue
            acts.append(idx)
        acts.append(_GO3_PASS_ACTION)
        return tuple(acts)

    def step(self, state: Go3State, action: int) -> Go3State:
        me, opp, is_black, consec_passes, ply, ko_prev = state
        nxt_is_black = 1 - is_black
        if int(action) == _GO3_PASS_ACTION:
            return (opp, me, nxt_is_black, consec_passes + 1, ply + 1, -1)

        bit = 1 << int(action)
        if (me | opp) & bit:
            raise ValueError(f"Illegal Go3 move {action}: cell already occupied")
        new_me, new_opp = _apply_move_raw(me, opp, bit)
        cur_key = self._board_key(me, opp, is_black)
        nxt_key = self._board_key(new_opp, new_me, nxt_is_black)
        cur_same_board = (opp << _GO3_N_CELLS) | me if nxt_is_black else (me << _GO3_N_CELLS) | opp
        if nxt_key == cur_same_board or nxt_key == ko_prev:
            raise ValueError(f"Illegal Go3 move {action}: violates ko / no-op suicide")
        return (new_opp, new_me, nxt_is_black, 0, ply + 1, cur_key)

    def _area_masks(self, state: Go3State) -> tuple[int, int]:
        me, opp = state[0], state[1]
        empty = _GO3_FULL ^ (me | opp)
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

    def tromp_taylor_score(self, state: Go3State) -> float:
        my_area, opp_area = self._area_masks(state)
        if state[2]:
            diff_b = my_area.bit_count() - opp_area.bit_count()
        else:
            diff_b = opp_area.bit_count() - my_area.bit_count()
        return float(diff_b) - float(self.komi)

    def terminal_ownership_tokens(self, state: Go3State) -> np.ndarray:
        my_area, opp_area = self._area_masks(state)
        return self.terminal_field_tokens((my_area, opp_area))

    def terminal_score_margin(self, state: Go3State) -> float:
        diff_b = self.tromp_taylor_score(state)
        diff_me = diff_b if state[2] else -diff_b
        return max(-1.0, min(1.0, diff_me / (0.5 * float(_GO3_N_CELLS))))

    def terminal_value(self, state: Go3State) -> float | None:
        _, _, is_black, consec_passes, ply, _ = state
        if consec_passes < 2 and ply < self.max_moves:
            return None
        diff_b = self.tromp_taylor_score(state)
        if diff_b == 0.0:
            return 0.0
        b_sign = 1.0 if diff_b > 0.0 else -1.0
        return b_sign if is_black else -b_sign

    def is_voluntary_termination(self, prev_state: Go3State, action: int, next_state: Go3State) -> bool:
        return int(next_state[3]) >= 2

    def is_voluntary_end_step(
        self, state: Go3State, action: int, legal_mask: np.ndarray | None = None
    ) -> bool:
        if int(action) != _GO3_PASS_ACTION:
            return False
        if legal_mask is not None:
            return int(np.count_nonzero(legal_mask)) > 1
        return len(self.legal_actions(state)) > 1

    def piece_count(self, state: Go3State) -> int:
        return int(state[0].bit_count() + state[1].bit_count())

    def encode_tokens(self, state: Go3State) -> np.ndarray:
        me, opp, is_black, consec_passes, _, _ = state
        tokens = self.terminal_field_tokens((me, opp))
        offset = (0 if is_black else 3) + (6 if consec_passes > 0 else 0)
        if offset:
            tokens = tokens + offset
        return tokens

    def terminal_field_tokens(self, state: Go3State | tuple[int, int]) -> np.ndarray:
        me, opp = state[0], state[1]
        tokens = np.zeros(_GO3_N_CELLS, dtype=np.int64)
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


def make_small_game(spec: str) -> Game:
    if spec == "go3":
        return Go3Game(komi=1.0, max_moves=18)
    if spec == "go3_k9":
        return Go3Game(name="go3_k9", komi=9.0, max_moves=18)
    if spec == "go3_m16":
        return Go3Game(komi=1.0, max_moves=16)
    if spec == "hexapawn3":
        return HexapawnGame("hexapawn3", "3×3 走子兵棋", 3, 3)
    if spec in GAMES:
        return GAMES[spec]
    raise ValueError(f"Unknown small game spec: {spec!r}")
