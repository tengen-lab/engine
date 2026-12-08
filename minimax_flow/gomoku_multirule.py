"""Unified multi-rule 15x15 Gomoku / Standard / Renju game interface backed by Rust `pgrm_core`."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from minimax_flow.games import GAMES, Game

try:
    import pgrm_core  # type: ignore
except ImportError:  # pragma: no cover
    pgrm_core = None  # type: ignore

RULE_FREESTYLE = 0
RULE_STANDARD = 1
RULE_RENJU = 2

RULE_NAMES = {
    RULE_FREESTYLE: "freestyle",
    RULE_STANDARD: "standard",
    RULE_RENJU: "renju",
}


def _require_rust():
    if pgrm_core is None or not hasattr(pgrm_core, "gomoku15_initial_state"):
        raise RuntimeError("Gomoku15MultiRuleGame requires compiled pgrm_core with gomoku15_* bindings")
    return pgrm_core


@dataclass
class Gomoku15MultiRuleGame(Game):
    """Multi-rule 15x15 Gomoku supporting Freestyle (0), Standard (1), and Renju (2).

    States are compact immutable 72-byte Rust buffers (`b"GM15" + meta + planes`).
    Tokens encode `base_tok + 3 * rule_mode` in `{0..11}` where `rule_mode` is:
      0 = Freestyle, 1 = Standard, 2 = Renju (Black to move), 3 = Renju (White to move).
    """

    name: str = "gomoku15_multirule"
    rust_game_name: str = "gomoku15"
    title: str = "15×15 全规则五子棋 (Freestyle / Standard / Renju)"
    rows: int = 15
    cols: int = 15
    action_mode: str = "place"
    n_piece_types: int = 3
    rule_cond_modes: int = 4
    symmetry_group: str = "d4"
    default_rule: int = RULE_FREESTYLE

    def initial_state(self, rule: int | None = None) -> bytes:
        rc = _require_rust()
        r = self.default_rule if rule is None else int(rule)
        return bytes(rc.gomoku15_initial_state(r))

    def sample_initial_state(self, rng: np.random.Generator) -> bytes:
        """Uniformly sample one of the three Gomoku rule sets from an empty board."""
        rule = int(rng.integers(0, 3))
        return self.initial_state(rule)

    def state_from_moves(self, rule: int, moves: list[int] | tuple[int, ...]) -> bytes:
        rc = _require_rust()
        return bytes(rc.gomoku15_from_moves(int(rule), [int(m) for m in moves]))

    def state_info(self, state: bytes) -> tuple[int, int, int, int, float | None]:
        rc = _require_rust()
        return rc.gomoku15_state_info(state)

    def state_rule(self, state: bytes) -> int:
        return int(state[4])

    def state_to_move(self, state: bytes) -> int:
        return int(state[5])

    def piece_count(self, state: bytes) -> int:
        return int(state[7])

    def legal_actions(self, state: bytes) -> tuple[int, ...]:
        rc = _require_rust()
        return tuple(rc.gomoku15_legal_actions(state))

    def forbidden_mask(self, state: bytes) -> np.ndarray:
        rc = _require_rust()
        return np.frombuffer(rc.gomoku15_forbidden_mask(state), dtype=np.uint8).astype(bool).copy()

    def step(self, state: bytes, action: int) -> bytes:
        rc = _require_rust()
        return bytes(rc.gomoku15_step(state, int(action)))

    def terminal_value(self, state: bytes) -> float | None:
        rc = _require_rust()
        return rc.gomoku15_terminal_value(state)

    def encode_tokens(self, state: bytes) -> np.ndarray:
        rc = _require_rust()
        return np.frombuffer(rc.gomoku15_encode_tokens(state), dtype=np.uint8).astype(np.int64).copy()

    def encode_and_mask_batch(self, states: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
        n = len(states)
        if n == 0:
            return np.empty((0, self.n_cells), dtype=np.int64), np.empty((0, self.n_actions), dtype=bool)
        rc = _require_rust()
        raw_toks, raw_msks = rc.gomoku15_encode_and_mask_batch(states)
        toks = np.frombuffer(raw_toks, dtype=np.uint8).reshape(n, self.n_cells).astype(np.int64)
        msks = np.frombuffer(raw_msks, dtype=bool).reshape(n, self.n_actions).copy()
        return toks, msks

    def flip_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """Flip turn perspective (1 <-> 2) AND Renju mover mode (2 <-> 3); keep Freestyle/Standard mode unchanged."""
        mode = tokens // 3
        base = tokens % 3
        flipped_base = base.copy()
        flipped_base[base == 1] = 2
        flipped_base[base == 2] = 1
        flipped_mode = mode.copy()
        flipped_mode[mode == 2] = 3
        flipped_mode[mode == 3] = 2
        return (flipped_base + 3 * flipped_mode).astype(tokens.dtype, copy=False)

    def terminal_field_tokens(self, state: bytes) -> np.ndarray:
        """Strictly return base 3-class stone tokens {0, 1, 2} without rule_mode offset."""
        rc = _require_rust()
        ev, _ = rc.gomoku15_terminal_field_pair(state)
        return np.frombuffer(ev, dtype=np.uint8).astype(np.int64).copy()

    def immediate_win(self, state: bytes) -> int | None:
        rc = _require_rust()
        return rc.gomoku15_immediate_win(state)

    def admissible_fast_masks(self, states: list[bytes], legal_masks: np.ndarray) -> np.ndarray:
        n = len(states)
        if n == 0:
            return np.empty((0, self.n_actions), dtype=bool)
        rc = _require_rust()
        leg_u8 = np.ascontiguousarray(legal_masks, dtype=np.uint8)
        raw = rc.gomoku15_admissible_fast_masks(states, leg_u8.tobytes())
        return np.frombuffer(raw, dtype=bool).reshape(n, self.n_actions).copy()

    def filter_symmetry_moves(self, state: bytes, candidates: list[int]) -> list[int]:
        rc = _require_rust()
        return [int(x) for x in rc.gomoku15_filter_symmetry_moves(state, [int(c) for c in candidates])]

GAMES["gomoku15_multirule"] = Gomoku15MultiRuleGame()
