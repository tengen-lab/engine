"""10x9 Chinese Xiangqi Game implementation backed by compiled Rust `pgrm_core` (exact Pikafish rules)."""
from __future__ import annotations

import numpy as np

from minimax_flow.games import GAMES, Game

try:
    import pgrm_core  # type: ignore
except ImportError:
    pgrm_core = None


def _require_pgrm_core():
    if pgrm_core is None or not hasattr(pgrm_core, "xiangqi_move_table"):
        raise RuntimeError(
            "XiangqiGame requires isolated pgrm_core compiled with Xiangqi support; "
            "ensure PYTHONPATH points to tengen-idea39-xq before the global venv."
        )
    return pgrm_core


class XiangqiGame(Game):
    """Chinese Xiangqi (10x9) in canonical 180-degree turn-to-move orientation with Pikafish competition rules."""

    name: str = "xiangqi"
    title: str = "10×9 中国象棋"
    rows: int = 10
    cols: int = 9
    action_mode: str = "move_table"
    n_piece_types: int = 15  # 0=empty, 1..7=side-to-move(R,A,C,P,N,B,K), 8..14=opponent
    symmetry_group: str = "z2_h"

    def __init__(self, max_moves: int = 400) -> None:
        self.max_moves = int(max_moves)
        self._core_cached = None
        self._mt_src: np.ndarray | None = None
        self._mt_dst: np.ndarray | None = None

    def _ensure_core(self):
        if self._core_cached is None:
            core = _require_pgrm_core()
            src, dst = core.xiangqi_move_table()
            self._mt_src = np.asarray(src, dtype=np.int64)
            self._mt_dst = np.asarray(dst, dtype=np.int64)
            self._core_cached = core
        return self._core_cached

    @property
    def _core(self):
        return self._ensure_core()

    @property
    def move_table_src(self) -> np.ndarray:
        self._ensure_core()
        assert self._mt_src is not None
        return self._mt_src

    @property
    def move_table_dst(self) -> np.ndarray:
        self._ensure_core()
        assert self._mt_dst is not None
        return self._mt_dst

    def initial_state(self) -> bytes:
        return self._core.xiangqi_initial_state()

    def from_fen(self, fen: str) -> bytes:
        return self._core.xiangqi_from_fen(fen)

    def legal_actions(self, state: bytes) -> tuple[int, ...]:
        return tuple(self._core.xiangqi_legal_actions(state, self.max_moves))

    def step(self, state: bytes, action: int) -> bytes:
        return self._core.xiangqi_step(state, int(action))

    def terminal_value(self, state: bytes) -> float | None:
        return self._core.xiangqi_terminal_value(state, self.max_moves)

    def encode_tokens(self, state: bytes) -> np.ndarray:
        raw = self._core.xiangqi_encode_tokens(state)
        return np.frombuffer(raw, dtype=np.uint8).astype(np.int64).copy()

    def encode_and_mask_batch(self, states: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
        n = len(states)
        if n == 0:
            return np.empty((0, self.n_cells), dtype=np.int64), np.empty((0, self.n_actions), dtype=bool)
        raw_toks, raw_msks = self._core.xiangqi_encode_and_mask_batch(states, self.max_moves)
        toks = np.frombuffer(raw_toks, dtype=np.uint8).reshape(n, self.n_cells).astype(np.int64)
        msks = np.frombuffer(raw_msks, dtype=bool).reshape(n, self.n_actions).copy()
        return toks, msks

    def admissible_fast_masks(self, states: list[bytes], legal_masks: np.ndarray) -> np.ndarray:
        n = len(states)
        if n == 0:
            return np.empty((0, self.n_actions), dtype=bool)
        leg_u8 = np.ascontiguousarray(legal_masks, dtype=np.uint8)
        raw = self._core.xiangqi_admissible_fast_masks(states, leg_u8.tobytes(), self.max_moves)
        return np.frombuffer(raw, dtype=bool).reshape(n, self.n_actions).copy()

    def flip_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """Flip canonical 3-class `{0, 1, 2}` ownership tokens (`terminal_field_tokens`) and 180-deg orientation."""
        return super().flip_tokens(tokens)[::-1].copy()

    def terminal_field_tokens(self, state: bytes) -> np.ndarray:
        even_b, _ = self._core.xiangqi_terminal_field_pair(state)
        return np.frombuffer(even_b, dtype=np.uint8).astype(np.int64).copy()

    def uci_to_action(self, state: bytes, uci: str) -> int:
        return int(self._core.xiangqi_uci_to_action(state, uci))

    def action_to_uci(self, state: bytes, action: int) -> str:
        return str(self._core.xiangqi_action_to_uci(state, int(action)))

    def perft(self, state: bytes, depth: int) -> int:
        return int(self._core.xiangqi_perft(state, int(depth)))

    def state_info(self, state: bytes) -> tuple[int, int, int, int, int, bool]:
        return self._core.xiangqi_state_info(state)


GAMES["xiangqi"] = XiangqiGame()
