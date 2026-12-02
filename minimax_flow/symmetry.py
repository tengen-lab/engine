"""Exact rule-declared board symmetry groups (D4, Z2 horizontal mirror) with zero heuristics."""
from __future__ import annotations

import numpy as np


def _d4_dest(g: int, r: int, c: int, n: int) -> tuple[int, int]:
    if g == 0:
        return r, c
    if g == 1:
        return c, n - 1 - r
    if g == 2:
        return n - 1 - r, n - 1 - c
    if g == 3:
        return n - 1 - c, r
    if g == 4:
        return r, n - 1 - c
    if g == 5:
        return n - 1 - r, c
    if g == 6:
        return c, r
    if g == 7:
        return n - 1 - c, n - 1 - r
    raise ValueError(f"Invalid D4 group element {g}")


def _z2_h_dest(g: int, r: int, c: int, cols: int) -> tuple[int, int]:
    if g == 0:
        return r, c
    if g == 1:
        return r, cols - 1 - c
    raise ValueError(f"Invalid Z2_h group element {g}")


class BoardSymmetry:
    """Precomputed permutations for rule-verified symmetry subgroups ('d4' or 'z2_h')."""

    def __init__(
        self,
        rows: int,
        cols: int,
        n_actions: int,
        *,
        group: str = "d4",
        action_mode: str | None = None,
        move_table: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        n_cells = rows * cols
        if action_mode is None:
            if n_actions == n_cells:
                action_mode = "place"
            elif n_actions == n_cells + 1:
                action_mode = "place_pass"
            elif n_actions == n_cells * n_cells:
                action_mode = "move"
            else:
                raise ValueError(f"Cannot infer action_mode for {rows}x{cols} with n_actions={n_actions}")

        if group == "d4":
            if rows != cols:
                raise ValueError(f"D4 symmetry requires square board, got {rows}x{cols}")
            n_elems = 8
        elif group == "z2_h":
            n_elems = 2
        else:
            raise ValueError(f"Unsupported symmetry group: {group!r}")

        mt_src: np.ndarray | None = None
        mt_dst: np.ndarray | None = None
        pair_to_act: np.ndarray | None = None
        if action_mode == "move_table":
            if move_table is None:
                raise ValueError("action_mode='move_table' requires move_table=(src_idx, dst_idx)")
            mt_src = np.asarray(move_table[0], dtype=np.int64)
            mt_dst = np.asarray(move_table[1], dtype=np.int64)
            expected_actions = int(len(mt_src))
            pair_to_act = np.full((n_cells, n_cells), -1, dtype=np.int64)
            pair_to_act[mt_src, mt_dst] = np.arange(expected_actions, dtype=np.int64)
        else:
            expected_actions = n_cells if action_mode == "place" else (n_cells + 1 if action_mode == "place_pass" else n_cells * n_cells)
        if n_actions != expected_actions:
            raise ValueError(f"action_mode={action_mode!r} on {rows}x{cols} expects n_actions={expected_actions}, got {n_actions}")

        self.rows = int(rows)
        self.cols = int(cols)
        self.n = int(rows)
        self.n_cells = n_cells
        self.n_actions = n_actions
        self.group = str(group)
        self.action_mode = str(action_mode)
        self.n_elems = n_elems

        self.cell_gather = np.empty((n_elems, n_cells), dtype=np.int64)
        self.cell_forward = np.empty((n_elems, n_cells), dtype=np.int64)
        self.act_gather = np.empty((n_elems, n_actions), dtype=np.int64)
        self.act_forward = np.empty((n_elems, n_actions), dtype=np.int64)

        for g in range(n_elems):
            for r in range(rows):
                for c in range(cols):
                    src = r * cols + c
                    if self.group == "d4":
                        nr, nc = _d4_dest(g, r, c, rows)
                    else:
                        nr, nc = _z2_h_dest(g, r, c, cols)
                    dst = nr * cols + nc
                    self.cell_gather[g, dst] = src
                    self.cell_forward[g, src] = dst
            if self.action_mode == "place":
                self.act_gather[g, :] = self.cell_gather[g, :]
                self.act_forward[g, :] = self.cell_forward[g, :]
            elif self.action_mode == "place_pass":
                self.act_gather[g, :n_cells] = self.cell_gather[g, :]
                self.act_forward[g, :n_cells] = self.cell_forward[g, :]
                self.act_gather[g, n_cells] = n_cells
                self.act_forward[g, n_cells] = n_cells
            elif self.action_mode == "move_table":
                assert mt_src is not None and mt_dst is not None and pair_to_act is not None
                ns = self.cell_forward[g, mt_src]
                nt = self.cell_forward[g, mt_dst]
                fwd = pair_to_act[ns, nt]
                if np.any(fwd < 0):
                    raise ValueError(f"move_table is not closed under symmetry group {self.group!r} elem {g}")
                self.act_forward[g, :] = fwd
                self.act_gather[g, fwd] = np.arange(n_actions, dtype=np.int64)
            else:
                src_fwd = self.cell_forward[g][:, None]
                dst_fwd = self.cell_forward[g][None, :]
                fwd = (src_fwd * n_cells + dst_fwd).reshape(-1)
                self.act_forward[g, :] = fwd
                self.act_gather[g, fwd] = np.arange(n_actions, dtype=np.int64)

    def transform_batch(
        self,
        rng: np.random.Generator,
        *,
        tokens: np.ndarray,
        masks: np.ndarray,
        pi: np.ndarray | None = None,
        opp_pi: np.ndarray | None = None,
        actions: np.ndarray | None = None,
        next_tokens: np.ndarray | None = None,
        next_masks: np.ndarray | None = None,
        field: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Apply independent uniformly sampled group elements g_i in {0..n_elems-1} per sample."""
        bsz = tokens.shape[0]
        gs = rng.integers(0, self.n_elems, size=bsz, dtype=np.int64)
        c_idx = self.cell_gather[gs]
        a_idx = self.act_gather[gs]
        rows = np.arange(bsz, dtype=np.int64)[:, None]

        out: dict[str, np.ndarray] = {
            "tokens": tokens[rows, c_idx],
            "masks": masks[rows, a_idx],
        }
        if pi is not None:
            out["pi"] = pi[rows, a_idx]
        if opp_pi is not None:
            out["opp_pi"] = opp_pi[rows, a_idx]
        if actions is not None:
            out["actions"] = self.act_forward[gs, actions]
        if next_tokens is not None:
            out["next_tokens"] = next_tokens[rows, c_idx]
        if next_masks is not None:
            out["next_masks"] = next_masks[rows, a_idx]
        if field is not None:
            out["field"] = field[rows, c_idx]
        return out


class D4Symmetry(BoardSymmetry):
    """Backward-compatible wrapper restricting BoardSymmetry to D4 on place/place_pass square boards."""

    def __init__(self, rows: int, cols: int, n_actions: int) -> None:
        if n_actions not in (rows * cols, rows * cols + 1):
            raise ValueError(f"D4Symmetry only supports place / place_pass games, got n_actions={n_actions}")
        super().__init__(rows, cols, n_actions, group="d4")


def maybe_game_symmetry(game) -> BoardSymmetry | None:
    """Return rule-declared symmetry helper for `game`, or None when group is trivial ('id')."""
    group = getattr(game, "symmetry_group", "id")
    if group == "id":
        return None
    mode = getattr(game, "action_mode", None)
    mt = (game.move_table_src, game.move_table_dst) if mode == "move_table" else None
    return BoardSymmetry(
        game.rows,
        game.cols,
        game.n_actions,
        group=group,
        action_mode=mode,
        move_table=mt,
    )


maybe_d4_symmetry = maybe_game_symmetry
