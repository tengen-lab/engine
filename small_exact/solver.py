"""Exact memoized minimax solver and fixed evaluation state-set extraction for small games."""

from __future__ import annotations

from dataclasses import dataclass
import sys

import numpy as np

from minimax_flow.games import Game


@dataclass
class ExactSolution:
    game_name: str
    root_value: float
    total_states: int
    v_star: dict[object, float]
    dist: dict[object, int]
    q_star: dict[object, np.ndarray]
    non_term_states: tuple[object, ...]
    opt_reachable_nonterm: tuple[object, ...]
    one_side_opt_nonterm: tuple[object, ...]

    def sample_uniform(self, n: int, seed: int = 0) -> list[object]:
        if n <= 0 or n >= len(self.non_term_states):
            return list(self.non_term_states)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.non_term_states), size=int(n), replace=False)
        return [self.non_term_states[int(i)] for i in idx]

    def sample_opt_reachable(self, n: int, seed: int = 0) -> list[object]:
        pool = self.opt_reachable_nonterm if self.opt_reachable_nonterm else self.non_term_states
        if n <= 0 or n >= len(pool):
            return list(pool)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pool), size=int(n), replace=False)
        return [pool[int(i)] for i in idx]


def solve_exact(game: Game, *, one_side_cap: int = 20000) -> ExactSolution:
    """Solve every reachable state of `game` by memoized minimax (with optimal win-fast / lose-slow distance)."""
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 200000))
    v_star: dict[object, float] = {}
    dist: dict[object, int] = {}
    q_star: dict[object, np.ndarray] = {}
    n_actions = int(game.n_actions)

    def rec(st) -> tuple[float, int]:
        cached = v_star.get(st)
        if cached is not None:
            return cached, dist[st]
        tv = game.terminal_value(st)
        if tv is not None:
            fv = float(tv)
            v_star[st] = fv
            dist[st] = 0
            return fv, 0
        acts = game.legal_actions(st)
        q_arr = np.full((n_actions,), np.nan, dtype=np.float32)
        best_v = -2.0
        best_d = 0
        for a in acts:
            cv, cd = rec(game.step(st, a))
            val = -float(cv)
            q_arr[a] = val
            if (
                val > best_v
                or (
                    val == best_v
                    and ((val > 0.0 and cd < best_d) or (val <= 0.0 and cd > best_d))
                )
            ):
                best_v = val
                best_d = cd
        v_star[st] = best_v
        dist[st] = int(best_d) + 1
        q_star[st] = q_arr
        return best_v, dist[st]

    s0 = game.initial_state()
    rv, _ = rec(s0)

    non_term = tuple(q_star.keys())

    # 1. Both sides play only exact-optimal actions (q_star[s][a] == v_star[s])
    opt_vis: list[object] = []
    if s0 in q_star:
        seen_opt = {s0}
        q = [s0]
        head = 0
        while head < len(q):
            st = q[head]
            head += 1
            opt_vis.append(st)
            vs = v_star[st]
            qs = q_star[st]
            for a in game.legal_actions(st):
                if float(qs[a]) == vs:
                    nxt = game.step(st, a)
                    if nxt in q_star and nxt not in seen_opt:
                        seen_opt.add(nxt)
                        q.append(nxt)

    # 2. One side plays optimally vs any reply of opponent (reachable under off-path mistakes)
    one_side: list[object] = []
    if s0 in q_star and one_side_cap > 0:
        seen_one = {s0}
        q2 = [(s0, True), (s0, False)]  # (state, black_is_opt) -> approximate via ply parity
        # Wait: use exact parity: opt_on_turn=True means current mover picks optimal only; False means all legal replies!
        head = 0
        while head < len(q2) and len(one_side) < one_side_cap:
            st, opt_turn = q2[head]
            head += 1
            if st in q_star:
                one_side.append(st)
            vs = v_star[st]
            qs = q_star[st]
            for a in game.legal_actions(st):
                if opt_turn and float(qs[a]) != vs:
                    continue
                nxt = game.step(st, a)
                if nxt in q_star and (nxt, not opt_turn) not in seen_one:
                    seen_one.add((nxt, not opt_turn))
                    q2.append((nxt, not opt_turn))
        # Deduplicate states preserving BFS order
        one_side = list(dict.fromkeys(one_side))

    return ExactSolution(
        game_name=game.name,
        root_value=float(rv),
        total_states=len(v_star),
        v_star=v_star,
        dist=dist,
        q_star=q_star,
        non_term_states=non_term,
        opt_reachable_nonterm=tuple(opt_vis),
        one_side_opt_nonterm=tuple(one_side),
    )


def verify_bellman(game: Game, sol: ExactSolution) -> int:
    """Assert exact terminal boundary, Bellman backup, and dist tie-break across every reachable state."""
    checked = 0
    for st, v_st in sol.v_star.items():
        tv = game.terminal_value(st)
        if tv is not None:
            assert v_st == float(tv), f"Terminal value mismatch {v_st} vs {tv} on {st}"
            assert sol.dist[st] == 0
            checked += 1
            continue
        acts = game.legal_actions(st)
        assert acts, f"Non-terminal state has empty legal_actions: {st}"
        child_pairs = [(-sol.v_star[game.step(st, a)], sol.dist[game.step(st, a)]) for a in acts]
        best_v = max(v for v, _ in child_pairs)
        assert best_v == v_st, f"Bellman value mismatch {best_v} vs {v_st}"
        ds = [d for v, d in child_pairs if v == best_v]
        exp_d = 1 + (min(ds) if best_v > 0.0 else max(ds))
        assert sol.dist[st] == exp_d, f"Distance mismatch {exp_d} vs {sol.dist[st]}"
        q_arr = sol.q_star[st]
        for a, (cv, _) in zip(acts, child_pairs):
            assert float(q_arr[a]) == cv
        checked += 1
    return checked


def plain_minimax_depth(game: Game, state, depth: int) -> float | None:
    """Depth-limited exact minimax returning exact value if every subtree finishes within `depth`, else None."""
    tv = game.terminal_value(state)
    if tv is not None:
        return float(tv)
    if depth <= 0:
        return None
    best = -2.0
    for a in game.legal_actions(state):
        cv = plain_minimax_depth(game, game.step(state, a), depth - 1)
        if cv is None:
            return None
        val = -float(cv)
        if val > best:
            best = val
    return best
