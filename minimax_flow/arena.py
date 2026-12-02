"""Head-to-head match arena and exact paired statistical tests for unsolved & solved games."""
from __future__ import annotations

import math
import numpy as np
import torch

from minimax_flow.games import Game
from minimax_flow.rust_bridge import can_use_rust, rust_free_energy_search_batch
from minimax_flow.search import free_energy_search_batch


# Exact two-sided Student-t 95% critical values for df = 1..30 (p = 0.025 tail)
_T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539,
    26: 2.055529, 27: 2.051831, 28: 2.048407, 29: 2.045230, 30: 2.042272,
}


def exact_paired_stats(baseline_vals: list[float], cand_vals: list[float]) -> dict[str, float]:
    """Compute paired summary statistics, 95% t-CI, and exact paired permutation p-value.

    Difference is defined as `baseline - cand` (positive => candidate lowered metric).
    """
    b = np.asarray(baseline_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    if b.shape != c.shape or b.ndim != 1 or len(b) == 0:
        raise ValueError("baseline_vals and cand_vals must be non-empty 1D lists of equal length")
    n = len(b)
    diff = b - c
    b_mean = float(np.mean(b))
    c_mean = float(np.mean(c))
    b_sd = float(np.std(b, ddof=1)) if n > 1 else 0.0
    c_sd = float(np.std(c, ddof=1)) if n > 1 else 0.0
    diff_mean = float(np.mean(diff))
    diff_sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    if n > 1:
        se = diff_sd / math.sqrt(n)
        t_stat = (diff_mean / se) if se > 0.0 else (0.0 if diff_mean == 0.0 else math.copysign(1e9, diff_mean))
        t_crit = _T_CRIT_95.get(n - 1, 1.959964)
        ci_half = t_crit * se
    else:
        t_stat = 0.0
        ci_half = 0.0

    if n <= 16:
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = np.arange(n, dtype=np.uint32)[None, :]
        signs = np.where(((idx >> bits) & 1) == 1, 1.0, -1.0)
        perm_means = np.abs(signs @ diff) / float(n)
        perm_p = float(np.mean(perm_means >= abs(diff_mean) - 1e-12))
    else:
        rng = np.random.default_rng(2026)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(20000, n))
        perm_means = np.abs(signs @ diff) / float(n)
        perm_p = float((1 + np.sum(perm_means >= abs(diff_mean) - 1e-12)) / (1 + len(perm_means)))

    return {
        "n": int(n),
        "baseline_mean": b_mean,
        "baseline_sd": b_sd,
        "cand_mean": c_mean,
        "cand_sd": c_sd,
        "diff_mean": diff_mean,
        "diff_sd": diff_sd,
        "ci95_low": diff_mean - ci_half,
        "ci95_high": diff_mean + ci_half,
        "t_stat": float(t_stat),
        "perm_p": perm_p,
        "drop_pct": float(diff_mean / max(b_mean, 1e-12) * 100.0),
    }


def generate_diverse_openings(
    game: Game,
    n_openings: int,
    *,
    plies: int = 4,
    seed: int = 2026,
) -> list[tuple[int, int]]:
    """Sample `n_openings` distinct non-terminal states reached after `plies` legal moves."""
    rng = np.random.default_rng(seed)
    seen: set[tuple[int, int]] = set()
    openings: list[tuple[int, int]] = []
    max_attempts = max(200, n_openings * 30)
    for _ in range(max_attempts):
        if len(openings) >= n_openings:
            break
        s = game.initial_state()
        ok = True
        for _ in range(plies):
            if game.terminal_value(s) is not None:
                ok = False
                break
            acts = game.legal_actions(s)
            if not acts:
                ok = False
                break
            s = game.step(s, int(acts[int(rng.integers(0, len(acts)))]))
        if ok and game.terminal_value(s) is None and s not in seen:
            seen.add(s)
            openings.append(s)
    if len(openings) < n_openings:
        raise RuntimeError(f"Could only generate {len(openings)}/{n_openings} distinct openings at plies={plies}")
    return openings


class RandomAgent:
    """Uniform random legal action selector."""

    def __init__(self, game: Game, *, seed: int = 0) -> None:
        self.game = game
        self.rng = np.random.default_rng(seed)

    def select_action(self, state: tuple[int, int]) -> int:
        acts = self.game.legal_actions(state)
        return int(acts[int(self.rng.integers(0, len(acts)))])


class AlphaBetaAgent:
    """Zero-heuristic negamax alpha-beta agent (exact terminal ±1000, depth-0 leaf = stone diff)."""

    def __init__(self, game: Game, *, depth: int = 3) -> None:
        self.game = game
        self.depth = depth
        self._memo: dict[tuple[tuple[int, int], int], float] = {}

    def _eval_leaf(self, state: tuple[int, int]) -> float:
        term = self.game.terminal_value(state)
        if term is not None:
            return 1000.0 * float(term)
        me, opp = state[0], state[1]
        return float(me.bit_count() - opp.bit_count())

    def _negamax(self, state: tuple[int, int], depth: int, alpha: float, beta: float) -> float:
        term = self.game.terminal_value(state)
        if term is not None:
            return 1000.0 * float(term)
        if depth <= 0:
            return self._eval_leaf(state)

        acts = self.game.legal_actions(state)
        best = -1e9
        for a in acts:
            val = -self._negamax(self.game.step(state, a), depth - 1, -beta, -alpha)
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    def select_action(self, state: tuple[int, int]) -> int:
        acts = self.game.legal_actions(state)
        if len(acts) == 1:
            return int(acts[0])
        best_a = int(acts[0])
        best_v = -1e9
        alpha = -1e9
        beta = 1e9
        for a in acts:
            val = -self._negamax(self.game.step(state, a), self.depth - 1, -beta, -alpha)
            if val > best_v:
                best_v = val
                best_a = int(a)
            if val > alpha:
                alpha = val
        return best_a


class PolicyAgent:
    """Neural policy agent (pure greedy `argmax(Q)` when `search_evals == 0`, else FE search)."""

    def __init__(
        self,
        game: Game,
        model: torch.nn.Module,
        device: torch.device,
        *,
        tau: float = 0.025,
        search_evals: int = 0,
    ) -> None:
        self.game = game
        self.model = model
        self.device = device
        self.tau = tau
        self.search_evals = search_evals
        self._cache: dict[tuple[int, int], int] = {}

    @torch.no_grad()
    def select_action(self, state: tuple[int, int]) -> int:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        acts = self.game.legal_actions(state)
        if len(acts) == 1:
            act = int(acts[0])
            self._cache[state] = act
            return act
        was_training = self.model.training
        self.model.eval()
        try:
            if self.search_evals > 0:
                search_fn = rust_free_energy_search_batch if can_use_rust(self.game) else free_energy_search_batch
                pis, _, _, _ = search_fn(
                    self.game, [state], self.model, self.device,
                    n_evals_per_root=self.search_evals,
                    leaves_per_step=4,
                    tau=self.tau,
                )
                act = int(np.argmax(pis[0]))
            else:
                tok = torch.from_numpy(self.game.encode_tokens(state)).unsqueeze(0).to(self.device)
                msk = torch.from_numpy(self.game.legal_mask(state)).unsqueeze(0).to(self.device)
                out = self.model(tok, msk, tau=self.tau)
                act = int(out["Q"].argmax(dim=-1).item())
        finally:
            self.model.train(was_training)
        self._cache[state] = act
        return act


def play_single_game(game: Game, start_state: tuple[int, int], p0_agent, p1_agent) -> float:
    """Play one complete game from `start_state`. Returns result from `p0_agent`'s perspective (+1/0/-1)."""
    state = start_state
    turn = 0  # 0 => p0_agent to move, 1 => p1_agent to move
    while True:
        term = game.terminal_value(state)
        if term is not None:
            v = float(term)
            return v if turn == 0 else -v
        agent = p0_agent if turn == 0 else p1_agent
        act = agent.select_action(state)
        state = game.step(state, act)
        turn ^= 1


def _paired_game_outcomes(
    game: Game,
    agent_a,
    agent_b,
    openings: list[tuple[int, int]],
    *,
    batched: bool = False,
    max_batch: int = 128,
) -> list[tuple[float, float]]:
    """Run paired A-first / B-first games sequentially or via lockstep batching."""
    if (
        batched
        and openings
        and callable(getattr(agent_a, "select_actions_batch", None))
        and callable(getattr(agent_b, "select_actions_batch", None))
    ):
        step = max(1, int(max_batch))
        n = len(openings)
        states = [s0 for s0 in openings for _ in (0, 1)]
        mover_is_a = [True, False] * n
        results_a: list[float] = [0.0] * (2 * n)
        active = list(range(2 * n))
        while active:
            next_active: list[int] = []
            for g in active:
                term = game.terminal_value(states[g])
                if term is not None:
                    v = float(term)
                    results_a[g] = v if mover_is_a[g] else -v
                else:
                    next_active.append(g)
            if not next_active:
                break
            for is_a_turn, ag, idxs in (
                (True, agent_a, [g for g in next_active if mover_is_a[g]]),
                (False, agent_b, [g for g in next_active if not mover_is_a[g]]),
            ):
                if idxs:
                    acts = ag.select_actions_batch([states[g] for g in idxs], max_batch=step)
                    for g, act in zip(idxs, acts):
                        states[g] = game.step(states[g], int(act))
                        mover_is_a[g] = not is_a_turn
            active = next_active
        return [(results_a[2 * i], results_a[2 * i + 1]) for i in range(n)]

    return [
        (play_single_game(game, s0, agent_a, agent_b), -play_single_game(game, s0, agent_b, agent_a))
        for s0 in openings
    ]


def collect_match_telemetry(agent_a, agent_b) -> dict[str, float | int | None]:
    """Read post-match search wallclock & evaluated NN row telemetry from paired agents."""
    wall_a = float(getattr(agent_a, "stats_wall_s", 0.0))
    wall_b = float(getattr(agent_b, "stats_wall_s", 0.0))
    return {
        "wall_s_a": wall_a,
        "wall_s_b": wall_b,
        "wall_ratio_a_over_b": (wall_a / wall_b) if wall_b > 0.0 else None,
        "nn_rows_a": int(getattr(agent_a, "stats_nn_rows", 0)),
        "nn_rows_b": int(getattr(agent_b, "stats_nn_rows", 0)),
    }


def play_paired_match(
    game: Game,
    agent_a,
    agent_b,
    openings: list[tuple[int, int]],
    *,
    batched: bool = False,
    max_batch: int = 128,
) -> dict[str, float]:
    """Color-balanced match: plays 2 games (A-first and B-first) from each opening in `openings`.

    By default (`batched=False`), runs sequential single-game execution. When
    `batched=True` and both agents expose `select_actions_batch`, runs lockstep
    batched evaluation: for stateless deterministic agents, `max_batch=1`
    matches sequential execution bit-for-bit, while `max_batch > 1` is
    deterministic and color-symmetric at fixed batch size up to IEEE-754 GEMM
    reduction order on near-tied policy or composite search scores.
    """
    wins_a = 0
    draws = 0
    losses_a = 0
    if hasattr(agent_a, "reset_stats") and callable(agent_a.reset_stats):
        agent_a.reset_stats()
    if agent_b is not agent_a and hasattr(agent_b, "reset_stats") and callable(agent_b.reset_stats):
        agent_b.reset_stats()
    opening_scores_a: list[float] = []
    opening_wdl_a: list[tuple[int, int, int]] = []
    for r1, r2 in _paired_game_outcomes(game, agent_a, agent_b, openings, batched=batched, max_batch=max_batch):
        w_p = d_p = l_p = 0
        if r1 > 0.5:
            wins_a += 1
            w_p += 1
            sc1 = 1.0
        elif r1 < -0.5:
            losses_a += 1
            l_p += 1
            sc1 = 0.0
        else:
            draws += 1
            d_p += 1
            sc1 = 0.5

        if r2 > 0.5:
            wins_a += 1
            w_p += 1
            sc2 = 1.0
        elif r2 < -0.5:
            losses_a += 1
            l_p += 1
            sc2 = 0.0
        else:
            draws += 1
            d_p += 1
            sc2 = 0.5
        opening_scores_a.append(0.5 * (sc1 + sc2))
        opening_wdl_a.append((w_p, d_p, l_p))

    games = wins_a + draws + losses_a
    score_a = (wins_a + 0.5 * draws) / max(1, games)
    if score_a <= 0.0:
        elo_diff = -400.0
    elif score_a >= 1.0:
        elo_diff = 400.0
    else:
        elo_diff = max(-400.0, min(400.0, 400.0 * math.log10(score_a / (1.0 - score_a))))
    return {
        "games": int(games),
        "wins_a": int(wins_a),
        "draws": int(draws),
        "losses_a": int(losses_a),
        "score_a": float(score_a),
        "elo_diff": float(elo_diff),
        "opening_scores_a": opening_scores_a,
        "opening_wdl_a": opening_wdl_a,
    }
