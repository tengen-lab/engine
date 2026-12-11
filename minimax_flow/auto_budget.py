"""Zero-threshold dual-50% automatic search budget escalation (idea-0044).

Two symmetric zero-sum gates anchored strictly at the 50% draw fixed point:
1. Longitudinal saturation: recent consecutive milestones fail to beat recent
   predecessors with 95% confidence (one-sided LCB95 <= 0.50).
2. Horizontal elasticity: on the exact same checkpoint weights, the next budget
   tier `M_next` on `_GUMBEL_SH_GRID_K16` beats `M_curr` in paired color-swapped
   matches with 95% confidence (paired LCB95 > 0.50).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Sequence

import torch

from minimax_flow.games import Game
from minimax_flow.idea30_kit import paired_stats_full, wilson_one_sided_lcb
from minimax_flow.pb_bvw import GumbelSearchAgent, _GUMBEL_SH_GRID_K16


def next_budget_on_grid(
    curr_evals: int,
    *,
    max_evals: int = 257,
    grid: Sequence[int] = _GUMBEL_SH_GRID_K16,
) -> int | None:
    """Return the smallest grid tier strictly greater than `curr_evals` and `<= max_evals`."""
    curr = int(curr_evals)
    cap = int(max_evals)
    if curr <= 0 or cap <= curr:
        return None
    for tier in sorted(int(x) for x in grid):
        if curr < tier <= cap:
            return tier
    return None


def evals_per_row_scale_factor(
    old_evals_full: int,
    new_evals_full: int,
    *,
    full_search_prob: float = 0.25,
    old_evals_fast: int = 1,
    new_evals_fast: int = 1,
) -> float:
    """Expected `rows_per_eval` ratio `(old_cost / new_cost)` when `n_evals_full` or `n_evals_fast` changes.

    Under playout-cap randomization with full-search rate `p`, each full-search
    root row consumes `M_full + ((1 - p) / p) * M_fast` evals on average
    (`M_full + 3 * M_fast` for `p = 0.25`). Multiplying historical EMA `actor_rows`
    by this factor instantaneously rescales `evalsPerRow` and `actor_rows_per_sec`
    without waiting ~10 shards for EMA decay.
    """
    if old_evals_full <= 0 or new_evals_full <= 0:
        raise ValueError(f"Budgets must be positive, got {old_evals_full} -> {new_evals_full}")
    if old_evals_fast < 1 or new_evals_fast < 1:
        raise ValueError(f"Fast budgets must be >= 1, got {old_evals_fast} -> {new_evals_fast}")
    p = float(full_search_prob)
    if not (0.0 < p <= 1.0):
        raise ValueError(f"full_search_prob must be in (0, 1], got {full_search_prob}")
    fast_ratio = (1.0 - p) / p
    return (float(old_evals_full) + fast_ratio * float(old_evals_fast)) / (
        float(new_evals_full) + fast_ratio * float(new_evals_fast)
    )


@dataclass(frozen=True)
class LongitudinalMilestone:
    """Aggregate H2H score of one milestone against strictly earlier milestones."""

    milestone: int
    games: int
    score: float
    lcb95: float | None = None

    def effective_lcb95(self) -> float:
        if self.lcb95 is not None:
            return float(self.lcb95)
        if self.games <= 0:
            return 0.0
        return float(wilson_one_sided_lcb(float(self.score) * float(self.games), int(self.games)))


@dataclass(frozen=True)
class LongitudinalCheck:
    saturated: bool
    consecutive_saturated: int
    evaluated_milestones: tuple[int, ...]
    recent_lcb95: tuple[float, ...]
    pooled_lcb95: float
    reason: str


def check_longitudinal_saturation(
    milestones: Sequence[LongitudinalMilestone],
    *,
    consecutive_k: int = 3,
    min_games: int = 16,
) -> LongitudinalCheck:
    """Gate 1: true iff the latest `consecutive_k` milestones all have LCB95 <= 0.50
    AND their pooled sufficient-statistic Wilson LCB95 <= 0.50."""
    k = int(consecutive_k)
    if k <= 0:
        raise ValueError(f"consecutive_k must be >= 1, got {consecutive_k}")
    eligible = [m for m in milestones if int(m.games) >= int(min_games)]
    eligible.sort(key=lambda m: int(m.milestone))
    if len(eligible) < k:
        return LongitudinalCheck(
            saturated=False,
            consecutive_saturated=0,
            evaluated_milestones=tuple(int(m.milestone) for m in eligible),
            recent_lcb95=tuple(m.effective_lcb95() for m in eligible),
            pooled_lcb95=1.0,
            reason=f"insufficient_milestones({len(eligible)}<{k})",
        )

    tail = eligible[-k:]
    lcbs = tuple(m.effective_lcb95() for m in tail)
    consec = 0
    for lcb in reversed(lcbs):
        if lcb <= 0.50:
            consec += 1
        else:
            break
    total_points = sum(float(m.score) * float(m.games) for m in tail)
    total_games = sum(int(m.games) for m in tail)
    pooled_lcb95 = float(wilson_one_sided_lcb(total_points, total_games))
    saturated = consec >= k and pooled_lcb95 <= 0.50
    reason = "saturated" if saturated else ("pooled_still_improving" if consec >= k else "still_improving")
    return LongitudinalCheck(
        saturated=saturated,
        consecutive_saturated=consec,
        evaluated_milestones=tuple(int(m.milestone) for m in tail),
        recent_lcb95=lcbs,
        pooled_lcb95=pooled_lcb95,
        reason=reason,
    )


def logistic_elo_diff(score: float) -> float:
    """Convert win rate in [0, 1] to logistic Elo difference (clipped at +/-999)."""
    s = float(score)
    if s <= 1e-6:
        return -999.0
    if s >= 1.0 - 1e-6:
        return 999.0
    return 400.0 * math.log10(s / (1.0 - s))


@dataclass(frozen=True)
class HorizontalCheck:
    promote: bool
    pairs: int
    games: int
    score: float
    elo_diff_logistic: float
    paired_se: float | None
    paired_lcb95: float | None
    paired_lcb95_conservative: float | None
    wilson_lcb95: float
    reason: str


def check_horizontal_elasticity(
    opening_scores: Sequence[float],
    *,
    min_pairs: int = 16,
) -> HorizontalCheck:
    """Gate 2: promote iff paired one-sided 95% LCB strictly exceeds 0.50."""
    scores = [float(x) for x in opening_scores]
    pairs = len(scores)
    games = 2 * pairs
    if pairs == 0:
        return HorizontalCheck(
            promote=False,
            pairs=0,
            games=0,
            score=0.5,
            elo_diff_logistic=0.0,
            paired_se=None,
            paired_lcb95=None,
            paired_lcb95_conservative=None,
            wilson_lcb95=0.0,
            reason="empty",
        )

    stats = paired_stats_full(scores)
    mean = float(stats["mean"])
    se = float(stats["paired_se"]) if stats["paired_se"] is not None else None
    lcb95 = float(stats["paired_lcb95"]) if stats["paired_lcb95"] is not None else None
    lcb95_cons = (
        float(stats["paired_lcb95_conservative"])
        if stats["paired_lcb95_conservative"] is not None
        else None
    )
    w_lcb95 = float(wilson_one_sided_lcb(mean * games, games))
    elo = logistic_elo_diff(mean)

    if pairs < int(min_pairs):
        return HorizontalCheck(
            promote=False,
            pairs=pairs,
            games=games,
            score=mean,
            elo_diff_logistic=elo,
            paired_se=se,
            paired_lcb95=lcb95,
            paired_lcb95_conservative=lcb95_cons,
            wilson_lcb95=w_lcb95,
            reason=f"insufficient_pairs({pairs}<{min_pairs})",
        )

    promote = lcb95 is not None and lcb95 > 0.50
    return HorizontalCheck(
        promote=promote,
        pairs=pairs,
        games=games,
        score=mean,
        elo_diff_logistic=elo,
        paired_se=se,
        paired_lcb95=lcb95,
        paired_lcb95_conservative=lcb95_cons,
        wilson_lcb95=w_lcb95,
        reason="elasticity_confirmed" if promote else "no_elasticity_gain",
    )


@dataclass
class _ProbeSlot:
    rule: str
    state: Any
    opening_len: int
    plies: int
    next_is_black: bool
    result: float | None = None


def _paired_next_is_black(game_name: str, pair_side: int, opening_len: int) -> bool:
    first = pair_side % 2 == 0
    return first if game_name == "go9" else (first == (opening_len % 2 == 0))


def _default_select_actions(agent: GumbelSearchAgent, states: list[Any], max_batch: int) -> list[int]:
    out: list[int] = []
    for i in range(0, len(states), max_batch):
        out.extend(int(a) for a in agent.select_actions_batch(states[i : i + max_batch]))
    return out


def run_budget_probe(
    game: Game,
    model: torch.nn.Module,
    device: torch.device,
    *,
    from_evals: int,
    to_evals: int,
    openings_by_rule: Sequence[tuple[str, Any, Sequence[Sequence[int]]]],
    min_pairs: int = 16,
    max_batch: int = 128,
    max_considered_actions: int = 16,
    use_proof_bounds: bool | None = None,
    select_actions_fn: Callable[[GumbelSearchAgent, list[Any], int], list[int]] | None = None,
    on_batch_done: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Run a same-model horizontal paired match (`to_evals` vs `from_evals`).

    Loads/holds only a single `model` in memory and creates two `GumbelSearchAgent`
    instances with different `budget_evals`. Returns complete paired statistics
    and the zero-threshold `promote` decision (`paired_lcb95 > 0.50`).
    """
    m_curr = int(from_evals)
    m_next = int(to_evals)
    k_width = int(max_considered_actions)
    if m_curr <= 0 or m_next <= 0 or m_next == m_curr:
        raise ValueError(f"Expected distinct positive budgets, got from={m_curr}, to={m_next}")
    if k_width < 2:
        raise ValueError(f"max_considered_actions must be >= 2, got {k_width}")

    started = perf_counter()
    proof = (game.name != "go9") if use_proof_bounds is None else bool(use_proof_bounds)
    agent_next = GumbelSearchAgent(
        game, model, device, budget_evals=m_next, max_considered_actions=k_width, use_proof_bounds=proof
    )
    agent_curr = GumbelSearchAgent(
        game, model, device, budget_evals=m_curr, max_considered_actions=k_width, use_proof_bounds=proof
    )
    selector = select_actions_fn or _default_select_actions

    slots: list[_ProbeSlot] = []
    active: list[_ProbeSlot] = []
    for rule, initial_state, openings in openings_by_rule:
        for opening in openings:
            state = initial_state
            for action in opening:
                state = game.step(state, int(action))
            term = game.terminal_value(state)
            for side in range(2):
                next_black = _paired_next_is_black(game.name, side, len(opening))
                slot = _ProbeSlot(
                    rule=str(rule),
                    state=state,
                    opening_len=len(opening),
                    plies=len(opening),
                    next_is_black=next_black,
                )
                if term is not None:
                    black_to_move = slot.plies % 2 == 0
                    slot.result = float(term if black_to_move == slot.next_is_black else -term)
                else:
                    active.append(slot)
                slots.append(slot)

    total_games = len(slots)
    done = total_games - len(active)
    while active:
        batch_next: list[_ProbeSlot] = []
        batch_curr: list[_ProbeSlot] = []
        for slot in active:
            next_turn = (slot.plies % 2 == 0) == slot.next_is_black
            (batch_next if next_turn else batch_curr).append(slot)
        active = []
        prev_done = done
        for agent, batch in ((agent_next, batch_next), (agent_curr, batch_curr)):
            if not batch:
                continue
            actions = selector(agent, [s.state for s in batch], int(max_batch))
            for slot, action in zip(batch, actions):
                slot.state = game.step(slot.state, int(action))
                slot.plies += 1
                term = game.terminal_value(slot.state)
                if term is None:
                    active.append(slot)
                else:
                    black_to_move = slot.plies % 2 == 0
                    slot.result = float(term if black_to_move == slot.next_is_black else -term)
                    done += 1
        if done != prev_done and on_batch_done is not None:
            on_batch_done(done, total_games, int(agent_next.stats_nn_rows + agent_curr.stats_nn_rows))

    points: list[float] = []
    lengths: list[int] = []
    by_rule_points: dict[str, list[float]] = {}
    for slot in slots:
        assert slot.result is not None
        pt = 1.0 if slot.result > 0.0 else (0.0 if slot.result < 0.0 else 0.5)
        points.append(pt)
        lengths.append(slot.plies - (slot.opening_len if game.name == "xiangqi" else 0))
        by_rule_points.setdefault(slot.rule, []).append(pt)

    opening_scores = [(a + b) / 2.0 for a, b in zip(points[::2], points[1::2])]
    check = check_horizontal_elasticity(opening_scores, min_pairs=min_pairs)

    by_rule: dict[str, dict[str, Any]] = {}
    if len(by_rule_points) > 1:
        for rule, r_pts in by_rule_points.items():
            r_open = [(a + b) / 2.0 for a, b in zip(r_pts[::2], r_pts[1::2])]
            r_chk = check_horizontal_elasticity(r_open, min_pairs=1)
            by_rule[rule] = {
                "games": len(r_pts),
                "pairs": len(r_open),
                "wins": r_pts.count(1.0),
                "draws": r_pts.count(0.5),
                "losses": r_pts.count(0.0),
                "score": r_chk.score,
                "elo_diff_logistic": r_chk.elo_diff_logistic,
                "paired_se": r_chk.paired_se,
                "paired_lcb95": r_chk.paired_lcb95,
            }

    out: dict[str, Any] = {
        "game": game.name,
        "from_evals": m_curr,
        "to_evals": m_next,
        "games": len(points),
        "pairs": len(opening_scores),
        "wins": points.count(1.0),
        "draws": points.count(0.5),
        "losses": points.count(0.0),
        "score": check.score,
        "elo_diff_logistic": check.elo_diff_logistic,
        "opening_scores": opening_scores,
        "paired_se": check.paired_se,
        "paired_lcb95": check.paired_lcb95,
        "paired_lcb95_normal": check.paired_lcb95,
        "paired_lcb95_conservative": check.paired_lcb95_conservative,
        "wilson_lcb95": check.wilson_lcb95,
        "mean_plies": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "nn_evals": int(agent_next.stats_nn_rows + agent_curr.stats_nn_rows),
        "promote": check.promote,
        "reason": check.reason,
        "seconds": perf_counter() - started,
    }
    if by_rule:
        out["by_rule"] = by_rule
    return out
