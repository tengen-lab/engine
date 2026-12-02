"""Composable declarative opening protocol engine (`OpeningSpec`) for arbitrary Gomoku/Renju
fair-opening ("pie rule") specifications built from 4 orthogonal game-theoretic primitives:

1. `PlaceStage`      - Place `count` stones (optional central box radius, RIF DB, or balanced choice)
2. `SwapStage`       - Decider may Stay, Swap colors, or (Swap2) AddTwo stones then re-offer swap
3. `DeclareNStage`   - Declarer inspects N-conditioned game values and picks optimal option count N
4. `MultiOfferStage` - Black proposes N D4-inequivalent legal moves; White selects the best for White

Any standard or custom tournament opening rule (FreeOpen, Swap1, Swap2, Swap2+, RIF-26, Yamaguchi,
Soosorv-N, Taraguchi-10, Sakata, etc.) is expressed declaratively as an `OpeningSpec(name, steps)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, Union
import numpy as np
import torch

from minimax_flow.gomoku_multirule import Gomoku15MultiRuleGame
from minimax_flow.pb_bvw import GumbelSearchAgent, _forward_model, gumbel_search_batch

try:
    import pgrm_core  # type: ignore
except ImportError:  # pragma: no cover
    pgrm_core = None  # type: ignore


class OpeningRule(IntEnum):
    FREEOPEN = 0
    SWAP1 = 1
    SWAP2 = 2
    RIF = 3
    YAMAGUCHI = 4
    SOOSORV8 = 5
    TARAGUCHI10 = 6


OPENING_RULE_NAMES: dict[OpeningRule, str] = {
    OpeningRule.FREEOPEN: "freeopen",
    OpeningRule.SWAP1: "swap1",
    OpeningRule.SWAP2: "swap2",
    OpeningRule.RIF: "rif",
    OpeningRule.YAMAGUCHI: "yamaguchi",
    OpeningRule.SOOSORV8: "soosorv8",
    OpeningRule.TARAGUCHI10: "taraguchi10",
}


@dataclass(frozen=True)
class PlaceStage:
    """Place `count` stones on the board within optional central box `(2*r+1)x(2*r+1)`."""

    count: int = 1
    box_radius: int | None = None
    balance_for_swap: bool = False
    use_rif_db: bool = False
    proposer: str = "mover"  # "mover" (alternating color owner) | "black" (current Black holder proposes all)
    strict_box: bool = True


@dataclass(frozen=True)
class SwapStage:
    """Color-swap opportunity; if `allow_add2=True` and `|V| <= swap2_margin`, decider may put 2 stones."""

    allow_add2: bool = False
    swap2_margin: float = 0.25
    add2_box_radius: int | None = None


@dataclass(frozen=True)
class DeclareNStage:
    """Declarer selects `N in [min_n, max_n]` so the N-option subgame value is closest to balanced."""

    min_n: int = 1
    max_n: int = 10
    offer_box_radius: int | None = None
    declarer_role: str = "prev_mover"  # "prev_mover" | "black" | "white" | "to_move"
    strict_count: bool = True


@dataclass(frozen=True)
class MultiOfferStage:
    """Black puts `N` D4-distinct legal 5th-move options (or Taraguchi dual-branch); White picks."""

    fixed_n: int | None = None
    box_radius: int | None = None
    strict_count: bool = True
    strict_box: bool = True
    taraguchi_single_box_radius: int | None = None


OpeningStage = Union[PlaceStage, SwapStage, DeclareNStage, MultiOfferStage]


@dataclass(frozen=True)
class OpeningSpec:
    """Declarative sequence of opening primitives defining any fair-opening protocol."""

    name: str
    steps: tuple[OpeningStage, ...]


def make_soosorv_n(max_n: int = 8) -> OpeningSpec:
    """Construct generalized Soosorv-N (`Soosorv-6`, `Soosorv-8`, `Soosorv-12`, ...) from primitives."""
    return OpeningSpec(
        name=f"soosorv{int(max_n)}",
        steps=(
            PlaceStage(count=3, use_rif_db=True),
            SwapStage(),
            PlaceStage(count=1, balance_for_swap=True),
            DeclareNStage(min_n=1, max_n=int(max_n), declarer_role="prev_mover"),
            SwapStage(),
            MultiOfferStage(),
        ),
    )


def make_yamaguchi(min_n: int = 1, max_n: int = 10) -> OpeningSpec:
    return OpeningSpec(
        name="yamaguchi",
        steps=(
            PlaceStage(count=3, use_rif_db=True),
            DeclareNStage(min_n=int(min_n), max_n=int(max_n), declarer_role="prev_mover"),
            SwapStage(),
            PlaceStage(count=1),
            MultiOfferStage(),
        ),
    )


def make_taraguchi_10(*, decider_option_n: int = 10) -> OpeningSpec:
    return OpeningSpec(
        name="taraguchi10",
        steps=(
            PlaceStage(count=1, box_radius=0),
            SwapStage(),
            PlaceStage(count=1, box_radius=1, balance_for_swap=True),
            SwapStage(),
            PlaceStage(count=1, box_radius=2, balance_for_swap=True),
            SwapStage(),
            PlaceStage(count=1, box_radius=3, balance_for_swap=True),
            SwapStage(),
            MultiOfferStage(
                fixed_n=int(decider_option_n),
                box_radius=None,
                taraguchi_single_box_radius=4,
            ),
        ),
    )


PRESET_OPENING_SPECS: dict[str, OpeningSpec] = {
    "freeopen": OpeningSpec(name="freeopen", steps=()),
    "swap1": OpeningSpec(
        name="swap1",
        steps=(PlaceStage(count=3, balance_for_swap=True, proposer="black"), SwapStage()),
    ),
    "swap2": OpeningSpec(
        name="swap2",
        steps=(PlaceStage(count=3, balance_for_swap=True, proposer="black"), SwapStage(allow_add2=True)),
    ),
    "swap2_plus": OpeningSpec(
        name="swap2_plus",
        steps=(
            PlaceStage(count=3, balance_for_swap=True, proposer="black"),
            SwapStage(allow_add2=True, swap2_margin=0.45),
        ),
    ),
    "rif": OpeningSpec(
        name="rif",
        steps=(
            PlaceStage(count=3, use_rif_db=True),
            SwapStage(),
            PlaceStage(count=1),
            MultiOfferStage(fixed_n=2),
        ),
    ),
    "yamaguchi": make_yamaguchi(1, 10),
    "soosorv8": make_soosorv_n(8),
    "taraguchi10": make_taraguchi_10(decider_option_n=10),
}


class OpeningEvaluator(Protocol):
    """Unified interface yielding root value `V(s)` in [-1, 1] and ranked `(act, Q)` candidates."""

    def evaluate(self, state: bytes) -> tuple[float, list[tuple[int, float]]]:
        ...


class GumbelOpeningEvaluator:
    """Search-backed evaluator wrapping a `GumbelSearchAgent` on `Gomoku15MultiRuleGame`."""

    def __init__(self, agent: GumbelSearchAgent, *, budget_evals: int | None = None) -> None:
        self.agent = agent
        self.game: Gomoku15MultiRuleGame = agent.game
        self.budget_evals = int(budget_evals) if budget_evals is not None else int(agent.budget_evals)

    @torch.no_grad()
    def evaluate(self, state: bytes) -> tuple[float, list[tuple[int, float]]]:
        term = self.game.terminal_value(state)
        if term is not None:
            return float(term), []
        legal = list(self.game.legal_actions(state))
        if not legal:
            return -1.0, []
        tok = torch.from_numpy(self.game.encode_tokens(state)).unsqueeze(0).to(self.agent.device)
        msk = torch.from_numpy(self.game.legal_mask(state)).unsqueeze(0).to(self.agent.device)
        r_it = getattr(self.agent.model, "adaptive_loop_root_iters", None)
        out = _forward_model(self.agent.model, tok, msk, tau=self.agent.tau, amp_dtype=self.agent.amp_dtype, n_iters=r_it)
        root_v = float(out["v"].item())
        root_lp = out["log_pi"].squeeze(0).float().cpu().numpy()

        if len(legal) == 1:
            tv1 = self.game.terminal_value(self.game.step(state, int(legal[0])))
            if tv1 is not None:
                return -float(tv1), [(int(legal[0]), float(root_lp[int(legal[0])]))]

        if self.budget_evals <= 1:
            if self.agent.use_proof_bounds and hasattr(self.game, "immediate_win") and self.game.immediate_win(state) is not None:
                wins = [
                    int(a)
                    for a in legal
                    if (self.game.terminal_value(self.game.step(state, int(a))) or 0.0) < -0.5
                ]
                if wins:
                    win_set = set(wins)
                    wins_sorted = sorted(wins, key=lambda a: -float(root_lp[a]))
                    rest_sorted = sorted((int(a) for a in legal if int(a) not in win_set), key=lambda a: -float(root_lp[a]))
                    ranked = [(a, float(root_lp[a])) for a in (wins_sorted + rest_sorted)]
                    return 1.0, ranked
            ranked = sorted(((int(a), float(root_lp[a])) for a in legal), key=lambda x: -x[1])
            return root_v, ranked

        _, pis, vmxs, _ = gumbel_search_batch(
            self.game,
            [state],
            self.agent.model,
            self.agent.device,
            n_evals_per_root=self.budget_evals,
            max_considered_actions=min(len(legal), max(4, self.agent.max_considered_actions)),
            tau_model=self.agent.tau,
            c_visit=self.agent.c_visit,
            c_scale=self.agent.c_scale,
            add_gumbel=False,
            use_proof_bounds=self.agent.use_proof_bounds,
            use_dag=self.agent.use_dag,
            amp_dtype=self.agent.amp_dtype,
            precomputed_root_out=out,
        )
        v_mix = float(vmxs[0])
        pi = pis[0]
        ranked = sorted(
            ((int(a), float(pi[a]) * 100.0 + float(root_lp[a])) for a in legal),
            key=lambda x: -x[1],
        )
        return v_mix, ranked

    @torch.no_grad()
    def batch_values(self, states: list[bytes]) -> list[float]:
        if not states:
            return []
        toks = torch.from_numpy(np.stack([self.game.encode_tokens(s) for s in states], axis=0)).to(self.agent.device)
        msks = torch.from_numpy(np.stack([self.game.legal_mask(s) for s in states], axis=0)).to(self.agent.device)
        r_it = getattr(self.agent.model, "adaptive_loop_root_iters", None)
        out = _forward_model(self.agent.model, toks, msks, tau=self.agent.tau, amp_dtype=self.agent.amp_dtype, n_iters=r_it)
        return [float(x) for x in out["v"].float().cpu().tolist()]


def canonical_rif_openings() -> list[list[int]]:
    assert pgrm_core is not None
    return [list(op) for op in pgrm_core.gomoku15_rif_openings()]


def legal_opening_candidates(
    state: bytes,
    op_rule: OpeningRule | int,
    *,
    dedup_sym: bool = True,
) -> list[int]:
    assert pgrm_core is not None
    return [int(a) for a in pgrm_core.gomoku15_legal_opening_candidates(state, int(op_rule), bool(dedup_sym))]


def _box_filter(moves: list[int], box_radius: int | None) -> list[int]:
    if box_radius is None:
        return moves
    r = int(box_radius)
    return [sq for sq in moves if abs(sq // 15 - 7) <= r and abs(sq % 15 - 7) <= r]


class OpeningController:
    """Executes ANY composable `OpeningSpec` or preset `OpeningRule` via `(V(s), Q(s, a))` search."""

    def __init__(self, game: Gomoku15MultiRuleGame | None = None) -> None:
        self.game = game or Gomoku15MultiRuleGame()

    @staticmethod
    def resolve_spec(
        op_rule: OpeningRule | OpeningSpec | str,
        *,
        yamaguchi_n: int | None = None,
        swap2_margin: float | None = None,
    ) -> OpeningSpec:
        if isinstance(op_rule, OpeningSpec):
            return op_rule
        if isinstance(op_rule, OpeningRule):
            name = OPENING_RULE_NAMES[op_rule]
        else:
            name = str(op_rule).lower()
        if name not in PRESET_OPENING_SPECS:
            raise ValueError(f"Unknown opening preset {op_rule!r}; pass custom OpeningSpec instead")
        spec = PRESET_OPENING_SPECS[name]
        if name == "yamaguchi" and yamaguchi_n is not None:
            n_val = int(yamaguchi_n)
            if n_val < 1:
                raise ValueError(f"yamaguchi_n must be >= 1, got {yamaguchi_n!r}")
            spec = OpeningSpec(
                name=f"yamaguchi_{n_val}",
                steps=(
                    PlaceStage(count=3, use_rif_db=True),
                    DeclareNStage(min_n=n_val, max_n=n_val, declarer_role="prev_mover"),
                    SwapStage(),
                    PlaceStage(count=1),
                    MultiOfferStage(fixed_n=n_val),
                ),
            )
        elif name == "swap2" and swap2_margin is not None:
            spec = OpeningSpec(
                name="swap2",
                steps=(
                    PlaceStage(count=3, balance_for_swap=True, proposer="black"),
                    SwapStage(allow_add2=True, swap2_margin=float(swap2_margin)),
                ),
            )
        return spec

    def _eval_states_batch(self, ev: OpeningEvaluator, states: list[bytes]) -> list[float]:
        if not states:
            return []
        vals: list[float] = [0.0] * len(states)
        non_term_idxs: list[int] = []
        non_term_states: list[bytes] = []
        for i, s in enumerate(states):
            tv = self.game.terminal_value(s)
            if tv is not None:
                vals[i] = float(tv)
            else:
                non_term_idxs.append(i)
                non_term_states.append(s)
        if non_term_states:
            if hasattr(ev, "batch_values"):
                preds = ev.batch_values(non_term_states)
            else:
                preds = [float(ev.evaluate(s)[0]) for s in non_term_states]
            for i, p in zip(non_term_idxs, preds):
                vals[i] = float(p)
        return vals

    def _ordered_distinct_candidates(
        self,
        ev: OpeningEvaluator,
        state: bytes,
        *,
        box_radius: int | None = None,
        strict_box: bool = True,
    ) -> list[int]:
        all_legal = list(self.game.legal_actions(state))
        if box_radius is not None:
            pool = _box_filter(all_legal, box_radius)
            if not pool:
                if strict_box:
                    raise ValueError(f"No legal moves inside opening box_radius={box_radius}")
                pool = all_legal
        else:
            pool = all_legal
        if not pool:
            raise ValueError("No legal moves remaining during opening protocol")
        pool_set = set(pool)
        _, ranked = ev.evaluate(state)
        ordered = [int(a) for a, _ in ranked if a in pool_set]
        for a in pool:
            if a not in ordered:
                ordered.append(int(a))
        distinct = self.game.filter_symmetry_moves(state, ordered)
        return [int(a) for a in (distinct or ordered)]

    def decide_swap(self, eval_decider: OpeningEvaluator, state: bytes) -> bool:
        v_to_move, _ = eval_decider.evaluate(state)
        return float(v_to_move) < 0.0

    def propose_initial_three(
        self,
        eval_p1: OpeningEvaluator,
        rule: int,
        op_rule: OpeningRule | OpeningSpec | str = OpeningRule.RIF,
        *,
        box_radius: int | None = None,
        strict_box: bool = True,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        spec = self.resolve_spec(op_rule)
        for stg in spec.steps:
            if isinstance(stg, PlaceStage) and stg.use_rif_db:
                rif = canonical_rif_openings()
                eff_box = box_radius if box_radius is not None else stg.box_radius
                eff_strict = strict_box if box_radius is not None else stg.strict_box
                if eff_box is not None:
                    rif = [op for op in rif if len(_box_filter(op, eff_box)) == len(op)]
                    if not rif:
                        if eff_strict:
                            raise ValueError(f"No canonical RIF opening fits inside box_radius={eff_box}")
                        rif = canonical_rif_openings()
                if hasattr(eval_p1, "batch_values"):
                    sts = [self.game.state_from_moves(rule, op) for op in rif]
                    vals = eval_p1.batch_values(sts)
                    pool = [op for op, _ in sorted(zip(rif, vals), key=lambda kv: abs(kv[1]))[:6]]
                else:
                    pool = rif
                idx = int(rng.integers(0, len(pool))) if rng is not None else 0
                return list(pool[idx])
        return self._place_stones(
            self.game.initial_state(rule),
            {1: eval_p1, 2: eval_p1},
            1,
            2,
            count=3,
            box_radius=None,
            balance_for_swap=True,
            proposer="black",
            strict_box=True,
            rng=rng,
        )[0]

    def _place_stones(
        self,
        st: bytes,
        eval_map: dict[int, OpeningEvaluator],
        p_black: int,
        p_white: int,
        *,
        count: int,
        box_radius: int | None,
        balance_for_swap: bool,
        proposer: str = "mover",
        strict_box: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[int], bytes]:
        if proposer == "black" and count == 3 and balance_for_swap and hasattr(eval_map[p_black], "batch_values"):
            ev = eval_map[p_black]
            c1 = self._ordered_distinct_candidates(ev, st, box_radius=box_radius, strict_box=strict_box)[:4]
            triples: list[tuple[int, int, int, bytes]] = []
            for m1 in c1:
                s1 = self.game.step(st, m1)
                if self.game.terminal_value(s1) is not None:
                    continue
                c2 = self._ordered_distinct_candidates(ev, s1, box_radius=box_radius, strict_box=strict_box)[:4]
                for m2 in c2:
                    s2 = self.game.step(s1, m2)
                    if self.game.terminal_value(s2) is not None:
                        continue
                    c3 = self._ordered_distinct_candidates(ev, s2, box_radius=box_radius, strict_box=strict_box)[:4]
                    for m3 in c3:
                        s3 = self.game.step(s2, m3)
                        if self.game.terminal_value(s3) is None:
                            triples.append((m1, m2, m3, s3))
            if triples:
                vals = self._eval_states_batch(ev, [t[3] for t in triples])
                ranked_t = sorted(zip(triples, vals), key=lambda kv: abs(kv[1]))
                pick_pool = ranked_t[: min(4, len(ranked_t))]
                idx = int(rng.integers(0, len(pick_pool))) if rng is not None else 0
                m1, m2, m3, s3 = pick_pool[idx][0]
                return [int(m1), int(m2), int(m3)], s3

        placed: list[int] = []
        for _ in range(count):
            if proposer == "black":
                mover = p_black
            else:
                mover = p_black if (self.game.state_to_move(st) == 1) else p_white
            ev = eval_map[mover]
            ordered = self._ordered_distinct_candidates(ev, st, box_radius=box_radius, strict_box=strict_box)
            if balance_for_swap and len(ordered) > 1 and hasattr(ev, "batch_values"):
                top_pool = ordered[: min(len(ordered), 8)]
                children = [self.game.step(st, a) for a in top_pool]
                valid_pairs = [(a, ch) for a, ch in zip(top_pool, children) if self.game.terminal_value(ch) is None]
                if valid_pairs:
                    vals = self._eval_states_batch(ev, [ch for _, ch in valid_pairs])
                    ranked_bal = sorted(zip([a for a, _ in valid_pairs], vals), key=lambda kv: abs(kv[1]))
                    pick_pool = [a for a, _ in ranked_bal[: min(3, len(ranked_bal))]]
                    mv = int(pick_pool[int(rng.integers(0, len(pick_pool)))]) if (rng is not None and len(placed) == 0) else int(ranked_bal[0][0])
                    placed.append(mv)
                    st = self.game.step(st, mv)
                    continue
            mv = int(ordered[0])
            placed.append(mv)
            st = self.game.step(st, mv)
        return placed, st

    def propose_swap2_add2(
        self,
        eval_p2: OpeningEvaluator,
        state3: bytes,
        *,
        box_radius: int | None = None,
        top_w: int = 4,
        top_b: int = 4,
        strict_box: bool = True,
    ) -> tuple[int, int, float]:
        w_cands = self._ordered_distinct_candidates(eval_p2, state3, box_radius=box_radius, strict_box=strict_box)[:top_w]

        pairs: list[tuple[int, int]] = []
        leaf_states: list[bytes] = []
        for w4 in w_cands:
            s4 = self.game.step(state3, w4)
            if self.game.terminal_value(s4) is not None:
                continue
            b_cands = self._ordered_distinct_candidates(eval_p2, s4, box_radius=box_radius, strict_box=strict_box)[:top_b]
            for b5 in b_cands:
                s5 = self.game.step(s4, b5)
                if self.game.terminal_value(s5) is None:
                    pairs.append((int(w4), int(b5)))
                    leaf_states.append(s5)

        if not pairs:
            legal = self.game.legal_actions(state3)
            if len(legal) < 2:
                raise ValueError("Insufficient legal moves for Swap2 add2")
            return int(legal[0]), int(legal[1]), 0.0
        vals = self._eval_states_batch(eval_p2, leaf_states)
        best_i = min(range(len(pairs)), key=lambda i: abs(vals[i]))
        return pairs[best_i][0], pairs[best_i][1], float(vals[best_i])

    def _eval_black_fifth_offers(
        self,
        ev: OpeningEvaluator,
        st_black: bytes,
        pool_n: int,
        *,
        box_radius: int | None = None,
        strict_box: bool = True,
    ) -> tuple[list[int], list[tuple[int, float]]]:
        """Rank Black's 5th-move candidates on a unified horizon `max(2 * pool_n, 24)`."""
        distinct = self._ordered_distinct_candidates(
            ev,
            st_black,
            box_radius=box_radius,
            strict_box=strict_box,
        )
        eval_limit = min(len(distinct), max(int(pool_n) * 2, 24))
        pool = distinct[:eval_limit]
        leaves = [self.game.step(st_black, a) for a in pool]
        vals_w = self._eval_states_batch(ev, leaves)
        ranked = sorted(zip(pool, (float(v) for v in vals_w)), key=lambda kv: kv[1])
        return distinct, [(int(a), float(vw)) for a, vw in ranked]

    def _black_offer_white_values(
        self,
        ev: OpeningEvaluator,
        st_black: bytes,
        min_eval_cands: int,
        *,
        pool_n: int | None = None,
        offer_box_radius: int | None = None,
        strict_box: bool = True,
    ) -> list[float]:
        """Return sorted ascending `V_white(step(st_black, b5))` for Black's D4-distinct candidate moves."""
        eff_pool_n = max(int(min_eval_cands), int(pool_n or 0))
        _, ranked = self._eval_black_fifth_offers(
            ev,
            st_black,
            eff_pool_n,
            box_radius=offer_box_radius,
            strict_box=strict_box,
        )
        return [vw for _, vw in ranked]

    def _best_w4_and_series_for_white(
        self,
        ev: OpeningEvaluator,
        state_now: bytes,
        max_n: int,
        *,
        pool_n: int | None = None,
        offer_box_radius: int | None = None,
        w4_box_radius: int | None = None,
        top_w4: int = 8,
        strict_box: bool = True,
        w4_strict_box: bool = True,
    ) -> tuple[list[float], dict[int, int]]:
        hi = max(1, int(max_n))
        eff_pool_n = max(hi, int(pool_n or 0))
        cands_w4 = self._ordered_distinct_candidates(
            ev,
            state_now,
            box_radius=w4_box_radius,
            strict_box=w4_strict_box,
        )[: max(1, int(top_w4))]
        per_w4: list[tuple[int, list[float]]] = []
        for w4 in cands_w4:
            s4 = self.game.step(state_now, w4)
            tv4 = self.game.terminal_value(s4)
            if tv4 is not None:
                per_w4.append((int(w4), [-float(tv4)] * hi))
                continue
            sorted_vw = self._black_offer_white_values(
                ev,
                s4,
                hi,
                pool_n=eff_pool_n,
                offer_box_radius=offer_box_radius,
                strict_box=strict_box,
            )
            per_w4.append((int(w4), [float(v_w) for v_w in sorted_vw[:hi]]))

        max_len = min(hi, min((len(s) for _, s in per_w4), default=0))
        if max_len <= 0:
            v_fallback, _ = ev.evaluate(state_now)
            fb_mv = int(cands_w4[0]) if cands_w4 else int(self.game.legal_actions(state_now)[0])
            return [float(v_fallback)], {1: fb_mv}

        series: list[float] = []
        best_w4_by_n: dict[int, int] = {}
        for idx in range(max_len):
            best_mv, best_val = per_w4[0][0], per_w4[0][1][idx]
            for mv, s_vals in per_w4[1:]:
                if s_vals[idx] > best_val:
                    best_val = s_vals[idx]
                    best_mv = mv
            series.append(float(best_val))
            best_w4_by_n[idx + 1] = int(best_mv)
        return series, best_w4_by_n

    @staticmethod
    def _upcoming_offer_boxes(
        steps_after: tuple[OpeningStage, ...],
        declared_offer_box: int | None,
    ) -> tuple[int | None, bool, int | None, bool]:
        w4_box: int | None = None
        w4_strict: bool = True
        off_box: int | None = declared_offer_box
        off_strict: bool = True
        for s in steps_after:
            if isinstance(s, PlaceStage) and w4_box is None and not s.use_rif_db and s.count == 1:
                w4_box = s.box_radius
                w4_strict = bool(s.strict_box)
            elif isinstance(s, MultiOfferStage):
                if s.box_radius is not None:
                    off_box = s.box_radius
                    off_strict = bool(s.strict_box)
                break
        return w4_box, w4_strict, off_box, off_strict

    def _eval_n_conditioned_series(
        self,
        ev: OpeningEvaluator,
        state_now: bytes,
        max_n: int,
        *,
        pool_n: int | None = None,
        offer_box_radius: int | None = None,
        w4_box_radius: int | None = None,
        top_w4: int = 8,
        strict_box: bool = True,
        w4_strict_box: bool = True,
    ) -> list[float]:
        """Compute `to_move` minimax values for `N = 1 .. k` (k <= max_n) under N-choice 5th move."""
        hi = max(1, int(max_n))
        to_move = self.game.state_to_move(state_now)
        if to_move == 1:
            sorted_vw = self._black_offer_white_values(
                ev,
                state_now,
                hi,
                pool_n=pool_n,
                offer_box_radius=offer_box_radius,
                strict_box=strict_box,
            )
            return [-float(v_w) for v_w in sorted_vw[:hi]]

        series, _ = self._best_w4_and_series_for_white(
            ev,
            state_now,
            hi,
            pool_n=pool_n,
            offer_box_radius=offer_box_radius,
            w4_box_radius=w4_box_radius,
            top_w4=top_w4,
            strict_box=strict_box,
            w4_strict_box=w4_strict_box,
        )
        return series

    def declare_n(
        self,
        eval_declarer: OpeningEvaluator,
        state_now: bytes,
        min_n: int,
        max_n: int,
        *,
        box_radius: int | None = None,
        w4_box_radius: int | None = None,
        strict_count: bool = True,
        strict_box: bool = True,
        w4_strict_box: bool = True,
    ) -> int:
        """Choose `N in [min_n, max_n]` so the N-option subgame value `V(s | N)` is closest to 0."""
        lo = max(1, int(min_n))
        hi = max(lo, int(max_n))
        series = self._eval_n_conditioned_series(
            eval_declarer,
            state_now,
            hi,
            pool_n=hi,
            offer_box_radius=box_radius,
            w4_box_radius=w4_box_radius,
            strict_box=strict_box,
            w4_strict_box=w4_strict_box,
        )
        if len(series) < lo:
            if strict_count:
                raise ValueError(
                    f"DeclareNStage requires min_n={lo}, but only {len(series)} D4-distinct options exist"
                )
            return max(1, len(series))
        if lo == hi:
            return lo
        best_n = lo
        best_abs = float("inf")
        for n_cand in range(lo, min(hi, len(series)) + 1):
            v_nth = abs(series[n_cand - 1])
            if v_nth < best_abs:
                best_abs = v_nth
                best_n = n_cand
        return best_n

    def propose_fifth_options(
        self,
        eval_black: OpeningEvaluator,
        state_before_offer: bytes,
        n_options: int,
        *,
        pool_n: int | None = None,
        box_radius: int | None = None,
        op_rule: OpeningRule | None = None,
        strict_count: bool = True,
        strict_box: bool = True,
    ) -> list[int]:
        del op_rule  # Legacy unused parameter; box constraints follow stage/arg `box_radius` only.
        n_opt = max(1, int(n_options))
        distinct, ranked = self._eval_black_fifth_offers(
            eval_black,
            state_before_offer,
            max(n_opt, int(pool_n or 0)),
            box_radius=box_radius,
            strict_box=strict_box,
        )
        if strict_count and len(distinct) < n_opt:
            raise ValueError(
                f"Requested n_options={n_opt}, but only {len(distinct)} D4-distinct legal moves exist"
            )
        if len(distinct) > n_opt:
            return [int(a) for a, _ in ranked[:n_opt]]
        return [int(a) for a in distinct[:n_opt]]

    def select_fifth_option(
        self,
        eval_chooser: OpeningEvaluator,
        state_before_offer: bytes,
        options: list[int],
    ) -> int:
        assert len(options) >= 1
        if len(options) == 1:
            return int(options[0])
        leaves = [self.game.step(state_before_offer, a) for a in options]
        vals = self._eval_states_batch(eval_chooser, leaves)
        best_i = max(range(len(options)), key=lambda i: vals[i])
        return int(options[best_i])

    def run_opening(
        self,
        *,
        rule: int,
        op_rule: OpeningRule | OpeningSpec | str,
        eval_p1: OpeningEvaluator,
        eval_p2: OpeningEvaluator,
        yamaguchi_n: int | None = None,
        swap2_margin: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[bytes, int, list[int], dict]:
        """Interpret any `OpeningSpec` or preset `OpeningRule` cleanly using unified search evaluations."""
        spec = self.resolve_spec(op_rule, yamaguchi_n=yamaguchi_n, swap2_margin=swap2_margin)
        info: dict = {"op_rule": spec.name, "rule": int(rule), "swaps": 0}
        st = self.game.initial_state(rule)
        moves: list[int] = []
        p_black, p_white = 1, 2
        eval_map = {1: eval_p1, 2: eval_p2}
        declared_n: int | None = None
        declared_pool_n: int | None = None
        declared_offer_box_radius: int | None = None
        swapped_since_place = False

        for stg_idx, stg in enumerate(spec.steps):
            if isinstance(stg, PlaceStage):
                if stg.use_rif_db and self.game.piece_count(st) == 0 and stg.count == 3:
                    m3 = self.propose_initial_three(
                        eval_map[p_black],
                        rule,
                        spec,
                        box_radius=stg.box_radius,
                        strict_box=stg.strict_box,
                        rng=rng,
                    )
                    for mv in m3:
                        st = self.game.step(st, mv)
                    moves.extend(m3)
                elif (
                    not stg.use_rif_db
                    and stg.count == 1
                    and declared_n is not None
                    and self.game.state_to_move(st) == 2
                    and not stg.balance_for_swap
                    and stg.proposer == "mover"
                ):
                    _, _, off_box, off_strict = self._upcoming_offer_boxes(
                        spec.steps[stg_idx + 1 :], declared_offer_box_radius
                    )
                    _, best_w4_map = self._best_w4_and_series_for_white(
                        eval_map[p_white],
                        st,
                        declared_n,
                        pool_n=declared_pool_n,
                        offer_box_radius=off_box,
                        w4_box_radius=stg.box_radius,
                        strict_box=off_strict,
                        w4_strict_box=stg.strict_box,
                    )
                    mv = int(best_w4_map[min(declared_n, max(best_w4_map))])
                    st = self.game.step(st, mv)
                    moves.append(mv)
                else:
                    placed, st = self._place_stones(
                        st,
                        eval_map,
                        p_black,
                        p_white,
                        count=stg.count,
                        box_radius=stg.box_radius,
                        balance_for_swap=stg.balance_for_swap,
                        proposer=stg.proposer,
                        strict_box=stg.strict_box,
                        rng=rng,
                    )
                    moves.extend(placed)
                swapped_since_place = False

            elif isinstance(stg, SwapStage):
                to_move = self.game.state_to_move(st)
                decider_id = p_white if to_move == 2 else p_black
                other_id = p_black if to_move == 2 else p_white
                if declared_n is not None:
                    w4_box, w4_strict, off_box, off_strict = self._upcoming_offer_boxes(
                        spec.steps[stg_idx + 1 :], declared_offer_box_radius
                    )
                    series = self._eval_n_conditioned_series(
                        eval_map[decider_id],
                        st,
                        declared_n,
                        pool_n=declared_pool_n,
                        offer_box_radius=off_box,
                        w4_box_radius=w4_box,
                        strict_box=off_strict,
                        w4_strict_box=w4_strict,
                    )
                    v_to_move = float(series[min(declared_n, len(series)) - 1])
                else:
                    v_raw, _ = eval_map[decider_id].evaluate(st)
                    v_to_move = float(v_raw)

                if stg.allow_add2 and abs(v_to_move) <= stg.swap2_margin:
                    w4, b5, _ = self.propose_swap2_add2(
                        eval_map[decider_id],
                        st,
                        box_radius=stg.add2_box_radius,
                    )
                    moves.extend([w4, b5])
                    st = self.game.step(self.game.step(st, w4), b5)
                    v5, _ = eval_map[other_id].evaluate(st)
                    info["swap2_branch"] = "add_two"
                    if float(v5) > 0.0:
                        p_black, p_white = p_white, p_black
                        info["swaps"] += 1
                    swapped_since_place = False
                elif v_to_move < 0.0:
                    p_black, p_white = p_white, p_black
                    info["swaps"] += 1
                    info["swap_branch"] = "swap"
                    swapped_since_place = True
                else:
                    info["swap_branch"] = "stay"
                    swapped_since_place = False

            elif isinstance(stg, DeclareNStage):
                to_move = self.game.state_to_move(st)
                if stg.declarer_role == "prev_mover":
                    declarer_id = p_black if to_move == 2 else p_white
                elif stg.declarer_role == "black":
                    declarer_id = p_black
                elif stg.declarer_role == "white":
                    declarer_id = p_white
                elif stg.declarer_role == "to_move":
                    declarer_id = p_black if to_move == 1 else p_white
                else:
                    raise ValueError(f"Unsupported declarer_role={stg.declarer_role!r}")

                w4_box, w4_strict, off_box, off_strict = self._upcoming_offer_boxes(
                    spec.steps[stg_idx + 1 :], stg.offer_box_radius
                )
                declared_n = self.declare_n(
                    eval_map[declarer_id],
                    st,
                    stg.min_n,
                    stg.max_n,
                    box_radius=off_box,
                    w4_box_radius=w4_box,
                    strict_count=stg.strict_count,
                    strict_box=off_strict,
                    w4_strict_box=w4_strict,
                )
                declared_pool_n = max(int(stg.max_n), int(declared_n))
                declared_offer_box_radius = off_box
                info["declared_n"] = int(declared_n)

            elif isinstance(stg, MultiOfferStage):
                n_opt = int(stg.fixed_n) if stg.fixed_n is not None else int(declared_n or 2)
                to_move = self.game.state_to_move(st)
                offerer_id = p_black if to_move == 1 else p_white
                chooser_id = p_white if to_move == 1 else p_black
                ev_offerer = eval_map[offerer_id]
                ev_chooser = eval_map[chooser_id]

                if stg.taraguchi_single_box_radius is not None:
                    box_cands = self._ordered_distinct_candidates(
                        ev_offerer,
                        st,
                        box_radius=stg.taraguchi_single_box_radius,
                        strict_box=stg.strict_box,
                    )
                    vals_a = self._eval_states_batch(ev_offerer, [self.game.step(st, a) for a in box_cands])
                    best_a_i = min(range(len(box_cands)), key=lambda i: abs(vals_a[i]))
                    a_single = int(box_cands[best_a_i])
                    u_a = -abs(float(vals_a[best_a_i]))

                    if swapped_since_place:
                        # Under RIF Taraguchi-10, swapping after stone 4 commits new Black to the single 9x9 branch.
                        use_single = True
                        opts_b = []
                    else:
                        all_full_distinct = self._ordered_distinct_candidates(ev_offerer, st, box_radius=None, strict_box=True)
                        if len(all_full_distinct) >= n_opt:
                            opts_b = self.propose_fifth_options(
                                ev_offerer,
                                st,
                                n_opt,
                                pool_n=declared_pool_n,
                                box_radius=None,
                                strict_count=stg.strict_count,
                                strict_box=stg.strict_box,
                            )
                            vals_b = self._eval_states_batch(ev_offerer, [self.game.step(st, a) for a in opts_b])
                            u_b = -float(max(vals_b))
                        else:
                            opts_b = []
                            u_b = -float("inf")
                        use_single = (u_a > u_b) or (not opts_b)

                    if use_single:
                        st = self.game.step(st, a_single)
                        moves.append(a_single)
                        v_final, _ = ev_chooser.evaluate(st)
                        if float(v_final) < 0.0:
                            p_black, p_white = p_white, p_black
                            info["swaps"] += 1
                            info["taraguchi_final_swap"] = True
                        else:
                            info["taraguchi_final_swap"] = False
                        info["taraguchi_branch"] = "single_9x9_swap"
                        info["fifth_options"] = 1
                    else:
                        chosen = self.select_fifth_option(ev_chooser, st, opts_b)
                        moves.append(chosen)
                        st = self.game.step(st, chosen)
                        info["taraguchi_branch"] = "ten_offer"
                        info["fifth_options"] = len(opts_b)
                else:
                    eff_box = stg.box_radius if stg.box_radius is not None else declared_offer_box_radius
                    opts = self.propose_fifth_options(
                        ev_offerer,
                        st,
                        n_opt,
                        pool_n=declared_pool_n,
                        box_radius=eff_box,
                        strict_count=stg.strict_count,
                        strict_box=stg.strict_box,
                    )
                    chosen = self.select_fifth_option(ev_chooser, st, opts)
                    moves.append(chosen)
                    st = self.game.step(st, chosen)
                    info["fifth_options"] = len(opts)

                declared_n = None
                declared_pool_n = None
                declared_offer_box_radius = None
                swapped_since_place = False

        return st, p_black, moves, info
