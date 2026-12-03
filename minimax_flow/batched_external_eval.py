"""Batched concurrent external-engine evaluators (Pikafish UCI & Rapfi Gomocup)."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Callable, Iterator

import minimax_flow.games  # noqa: F401
from minimax_flow.gomoku_external import RapfiGomocupPlayer
from minimax_flow.gomoku_multirule import Gomoku15MultiRuleGame
from minimax_flow.idea30_kit import paired_stats_full
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_external import PikafishUCIPlayer

_RAPFI_RULE_MAP: dict[int, int] = {0: 0, 1: 1, 2: 4}
_MAX_XIANGQI_PLIES = 20000


def _select_agent_actions(agent, states: list, *, max_batch: int) -> list[int]:
    """Select deterministic actions for `states`, batching across GPU trees when supported."""
    if not states:
        return []
    if hasattr(agent, "select_actions_batch"):
        return [int(a) for a in agent.select_actions_batch(states, max_batch=max(1, int(max_batch)))]
    return [int(agent.select_action(st)) for st in states]


@contextmanager
def _spawn_player_pool(factory: Callable[[], object], count: int) -> Iterator[list]:
    """Spawn `count` engine player instances and guarantee cleanup even on partial construction failure."""
    players: list = []
    try:
        for _ in range(max(0, int(count))):
            players.append(factory())
        yield players
    finally:
        for p in players:
            try:
                p.close()
            except Exception:
                pass


def _finalize_opening_pair_scores(pair_results: list[list[tuple | None]]) -> list[float]:
    scores: list[float] = []
    for pair in pair_results:
        r0, r1 = pair
        if r0 is None or r1 is None:
            raise RuntimeError("Incomplete paired opening result during concurrent evaluation")
        scores.append((float(r0[0]) + float(r1[0])) / 2.0)
    return scores


@dataclass
class _XQSlot:
    slot_id: int
    op_idx: int
    side_idx: int
    agent_is_first: bool
    agent_is_red: bool
    st: bytes
    hist_uci: list[str]
    hist_acts: list[int]
    plies: int
    turn_is_agent: bool


@dataclass
class _GomokuSlot:
    slot_id: int
    op_idx: int
    side_idx: int
    our_first: bool
    state: bytes
    hist: list[int]
    seq: list[str]
    our_turn: bool
    board_sent: bool
    last_our_act: int | None = None


def play_paired_pikafish_openings_batched(
    agent,
    openings_moves: list[list[str]],
    *,
    player_factory: Callable[[], PikafishUCIPlayer] | None = None,
    binary_path: str | Path | None = None,
    work_dir: str | Path | None = None,
    nodes: int = 500,
    threads: int = 1,
    hash_mb: int = 16,
    eval_file: str | Path | None = None,
    cmd_timeout: float = 30.0,
    opening_seed: int = 2040,
    eval_max_moves: int = 0,
    max_workers: int = 16,
    max_batch: int = 64,
    games_out: list[dict] | None = None,
) -> dict:
    """Concurrent batched equivalent of `play_paired_pikafish_openings` with 1-to-1 engine slot pinning."""
    del opening_seed
    if player_factory is None:
        if binary_path is None:
            raise ValueError("Either player_factory or binary_path must be specified for Pikafish eval")
        bin_p = Path(binary_path)

        def _default_factory() -> PikafishUCIPlayer:
            return PikafishUCIPlayer(
                binary_path=bin_p,
                work_dir=work_dir,
                nodes=int(nodes),
                threads=int(threads),
                hash_mb=int(hash_mb),
                eval_file=eval_file,
                cmd_timeout=float(cmd_timeout),
            )

        player_factory = _default_factory

    if hasattr(agent, "reset_stats"):
        agent.reset_stats()
    if hasattr(agent, "_cache") and isinstance(agent._cache, dict):
        agent._cache.clear()

    eval_game = XiangqiGame(max_moves=int(eval_max_moves))
    has_agent_game_mm = hasattr(agent, "game") and hasattr(agent.game, "max_moves")
    orig_agent_mm = int(agent.game.max_moves) if has_agent_game_mm else None

    prepared: list[tuple[bytes, int, list[str], list[int]]] = []
    for op_uci in openings_moves:
        base_state = eval_game.initial_state()
        base_actions = []
        for mv_str in op_uci:
            act = eval_game.uci_to_action(base_state, mv_str)
            base_actions.append(act)
            base_state = eval_game.step(base_state, act)
            if eval_game.terminal_value(base_state) is not None:
                raise ValueError(f"Opening {op_uci!r} is already terminal")
        base_stm = int(eval_game.state_info(base_state)[0])  # 0=Red, 1=Black
        prepared.append((base_state, base_stm, [str(m) for m in op_uci], base_actions))

    records = {}
    pair_results: list[list[tuple[float, int, bool, bool] | None]] = [[None, None] for _ in prepared]

    try:
        if has_agent_game_mm:
            agent.game.max_moves = int(eval_max_moves)

        if not prepared:
            p_empty = paired_stats_full([])
            return {
                "games": 0,
                "pairs": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "score": 0.0,
                "score_first": 0.0,
                "score_second": 0.0,
                "score_red": 0.0,
                "score_black": 0.0,
                "elo_diff": 0.0,
                "mean_plies": 0.0,
                "opening_scores": [],
                "paired_se": p_empty["paired_se"],
                "paired_lcb95": p_empty["paired_lcb95"],
                "paired_lcb95_normal": p_empty["paired_lcb95_normal"],
                "paired_lcb95_conservative": p_empty["paired_lcb95_conservative"],
            }

        queue: deque[tuple[int, int]] = deque(
            (op_idx, side_idx)
            for op_idx in range(len(prepared))
            for side_idx in (0, 1)
        )
        n_workers = min(len(queue), max(1, int(max_workers)))

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            with _spawn_player_pool(player_factory, n_workers) as players:
                active_slots: list[_XQSlot] = []

                def _record_if_terminal(slot: _XQSlot) -> bool:
                    tv = eval_game.terminal_value(slot.st)
                    if tv is None and slot.plies >= _MAX_XIANGQI_PLIES:
                        raise RuntimeError(f"Exceeded {_MAX_XIANGQI_PLIES} plies without termination in paired Xiangqi match")
                    if tv is None:
                        return False
                    agent_score = (0.5 + 0.5 * float(tv)) if slot.turn_is_agent else (0.5 - 0.5 * float(tv))
                    pair_results[slot.op_idx][slot.side_idx] = (
                        float(agent_score),
                        int(slot.plies),
                        bool(slot.agent_is_first),
                        bool(slot.agent_is_red),
                    )
                    if games_out is not None:
                        records[slot.op_idx, slot.side_idx] = {
                            "our_is_black": slot.agent_is_red,
                            "our_res": 2.0 * agent_score - 1.0,
                            "moves": slot.hist_acts,
                            "moves_uci": slot.hist_uci,
                        }
                    return True

                def _assign_free_slots(free_ids: list[int]) -> None:
                    idle_ids = deque(free_ids)
                    while idle_ids and queue:
                        batch_specs: list[tuple[int, int, int, _XQSlot]] = []
                        while idle_ids and queue:
                            sid = idle_ids.popleft()
                            op_idx, side_idx = queue.popleft()
                            base_state, base_stm, base_uci, base_actions = prepared[op_idx]
                            agent_is_first = (side_idx == 0)
                            agent_is_red = (agent_is_first and base_stm == 0) or ((not agent_is_first) and base_stm == 1)
                            slot = _XQSlot(
                                slot_id=sid,
                                op_idx=op_idx,
                                side_idx=side_idx,
                                agent_is_first=agent_is_first,
                                agent_is_red=agent_is_red,
                                st=base_state,
                                hist_uci=list(base_uci),
                                hist_acts=list(base_actions),
                                plies=0,
                                turn_is_agent=agent_is_first,
                            )
                            batch_specs.append((sid, op_idx, side_idx, slot))

                        def _init_slot(item: tuple[int, int, int, _XQSlot]) -> str | None:
                            sid_i, _, _, sl = item
                            pl = players[sid_i]
                            pl.new_game()
                            if sl.turn_is_agent:
                                return None
                            bm, _ = pl.search_position(moves_uci=sl.hist_uci)
                            return bm

                        replies = list(pool.map(_init_slot, batch_specs))
                        for (_, _, _, sl), bm in zip(batch_specs, replies):
                            if not sl.turn_is_agent:
                                if bm is None:
                                    raise RuntimeError(f"Pikafish returned no move from moves={sl.hist_uci}")
                                act_pf = eval_game.uci_to_action(sl.st, bm)
                                sl.st = eval_game.step(sl.st, act_pf)
                                sl.hist_uci.append(bm)
                                sl.hist_acts.append(act_pf)
                                sl.plies += 1
                                sl.turn_is_agent = True
                            if _record_if_terminal(sl):
                                idle_ids.append(sl.slot_id)
                            else:
                                active_slots.append(sl)

                _assign_free_slots(list(range(n_workers)))

                def _search_pikafish(sl: _XQSlot) -> str | None:
                    bm, _ = players[sl.slot_id].search_position(moves_uci=sl.hist_uci)
                    return bm

                while active_slots:
                    chosen = _select_agent_actions(agent, [sl.st for sl in active_slots], max_batch=max_batch)
                    need_pf: list[_XQSlot] = []
                    freed_ids: list[int] = []
                    for sl, act in zip(active_slots, chosen):
                        uci_mv = eval_game.action_to_uci(sl.st, act)
                        sl.st = eval_game.step(sl.st, act)
                        sl.hist_uci.append(uci_mv)
                        sl.hist_acts.append(act)
                        sl.plies += 1
                        sl.turn_is_agent = False
                        if _record_if_terminal(sl):
                            freed_ids.append(sl.slot_id)
                        else:
                            need_pf.append(sl)

                    next_active: list[_XQSlot] = []
                    if need_pf:
                        pf_replies = list(pool.map(_search_pikafish, need_pf))
                        for sl, bm in zip(need_pf, pf_replies):
                            if bm is None:
                                raise RuntimeError(f"Pikafish returned no move from moves={sl.hist_uci}")
                            act_pf = eval_game.uci_to_action(sl.st, bm)
                            sl.st = eval_game.step(sl.st, act_pf)
                            sl.hist_uci.append(bm)
                            sl.hist_acts.append(act_pf)
                            sl.plies += 1
                            sl.turn_is_agent = True
                            if _record_if_terminal(sl):
                                freed_ids.append(sl.slot_id)
                            else:
                                next_active.append(sl)
                    active_slots = next_active
                    if freed_ids and queue:
                        _assign_free_slots(freed_ids)
    finally:
        if has_agent_game_mm and orig_agent_mm is not None:
            agent.game.max_moves = orig_agent_mm
            if int(orig_agent_mm) != int(eval_max_moves) and hasattr(agent, "_cache") and isinstance(agent._cache, dict):
                agent._cache.clear()

    if games_out is not None:
        games_out.extend(records[key] for key in sorted(records))
    wins = draws = losses = 0
    pts_first = pts_second = 0.0
    n_first = n_second = 0
    pts_red = pts_black = 0.0
    n_red = n_black = 0
    lengths: list[int] = []
    opening_scores = _finalize_opening_pair_scores(pair_results)
    for pair in pair_results:
        for res in pair:
            assert res is not None
            agent_score, plies, is_first, is_red = res
            if agent_score > 0.75:
                wins += 1
            elif agent_score < 0.25:
                losses += 1
            else:
                draws += 1
            if is_first:
                pts_first += agent_score
                n_first += 1
            else:
                pts_second += agent_score
                n_second += 1
            if is_red:
                pts_red += agent_score
                n_red += 1
            else:
                pts_black += agent_score
                n_black += 1
            lengths.append(plies)

    games = wins + draws + losses
    score = (wins + 0.5 * draws) / games if games > 0 else 0.0
    if games == 0:
        elo_diff = 0.0
    else:
        s_clamp = min(max(score, 1e-4), 1.0 - 1e-4)
        elo_diff = 400.0 * math.log10(s_clamp / (1.0 - s_clamp))
    p_stats = paired_stats_full(opening_scores)
    return {
        "games": int(games),
        "pairs": int(len(openings_moves)),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score": float(score),
        "score_first": float(pts_first / max(1, n_first)),
        "score_second": float(pts_second / max(1, n_second)),
        "score_red": float(pts_red / max(1, n_red)),
        "score_black": float(pts_black / max(1, n_black)),
        "elo_diff": float(elo_diff),
        "mean_plies": float(sum(lengths) / max(1, len(lengths))),
        "opening_scores": opening_scores,
        "paired_se": p_stats["paired_se"],
        "paired_lcb95": p_stats["paired_lcb95"],
        "paired_lcb95_normal": p_stats["paired_lcb95_normal"],
        "paired_lcb95_conservative": p_stats["paired_lcb95_conservative"],
    }


def play_paired_rapfi_multirule_batched(
    our_agent,
    *,
    rule: int,
    openings_moves: list[list[int]],
    player_factory: Callable[[], RapfiGomocupPlayer] | None = None,
    binary_path: str | Path | None = None,
    work_dir: str | Path | None = None,
    max_node: int = 16,
    timeout_turn_ms: int = 5000,
    threads: int = 1,
    cmd_timeout: float = 30.0,
    max_workers: int = 16,
    max_batch: int = 64,
    games_out: list[dict] | None = None,
) -> dict:
    """Concurrent batched equivalent of `play_paired_rapfi_multirule` across Freestyle/Standard/Renju."""
    rule_i = int(rule)
    if rule_i not in _RAPFI_RULE_MAP:
        raise ValueError(f"Unsupported multi-rule Gomoku rule={rule!r}; expected 0, 1, or 2")
    expected_rapfi_rule = _RAPFI_RULE_MAP[rule_i]

    if player_factory is None:
        if binary_path is None:
            raise ValueError("Either player_factory or binary_path must be specified for Rapfi eval")
        bin_p = Path(binary_path)

        def _default_factory() -> RapfiGomocupPlayer:
            return RapfiGomocupPlayer(
                binary_path=bin_p,
                work_dir=work_dir,
                max_node=int(max_node),
                timeout_turn_ms=int(timeout_turn_ms),
                threads=int(threads),
                rule=expected_rapfi_rule,
                cmd_timeout=float(cmd_timeout),
            )

        player_factory = _default_factory

    game = Gomoku15MultiRuleGame()
    if hasattr(our_agent, "reset_stats"):
        our_agent.reset_stats()
    if hasattr(our_agent, "_cache") and isinstance(our_agent._cache, dict):
        our_agent._cache.clear()

    prepared: list[tuple[bytes, list[int]]] = []
    for op_moves in openings_moves:
        s0 = game.state_from_moves(rule_i, op_moves)
        if game.terminal_value(s0) is not None:
            raise ValueError(f"Terminated opening position not allowed in paired match (rule={rule_i}, moves={op_moves})")
        prepared.append((s0, [int(m) for m in op_moves]))

    if not prepared:
        p_empty = paired_stats_full([])
        return {
            "rule": rule_i,
            "games": 0,
            "pairs": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "score": 0.0,
            "elo_diff": 0.0,
            "avg_plies": 0.0,
            "distinct_games": 0,
            "opening_scores": [],
            "paired_se": p_empty["paired_se"],
            "paired_lcb95": p_empty["paired_lcb95"],
            "paired_lcb95_normal": p_empty["paired_lcb95_normal"],
            "paired_lcb95_conservative": p_empty["paired_lcb95_conservative"],
        }

    records = {}
    pair_results: list[list[tuple[float, int, str] | None]] = [[None, None] for _ in prepared]
    queue: deque[tuple[int, bool]] = deque(
        (op_idx, our_first)
        for op_idx in range(len(prepared))
        for our_first in (True, False)
    )
    n_workers = min(len(queue), max(1, int(max_workers)))

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        with _spawn_player_pool(player_factory, n_workers) as players:
            for rp in players:
                if int(getattr(rp, "rule", expected_rapfi_rule)) != expected_rapfi_rule:
                    raise ValueError(
                        f"Rapfi rule={getattr(rp, 'rule', None)} does not match gomoku rule={rule_i} (expected {expected_rapfi_rule})"
                    )

            active_slots: list[_GomokuSlot] = []

            def _record_if_terminal(slot: _GomokuSlot) -> bool:
                term = game.terminal_value(slot.state)
                if term is None:
                    return False
                our_res = float(term) if slot.our_turn else -float(term)
                fp_hash = hashlib.sha1(";".join(slot.seq).encode()).hexdigest()[:12]
                pair_results[slot.op_idx][0 if slot.our_first else 1] = (our_res, len(slot.seq), fp_hash)
                if games_out is not None:
                    records[slot.op_idx, slot.side_idx] = {
                        "our_is_black": slot.our_first == (len(openings_moves[slot.op_idx]) % 2 == 0),
                        "our_res": our_res,
                        "moves": slot.hist,
                    }
                return True

            def _assign_free_slots(free_ids: list[int]) -> None:
                idle_ids = deque(free_ids)
                while idle_ids and queue:
                    batch_specs: list[_GomokuSlot] = []
                    while idle_ids and queue:
                        sid = idle_ids.popleft()
                        op_idx, our_first = queue.popleft()
                        s0, base_hist = prepared[op_idx]
                        hist = list(base_hist)
                        seq = [str(m) for m in hist]
                        batch_specs.append(
                            _GomokuSlot(
                                slot_id=sid,
                                op_idx=op_idx,
                                side_idx=(0 if our_first else 1),
                                our_first=our_first,
                                state=s0,
                                hist=hist,
                                seq=seq,
                                our_turn=our_first,
                                board_sent=False,
                            )
                        )

                    def _init_slot(sl: _GomokuSlot) -> int | None:
                        rp = players[sl.slot_id]
                        rp.new_game()
                        if sl.our_turn:
                            return None
                        return rp.play_board_openings(sl.hist) if sl.hist else rp.begin()

                    replies = list(pool.map(_init_slot, batch_specs))
                    for sl, mv in zip(batch_specs, replies):
                        if not sl.our_turn:
                            assert mv is not None
                            legal = set(game.legal_actions(sl.state))
                            act_r = int(mv)
                            if act_r not in legal:
                                raise RuntimeError(f"Rapfi returned illegal rule={rule_i} move {act_r} at hist={sl.hist}")
                            sl.state = game.step(sl.state, act_r)
                            sl.hist.append(act_r)
                            sl.seq.append(f"R:{act_r}")
                            sl.board_sent = True
                            sl.our_turn = True
                        if _record_if_terminal(sl):
                            idle_ids.append(sl.slot_id)
                        else:
                            active_slots.append(sl)

            _assign_free_slots(list(range(n_workers)))

            def _step_rapfi(sl: _GomokuSlot) -> int:
                rp = players[sl.slot_id]
                if not sl.board_sent:
                    return int(rp.play_board_openings(sl.hist))
                assert sl.last_our_act is not None
                return int(rp.turn(sl.last_our_act))

            while active_slots:
                chosen = _select_agent_actions(our_agent, [sl.state for sl in active_slots], max_batch=max_batch)
                need_rapfi: list[_GomokuSlot] = []
                freed_ids: list[int] = []
                for sl, act in zip(active_slots, chosen):
                    legal = set(game.legal_actions(sl.state))
                    if act not in legal:
                        raise RuntimeError(f"Our agent returned illegal rule={rule_i} move {act}")
                    sl.state = game.step(sl.state, act)
                    sl.hist.append(act)
                    sl.seq.append(f"U:{act}")
                    sl.last_our_act = act
                    sl.our_turn = False
                    if _record_if_terminal(sl):
                        freed_ids.append(sl.slot_id)
                    else:
                        need_rapfi.append(sl)

                next_active: list[_GomokuSlot] = []
                if need_rapfi:
                    rp_replies = list(pool.map(_step_rapfi, need_rapfi))
                    for sl, mv_r in zip(need_rapfi, rp_replies):
                        legal_r = set(game.legal_actions(sl.state))
                        if mv_r not in legal_r:
                            raise RuntimeError(f"Rapfi returned illegal rule={rule_i} move {mv_r} at hist={sl.hist}")
                        sl.board_sent = True
                        sl.state = game.step(sl.state, mv_r)
                        sl.hist.append(mv_r)
                        sl.seq.append(f"R:{mv_r}")
                        sl.our_turn = True
                        if _record_if_terminal(sl):
                            freed_ids.append(sl.slot_id)
                        else:
                            next_active.append(sl)
                active_slots = next_active
                if freed_ids and queue:
                    _assign_free_slots(freed_ids)

    if games_out is not None:
        games_out.extend(records[key] for key in sorted(records))
    wins = draws = losses = total_plies = 0
    fingerprints: set[str] = set()
    opening_scores: list[float] = []
    for pair in pair_results:
        pair_pts = 0.0
        for res in pair:
            assert res is not None
            our_res, seq_len, fp_hash = res
            if our_res > 0.5:
                wins += 1
                pair_pts += 1.0
            elif our_res < -0.5:
                losses += 1
            else:
                draws += 1
                pair_pts += 0.5
            total_plies += seq_len
            fingerprints.add(fp_hash)
        opening_scores.append(pair_pts / 2.0)

    played = wins + draws + losses
    if played == 0:
        sc = 0.0
        elo = 0.0
    else:
        sc = (wins + 0.5 * draws) / played
        elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else max(-400.0, min(400.0, 400.0 * math.log10(sc / (1.0 - sc)))))
    p_stats = paired_stats_full(opening_scores)
    return {
        "rule": rule_i,
        "games": int(played),
        "pairs": int(len(openings_moves)),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score": float(sc),
        "elo_diff": float(elo),
        "avg_plies": float(total_plies / max(1, played)),
        "distinct_games": int(len(fingerprints)),
        "opening_scores": opening_scores,
        "paired_se": p_stats["paired_se"],
        "paired_lcb95": p_stats["paired_lcb95"],
        "paired_lcb95_normal": p_stats["paired_lcb95_normal"],
        "paired_lcb95_conservative": p_stats["paired_lcb95_conservative"],
    }
