"""Replay rated Hub reports against the fixed ladder without running the opponent."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.idea30_kit import paired_stats_full, wilson_one_sided_lcb
from minimax_flow.katago_gtp import _parse_gtp_score_value, _strip_dead_stones
from minimax_flow.pb_bvw import GumbelSearchAgent
from minimax_flow.xiangqi import XiangqiGame
from scripts.hub_external_eval import (
    REPO,
    MAX_SAMPLE_GAMES,
    _GOMOKU_RULES,
    load_rule_eval_moves,
    load_xq_eval_openings,
)


MOVE_SAMPLE_SIZE = 64
LOG_REJECT = math.log(50)


def move_log_e(n, k, p0, p1):
    if not 0 < p0 < p1 < 1 or p1 < 3 * p0:
        raise ValueError("eval move thresholds must satisfy 0 < p0 < p1 < 1 and p1 >= 3*p0")
    return k * math.log(p1 / p0) + (n - k) * (math.log1p(-p1) - math.log1p(-p0))


class MoveSample:
    def __init__(self, size, rng):
        self.size = size
        self.rng = rng
        self.seen = 0
        self.moves = []

    def add(self, item):
        self.seen += 1
        if self.seen <= self.size:
            self.moves.append(item)
        else:
            index = int(self.rng.integers(self.seen))
            if index < self.size:
                self.moves[index] = item


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    # JSON booleans compare equal to 0/1 in Python. Public counters must retain their type.
    require(
        json.dumps(actual, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        f"{label} differs from replay",
    )


def tier_setup(name, tier):
    if name == "gomoku15_multirule":
        rule = tier["rule_name"]
        rule_id = _GOMOKU_RULES[rule][0]
        openings = load_rule_eval_moves(REPO / "data" / f"gomoku15_eval_{rule}_50.json", rule_id)
        game = GAMES[name]
        return game, game.initial_state(rule_id), openings, rule, f"Rapfi (nodes={tier['rapfi_max_node']})"
    if name == "xiangqi":
        game = XiangqiGame(max_moves=0)
        _, texts = load_xq_eval_openings(REPO / "data/xiangqi_balanced_eval_50.json")
        openings = []
        for moves in texts:
            st, actions = game.initial_state(), []
            for move in moves:
                actions.append(game.uci_to_action(st, move))
                st = game.step(st, actions[-1])
            openings.append(actions)
        return game, game.initial_state(), openings, "standard", f"Pikafish (nodes={tier['pikafish_nodes']})"
    game = Go9Game(max_moves=200)
    openings = json.loads((REPO / "data/go9_eval_50.json").read_text())["openings"]
    return (
        game,
        game.initial_state(),
        [r["moves"] for r in openings],
        "tromp_taylor",
        f"{tier['opponent_label']} (visits={tier['opponent_visits']})",
    )


def verify_report(path: Path, name, run_id, milestone, ladder, model, device, *, timings=None):
    started = perf_counter()
    try:
        with path.open(encoding="utf8") as stream:
            report = json.load(stream)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        if timings is not None:
            timings["verify"] = dict(replay=perf_counter()-started)
        return dict(
            outcome="rejected",
            reason_code="corrupt",
            log_e=None,
            reason=str(exc)[:500],
            wall_sec=perf_counter() - started,
        )
    try:
        game, tiers, positions = _verify(report, name, run_id, milestone, ladder)
    except (ValueError, KeyError, IndexError, TypeError, RecursionError, OverflowError) as exc:
        if timings is not None:
            timings["verify"] = dict(replay=perf_counter()-started)
        return dict(
            outcome="rejected",
            reason_code="violation",
            log_e=None,
            reason=str(exc)[:500],
            wall_sec=perf_counter() - started,
        )
    research_started = perf_counter()
    agent = GumbelSearchAgent(
        game, model, device, budget_evals=ladder["games"][name]["our_evals"], use_proof_bounds=name != "go9"
    )
    for ti, st, action in positions:
        tiers[ti]["N"] += 1
        tiers[ti]["k"] += int(agent.select_action(st) != action)
    if timings is not None:
        timings.update(verify=dict(replay=research_started-started,research=perf_counter()-research_started,recompute=None),
                       games=len(report["games"]),spotcheck_moves=len(positions),evals=agent.stats_nn_rows,
                       avg_game_length=sum(len(g["moves"]) for g in report["games"])/len(report["games"]))
    n = sum(t["N"] for t in tiers)
    k = sum(t["k"] for t in tiers)
    cutoffs = ladder.get("eval_move_thresholds", {}).get(name)
    log_e = move_log_e(n, k, **cutoffs) if cutoffs is not None and n >= MOVE_SAMPLE_SIZE else None
    rejected = log_e is not None and log_e >= LOG_REJECT
    print(
        "[verified_eval_scores] "
        + json.dumps(dict(run_id=run_id, milestone=milestone, N=n, k=k, tiers=tiers, log_e=log_e)),
        flush=True,
    )
    return dict(
        outcome="rejected" if rejected else "accepted",
        reason=f"sampled Tengen moves: N={n}, k={k}",
        reason_code="numeric" if rejected else None,
        log_e=log_e,
        wall_sec=perf_counter() - started,
    )


def _verify(report, name, run_id, milestone, ladder):
    spec = ladder["games"][name]
    pairs, budget = spec["pairs"], spec["our_evals"]
    games = report["games"]
    rows = report[spec["rows_key"]]
    equal(len(games), len(spec["tiers"]) * 2 * pairs, "game count")
    equal(len(rows), len(spec["tiers"]), "tier count")
    positions = MoveSample(MOVE_SAMPLE_SIZE, np.random.default_rng())
    sample_map = {}
    all_points = []
    for ti, tier in enumerate(spec["tiers"]):
        game, initial, openings, rule, opponent = tier_setup(name, tier)
        points, colors, lengths, signatures = [], [], [], set()
        verified = capped = dead_diffs = 0
        sides = []
        for i in range(2 * pairs):
            rec = games[ti * 2 * pairs + i]
            op = openings[i // 2]
            first = i % 2 == 0
            black = first if name == "go9" else first == (len(op) % 2 == 0)
            moves = rec["moves"]
            gid = f"{run_id}_m{milestone}_t{ti}_g{i}"
            expected = dict(
                game_id=gid,
                tengen_color="black" if black else "white",
                rule=rule,
                opponent=opponent,
                tier=ti,
                opening_id=i // 2,
            )
            for k, v in expected.items():
                equal(rec[k], v, f"{gid} {k}")
            require(type(moves) is list and moves[: len(op)] == op, f"{gid} opening differs")
            st, coords, seq = initial, [], []
            for ply, action in enumerate(moves):
                require(
                    type(action) is int and game.terminal_value(st) is None and action in game.legal_actions(st),
                    f"{gid} illegal move at {ply}",
                )
                ours = (ply % 2 == 0) == black
                if ply >= len(op) and ours:
                    positions.add((ti, st, action))
                if name == "xiangqi":
                    coords.append(game.action_to_uci(st, action))
                elif name == "go9":
                    coords.append(game.action_to_gtp(action))
                else:
                    coords.append(f"{chr(65 + action % 15)}{action // 15 + 1}")
                seq.append((None if ply < len(op) else ours, action))
                st = game.step(st, action)
            equal(rec["moves_uci"], coords, f"{gid} coordinates")
            term = game.terminal_value(st)
            require(term is not None, f"{gid} unfinished game")
            v = term if (len(moves) % 2 == 0) == black else -term
            result = "win" if v > 0 else "loss" if v < 0 else "draw"
            equal(rec["result"], result, f"{gid} result")
            if name == "go9":
                if st[3] >= 2:
                    verified += 1
                    margin = game.tromp_taylor_score(st)
                    kg = _parse_gtp_score_value(rec["final_score"])
                    if np.sign(margin) != np.sign(kg):
                        cleaned = _strip_dead_stones(game, st, " ".join(rec["dead"]))
                        require(game.tromp_taylor_score(cleaned) == kg, f"{gid} score mismatch")
                        dead_diffs += 1
                else:
                    capped += 1
            sample_map[gid] = {
                k: rec[k] for k in ("game_id", "opponent", "rule", "result", "tengen_color", "moves", "moves_uci")
            }
            points.append(float((np.sign(v) + 1) / 2))
            lengths.append(len(moves) - (len(op) if name == "xiangqi" else 0))
            colors.append(black)
            sides.append(first)
            signatures.add(tuple(moves) if name == "go9" else tuple(seq))

        n = len(points)
        score = sum(points) / n
        scores = [(points[j] + points[j + 1]) / 2 for j in range(0, n, 2)]
        stats = paired_stats_full(scores)
        row = {k: v for k, v in tier.items() if k not in ("sample", "net")}
        row.update(
            weights="raw",
            our_evals=budget,
            games=n,
            pairs=pairs,
            wins=points.count(1),
            draws=points.count(0.5),
            losses=points.count(0),
            score=score,
            opening_scores=scores,
            wilson_lcb95=wilson_one_sided_lcb(sum(points), n),
        )
        row.update(
            {
                k: v
                for k, v in stats.items()
                if k in ("paired_se", "paired_lcb95", "paired_lcb95_normal", "paired_lcb95_conservative")
            }
        )
        if name == "go9":
            row.update(stats)
            row.update(
                avg_plies=sum(lengths) / n,
                distinct_games=len(signatures),
                capped_games=capped,
                verified_games=verified,
                score_mismatches=0,
                dead_stone_diffs=dead_diffs,
            )
        elif name == "xiangqi":
            clamped = min(max(score, 1e-4), 1 - 1e-4)
            row.update(elo_diff=400 * math.log10(clamped / (1 - clamped)), mean_plies=sum(lengths) / n)
            for key, group, flag in (
                ("score_first", sides, True),
                ("score_second", sides, False),
                ("score_red", colors, True),
                ("score_black", colors, False),
            ):
                row[key] = sum(p for p, side in zip(points, group) if side == flag) / group.count(flag)
        else:
            elo = (
                -400.0
                if score == 0
                else 400.0
                if score == 1
                else max(-400.0, min(400.0, 400 * math.log10(score / (1 - score))))
            )
            row.update(
                elo_diff=elo,
                avg_plies=sum(lengths) / n,
                rule=_GOMOKU_RULES[rule][0],
                distinct_games=len(signatures),
            )
        equal(rows[ti], row, f"tier {ti} statistics")
        all_points.extend(points)
    equal(report["engine"]["name"], spec["engine"], "external engine")
    require(re.fullmatch("[a-f0-9]{64}", report["engine"]["binary_sha256"]) is not None, "invalid engine digest")
    expected = dict(
        milestone=milestone,
        game=name,
        ladder_version=ladder["version"],
        games_played=len(games),
        wins=all_points.count(1),
        draws=all_points.count(0.5),
        losses=all_points.count(0),
        win_rate=sum(all_points) / len(games),
        elo_estimate=None,
    )
    for k, v in expected.items():
        equal(report[k], v, k)
    require(
        set(report) == set(expected) | {"engine", "games", "sample_games", spec["rows_key"]},
        "unexpected report fields",
    )
    samples = report["sample_games"]
    require(
        type(samples) is list
        and len(samples) <= MAX_SAMPLE_GAMES
        and len({s["game_id"] for s in samples}) == len(samples),
        "invalid sample set",
    )
    for sample in samples:
        equal(sample, sample_map[sample["game_id"]], "sample game")
    tiers = [dict(tier=i, score=row["score"], N=0, k=0) for i, row in enumerate(rows)]
    return game, tiers, positions.moves
