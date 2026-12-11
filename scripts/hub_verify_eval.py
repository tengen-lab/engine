"""Replay rated Hub reports and re-search sampled checkpoint moves."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from minimax_flow.idea30_kit import paired_stats_full, wilson_one_sided_lcb
from minimax_flow.katago_gtp import _parse_gtp_score_value, _strip_dead_stones
from minimax_flow.pb_bvw import GumbelSearchAgent
from scripts.hub_eval_inference import LadderInference
from scripts.hub_external_eval import (
    INTERNAL_BATCH_SIZE,
    MAX_SAMPLE_GAMES,
    PAIRED_FIELDS,
    _GOMOKU_RULES,
    internal_go_score,
    internal_row,
    internal_tiers,
    move_coordinate,
    opening_setup,
    paired_color,
    plays_external,
    report_ladder_version,
    stops_ladder,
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
        opponent = f"Rapfi (nodes={tier['rapfi_max_node']})"
    elif name == "xiangqi":
        rule = "standard"
        opponent = f"Pikafish (nodes={tier['pikafish_nodes']})"
    else:
        rule = "tromp_taylor"
        opponent = f"{tier['opponent_label']} (visits={tier['opponent_visits']})"
    return (*opening_setup(name, rule), rule, opponent)


def reported_budget(report, spec):
    """The per-move budget a report was played at, when the run allows it (`our_evals_allowed`); otherwise the run's own."""
    if not isinstance(report, dict):
        return spec["our_evals"]
    allowed = spec.get("our_evals_allowed", [spec["our_evals"]])
    rows = [*(report.get(spec["rows_key"]) or []), *(report.get("internal_rows") or [])]
    claimed = {row.get("our_evals") for row in rows if isinstance(row, dict)}
    if len(claimed) == 1:
        (budget,) = claimed
        if type(budget) is int and budget in allowed:
            return budget
    return spec["our_evals"]


def reported_max_considered_actions(report, spec) -> int:
    """The root action width a report was played at, defaulting to 16 when omitted."""
    if not isinstance(report, dict) or "max_considered_actions" not in report:
        return 16
    k = report["max_considered_actions"]
    allowed = spec.get("max_considered_actions_allowed", [spec.get("max_considered_actions", 16)])
    require(
        type(k) is int and k >= 2 and k != 16 and k in allowed,
        f"unexpected max_considered_actions: {k!r}",
    )
    return k


def verify_report(
    path: Path, name, run_id, milestone, ladder, model, device, *,
    opponents=(), load_opponent=None, timings=None,
):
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
        spec = ladder["games"][name]
        k_reported = reported_max_considered_actions(report, spec)
        ladder = {
            **ladder,
            "games": {
                **ladder["games"],
                name: {
                    **spec,
                    "our_evals": reported_budget(report, spec),
                    "max_considered_actions": k_reported,
                },
            },
        }
        game, tiers, groups = _verify(report, name, run_id, milestone, ladder, opponents)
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
    spec = ladder["games"][name]
    evals = 0
    inference = LadderInference(name, device, enabled=bool(opponents) and not plays_external(spec, opponents))

    def research(weights, samples, max_batch):
        nonlocal evals
        agent = GumbelSearchAgent(
            game, weights, device, budget_evals=spec["our_evals"],
            max_considered_actions=spec.get("max_considered_actions", 16),
            use_proof_bounds=name != "go9",
        )
        states = [state for sample in samples for _, state, _ in sample.moves]
        actions = iter(inference.select_actions(agent, states, max_batch=max_batch))
        evals += agent.stats_nn_rows
        counts = []
        for sample in samples:
            k = 0
            for ti, _, action in sample.moves:
                differs = int(next(actions) != action)
                tiers[ti]["N"] += 1
                tiers[ti]["k"] += differs
                k += differs
            counts.append((len(sample.moves), k))
        return counts

    current_samples = [sample for _, side, sample in groups if side == "current"]
    # Mixed reports use the internal batch limit for their shared current-weight search.
    current_batch = INTERNAL_BATCH_SIZE if opponents else spec.get("batch_size", 1)
    current_counts = iter(research(model, current_samples, current_batch))
    audit = []
    evidence = []
    cutoffs = ladder.get("eval_move_thresholds", {}).get(name)
    for opponent, side, sample in groups:
        if side == "current":
            n, k = next(current_counts)
        elif sample.moves:
            [(n, k)] = research(load_opponent(opponents[opponent]), [sample], INTERNAL_BATCH_SIZE)
        else:
            n, k = 0, 0
        audit.append(dict(opponent_milestone=opponents[opponent]["milestone"] if opponent >= 0 else None,
                          side=side, N=n, k=k))
        if cutoffs is not None and n >= MOVE_SAMPLE_SIZE:
            evidence.append(move_log_e(n, k, **cutoffs))
    n = sum(group["N"] for group in audit)
    k = sum(group["k"] for group in audit)
    if timings is not None:
        timings.update(verify=dict(replay=research_started-started,research=perf_counter()-research_started,recompute=None),
                       games=len(report["games"]),spotcheck_moves=n,evals=evals,
                       avg_game_length=sum(len(g["moves"]) for g in report["games"])/len(report["games"]))
    # Mean likelihood ratio keeps the existing report threshold without multiple chances to reject.
    log_e = float(np.logaddexp.reduce(evidence)) - math.log(len(evidence)) if evidence else None
    rejected = log_e is not None and log_e >= LOG_REJECT
    summary = dict(run_id=run_id, milestone=milestone, N=n, k=k, tiers=tiers, log_e=log_e)
    if opponents:
        summary["move_groups"] = audit
    print("[verified_eval_scores] " + json.dumps(summary), flush=True)
    return dict(
        outcome="rejected" if rejected else "accepted",
        reason=f"sampled {'checkpoint' if opponents else 'Tengen'} moves: N={n}, k={k}",
        reason_code="numeric" if rejected else None,
        log_e=log_e,
        wall_sec=perf_counter() - started,
    )


def _verify(report, name, run_id, milestone, ladder, opponents):
    spec = ladder["games"][name]
    external_pairs, budget = spec["pairs"], spec["our_evals"]
    games = report["games"]
    rows = report[spec["rows_key"]]
    external = plays_external(spec, opponents)
    require(type(rows) is list and (0 < len(rows) <= len(spec["tiers"]) if external else len(rows) == 0),
            "invalid external tier count")
    internal = internal_tiers(name, opponents)
    internal_rows = report["internal_rows"] if opponents else []
    equal(len(internal_rows), len(internal), "internal tier count")
    pair_counts = [external_pairs] * len(rows) + [
        opponents[index].get("pairs", external_pairs) for index, _ in internal
    ]
    equal(len(games), 2 * sum(pair_counts), "game count")
    rng = np.random.default_rng()
    positions = MoveSample(MOVE_SAMPLE_SIZE, rng)
    internal_positions = [(MoveSample(MOVE_SAMPLE_SIZE, rng), MoveSample(MOVE_SAMPLE_SIZE, rng)) for _ in opponents]
    sample_map = {}
    sample_internal = any("pairs" in opp for opp in opponents)
    all_points = []
    layouts = [tier_setup(name, tier) for tier in spec["tiers"][:len(rows)]]
    internal_layouts = {rule: opening_setup(name, rule) for rule in dict.fromkeys(rule for _, rule in internal)}
    for index, rule in internal:
        layouts.append((*internal_layouts[rule], rule, f"Checkpoint r{opponents[index]['milestone']}"))
    offset = 0
    for ti, ((game, initial, openings, rule, opponent), pairs) in enumerate(zip(layouts, pair_counts)):
        require(type(pairs) is int and 1 <= pairs <= len(openings), f"invalid tier {ti} pair count")
        is_internal = ti >= len(rows)
        if is_internal:
            opponent_index, _ = internal[ti - len(rows)]
            our_sample, their_sample = internal_positions[opponent_index]
        points, colors, lengths, signatures = [], [], [], set()
        verified = capped = dead_diffs = 0
        sides = []
        for i in range(2 * pairs):
            rec = games[offset + i]
            op = openings[i // 2]
            first = i % 2 == 0
            black = paired_color(name, i, op)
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
                if ply >= len(op):
                    if is_internal:
                        (our_sample if ours else their_sample).add((ti, st, action))
                    elif ours:
                        positions.add((ti, st, action))
                coords.append(move_coordinate(game, st, action))
                if not is_internal:
                    seq.append((None if ply < len(op) else ours, action))
                st = game.step(st, action)
            equal(rec["moves_uci"], coords, f"{gid} coordinates")
            term = game.terminal_value(st)
            require(term is not None, f"{gid} unfinished game")
            v = term if (len(moves) % 2 == 0) == black else -term
            result = "win" if v > 0 else "loss" if v < 0 else "draw"
            equal(rec["result"], result, f"{gid} result")
            points.append(float((np.sign(v) + 1) / 2))
            lengths.append(len(moves) - (len(op) if name == "xiangqi" else 0))
            if is_internal == sample_internal:
                sample_map[gid] = {
                    k: rec[k] for k in ("game_id", "opponent", "rule", "result", "tengen_color", "moves", "moves_uci")
                }
            if is_internal:
                if name == "go9":
                    equal(rec["final_score"], internal_go_score(game, st), f"{gid} final score")
                    equal(rec["dead"], [], f"{gid} dead stones")
                continue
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
            colors.append(black)
            sides.append(first)
            signatures.add(tuple(moves) if name == "go9" else tuple(seq))

        offset += 2 * pairs
        if is_internal:
            row = internal_row(name, spec, opponents[opponent_index], rule, points, lengths)
            equal(internal_rows[ti - len(rows)], row, f"tier {ti} statistics")
            continue

        tier = spec["tiers"][ti]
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
                if k in PAIRED_FIELDS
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
        if stops_ladder(spec, score):
            equal(ti + 1, len(rows), "external tier count after early stop")
        elif ti + 1 == len(rows):
            equal(len(rows), len(spec["tiers"]), "external tier count without early stop")
        all_points.extend(points)
    if external:
        equal(report["engine"]["name"], spec["engine"], "external engine")
        require(re.fullmatch("[a-f0-9]{64}", report["engine"]["binary_sha256"]) is not None, "invalid engine digest")
    else:
        equal(report["engine"], None, "external engine")
    expected = dict(
        milestone=milestone,
        game=name,
        ladder_version=report_ladder_version(ladder, opponents),
        games_played=len(all_points),
        wins=all_points.count(1),
        draws=all_points.count(0.5),
        losses=all_points.count(0),
        win_rate=sum(all_points) / len(all_points) if all_points else None,
        elo_estimate=None,
    )
    for k, v in expected.items():
        equal(report[k], v, k)
    fields = set(expected) | {"engine", "games", "sample_games", spec["rows_key"]}
    if opponents:
        fields.add("internal_rows")
    if "max_considered_actions" in report:
        fields.add("max_considered_actions")
    require(set(report) == fields, "unexpected report fields")
    samples = report["sample_games"]
    require(
        type(samples) is list
        and len(samples) <= MAX_SAMPLE_GAMES
        and len({s["game_id"] for s in samples}) == len(samples),
        "invalid sample set",
    )
    for sample in samples:
        equal(sample, sample_map[sample["game_id"]], "sample game")
    tiers = [dict(tier=i, score=row["score"], N=0, k=0) for i, row in enumerate([*rows, *internal_rows])]
    groups = [(-1, "current", positions)]
    for i, (ours, theirs) in enumerate(internal_positions):
        groups.extend(((i, "current", ours), (i, "opponent", theirs)))
    return game, tiers, groups
