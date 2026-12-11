"""Fixed Hub evaluation ladder for external engines and earlier checkpoints."""
from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.games import GAMES
from minimax_flow.device_check import sample_roots
from minimax_flow.go9 import Go9Game
from minimax_flow.batched_external_eval import play_paired_pikafish_openings_batched, play_paired_rapfi_multirule_batched
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_RENJU, RULE_STANDARD
from minimax_flow.idea30_kit import compute_file_sha256, paired_stats_full, wilson_one_sided_lcb
from minimax_flow.katago_gtp import KataGoGTPPlayer, play_vs_katago
from minimax_flow.pb_bvw import GumbelSearchAgent
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.gomoku_recipe import load_rule_eval_moves
from minimax_flow.xiangqi_recipe import load_xq_eval_openings
from scripts.hub_eval_inference import LadderInference

# Bump the version when changing the published ladder. The worker also reads this file for its KataGo networks.
LADDER_PATH = REPO / "data" / "external_eval_ladder.json"
MAX_SAMPLE_GAMES = 6
INTERNAL_BATCH_SIZE = 128
LEGACY_LADDER_VERSION = 2
PAIRED_FIELDS = ("paired_se", "paired_lcb95", "paired_lcb95_normal", "paired_lcb95_conservative")

ENGINE_ENV = {"rapfi": "TENGEN_RAPFI_BIN", "pikafish": "TENGEN_PIKAFISH_BIN", "katago": "TENGEN_KATAGO_BIN"}
KATAGO_NETS_ENV = "TENGEN_KATAGO_NETS_DIR"

# Gomoku rule name -> (engine rule id, Gomocup rule id understood by Rapfi)
_GOMOKU_RULES = {"freestyle": (RULE_FREESTYLE, 0), "standard": (RULE_STANDARD, 1), "renju": (RULE_RENJU, 4)}


class ExternalEngineMissingError(RuntimeError):
    """This node cannot play the external ladder of the leased game."""


def load_ladder(path: Path = LADDER_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stops_ladder(spec, score):
    return spec.get("early_stop", False) and score <= 0.05


def plays_external(spec, opponents):
    return not (spec.get("skip_external_with_internal_pairs") and any("pairs" in o for o in opponents))


def report_ladder_version(ladder, opponents):
    # Evaluations without leased pair counts can be replayed by version 2 workers.
    return ladder["version"] if any("pairs" in o for o in opponents) else LEGACY_LADDER_VERSION


def opening_setup(name, rule):
    if name == "gomoku15_multirule":
        rule_id = _GOMOKU_RULES[rule][0]
        game = GAMES[name]
        openings = load_rule_eval_moves(REPO / "data" / f"gomoku15_eval_{rule}_50.json", rule_id)
        return game, game.initial_state(rule_id), openings
    if name == "xiangqi":
        game = XiangqiGame(max_moves=0)
        _, texts = load_xq_eval_openings(REPO / "data/xiangqi_balanced_eval_50.json")
        openings = []
        for moves in texts:
            state, actions = game.initial_state(), []
            for move in moves:
                actions.append(game.uci_to_action(state, move))
                state = game.step(state, actions[-1])
            openings.append(actions)
        return game, game.initial_state(), openings
    game = Go9Game(max_moves=200)
    openings = json.loads((REPO / "data/go9_eval_50.json").read_text())["openings"]
    return game, game.initial_state(), [r["moves"] for r in openings]


def paired_color(name, index, opening):
    first = index % 2 == 0
    return first if name == "go9" else first == (len(opening) % 2 == 0)


def move_coordinate(game, state, action):
    if game.name == "xiangqi":
        return game.action_to_uci(state, action)
    if game.name == "go9":
        return game.action_to_gtp(action)
    return f"{chr(65 + action % 15)}{action // 15 + 1}"


def internal_tiers(name, opponents):
    rules = {"gomoku15_multirule": _GOMOKU_RULES, "xiangqi": ("standard",), "go9": ("tromp_taylor",)}[name]
    return [(index, rule) for index in range(len(opponents)) for rule in rules]


def internal_row(name, spec, opponent, rule, points, lengths):
    count = len(points)
    opening_scores = [(a + b) / 2 for a, b in zip(points[::2], points[1::2])]
    stats = paired_stats_full(opening_scores)
    row = dict(
        opponent_milestone=opponent["milestone"], opponent_sha256=opponent["sha256"], weights="raw",
        our_evals=spec["our_evals"], opponent_evals=spec["our_evals"], games=count, pairs=len(opening_scores),
        wins=points.count(1), draws=points.count(0.5), losses=points.count(0), score=sum(points) / count,
        opening_scores=opening_scores, wilson_lcb95=wilson_one_sided_lcb(sum(points), count),
        mean_plies=sum(lengths) / count,
    )
    row.update(stats if name == "go9" else {key: stats[key] for key in PAIRED_FIELDS})
    if name == "gomoku15_multirule":
        row["rule_name"] = rule
    return row


def internal_go_score(game, state):
    if state[3] < 2:
        return None
    margin = game.tromp_taylor_score(state)
    if margin == 0:
        return "0"
    color = "B" if margin > 0 else "W"
    return f"{color}+{abs(margin):g}"


def resolve_engine(game_name: str, ladder: dict[str, Any]) -> dict[str, Any]:
    """Locate this game's engine from environment variables, or raise `ExternalEngineMissingError`."""
    name = str(ladder["games"][game_name]["engine"])
    env_key = ENGINE_ENV[name]
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        raise ExternalEngineMissingError(f"{game_name} evaluation needs {name}, but {env_key} is not set")
    binary = Path(raw)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ExternalEngineMissingError(f"{game_name} evaluation needs {name}, but {env_key}={raw} is not an executable file")
    engine: dict[str, Any] = {"name": name, "binary": binary}
    if name == "katago":
        raw_dir = os.environ.get(KATAGO_NETS_ENV, "").strip()
        nets: dict[str, Path] = {}
        for tier in ladder["games"][game_name]["tiers"]:
            fname = str(tier["net"])
            fp = Path(raw_dir) / fname
            if not raw_dir or not fp.is_file():
                raise ExternalEngineMissingError(f"KataGo ladder network {fname} not found in {KATAGO_NETS_ENV}={raw_dir!r}")
            if fname not in nets and compute_file_sha256(fp) != str(ladder["katago_nets"][fname]):
                raise ExternalEngineMissingError(f"KataGo ladder network {fp} does not match the SHA-256 pinned in {LADDER_PATH.name}")
            nets[fname] = fp
        engine["nets"] = nets
    return engine


def _physical_gpu(device: torch.device) -> int | str:
    """Map `cuda:i` through this process's CUDA_VISIBLE_DEVICES, because KataGo is launched with its own value."""
    idx = int(device.index or 0)
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    return visible[idx] if idx < len(visible) else idx


def _play_rapfi_tier(
    model, device, engine, tier, spec, *, max_considered_actions: int | None = None
) -> tuple[dict, list[dict], int]:
    our_evals, pairs = spec["our_evals"], spec["pairs"]
    k_width = int(spec.get("max_considered_actions", 16) if max_considered_actions is None else max_considered_actions)
    game = GAMES["gomoku15_multirule"]
    rule_name = str(tier["rule_name"])
    rule_id = _GOMOKU_RULES[rule_name][0]
    nodes = int(tier["rapfi_max_node"])
    openings = load_rule_eval_moves(REPO / "data" / f"gomoku15_eval_{rule_name}_50.json", expected_rule=rule_id)[:pairs]
    agent = GumbelSearchAgent(
        game, model, device, budget_evals=our_evals, max_considered_actions=k_width, use_proof_bounds=True
    )
    games: list[dict] = []
    res = play_paired_rapfi_multirule_batched(
        agent, rule=rule_id, openings_moves=openings, binary_path=engine["binary"], max_node=nodes,
        max_workers=spec["batch_size"], max_batch=spec["batch_size"], games_out=games,
    )
    for g in games:
        g["moves_uci"] = [f"{chr(ord('A') + m % 15)}{m // 15 + 1}" for m in g["moves"]]
        g["opponent"], g["rule"] = f"Rapfi (nodes={nodes})", rule_name
    return {"rule_name": rule_name, "rapfi_max_node": nodes, **res}, games, agent.stats_nn_rows


def _play_pikafish_tier(
    model, device, engine, tier, spec, *, max_considered_actions: int | None = None
) -> tuple[dict, list[dict], int]:
    our_evals, pairs = spec["our_evals"], spec["pairs"]
    k_width = int(spec.get("max_considered_actions", 16) if max_considered_actions is None else max_considered_actions)
    game = XiangqiGame(max_moves=0)
    nodes = int(tier["pikafish_nodes"])
    _, op_moves = load_xq_eval_openings(REPO / "data" / "xiangqi_balanced_eval_50.json")
    agent = GumbelSearchAgent(
        game, model, device, budget_evals=our_evals, max_considered_actions=k_width, use_proof_bounds=True
    )
    games: list[dict] = []
    res = play_paired_pikafish_openings_batched(
        agent, op_moves[:pairs], binary_path=engine["binary"], nodes=nodes,
        max_workers=spec["batch_size"], max_batch=spec["batch_size"], games_out=games,
    )
    for g in games:
        g["opponent"], g["rule"] = f"Pikafish (nodes={nodes})", "standard"
    return {"pikafish_nodes": nodes, **res}, games, agent.stats_nn_rows


def _play_katago_tier(
    model, device, engine, tier, spec, *, max_considered_actions: int | None = None
) -> tuple[dict, list[dict], int]:
    our_evals, pairs = spec["our_evals"], spec["pairs"]
    k_width = int(spec.get("max_considered_actions", 16) if max_considered_actions is None else max_considered_actions)
    game = Go9Game(max_moves=200)
    label, visits = str(tier["opponent_label"]), int(tier["opponent_visits"])
    payload = json.loads((REPO / "data" / "go9_eval_50.json").read_text(encoding="utf-8"))
    openings = [[int(m) for m in rec["moves"]] for rec in payload["openings"]][:pairs]
    agent = GumbelSearchAgent(game, model, device, budget_evals=our_evals, max_considered_actions=k_width)
    with KataGoGTPPlayer(
        katago_bin=engine["binary"],
        model_path=engine["nets"][str(tier["net"])],
        visits=visits,
        gpu_id=_physical_gpu(device),
        komi=float(game.komi),
        nn_randomize=False,
    ) as player:
        res = play_vs_katago(game, agent, player, 2 * len(openings), openings_moves=openings)
    if int(res["score_mismatches"]) != 0:
        raise RuntimeError(f"KataGo and Go9Game disagree on {res['score_mismatches']} final scores vs {label} v={visits}")
    per_game = res.pop("per_game")
    games: list[dict] = []
    for g in per_game:
        gtp = [str(m).split(":", 1)[1] for m in g["moves"]]
        games.append(
            {
                "our_is_black": bool(g["our_is_black"]),
                "our_res": float(g["our_res"]),
                "moves": [game.gtp_to_action(m) for m in gtp],
                "moves_uci": [game.action_to_gtp(game.gtp_to_action(m)) for m in gtp],
                "opponent": f"{label} (visits={visits})",
                "rule": "tromp_taylor", "final_score": g["kg_score_str"], "dead": g["dead"],
            }
        )
    row = {"opponent_label": label, "opponent_visits": visits, "pairs": len(openings), **res, **paired_stats_full(res["opening_scores"])}
    return row, games, agent.stats_nn_rows


_PLAY_TIER: dict[str, Callable[..., tuple[dict, list[dict], int]]] = {
    "rapfi": _play_rapfi_tier,
    "pikafish": _play_pikafish_tier,
    "katago": _play_katago_tier,
}


def _sample_game_record(game_id: str, g: dict[str, Any]) -> dict[str, Any]:
    """Convert one finished game to `tengen_protocol::SampleGameRecord` (`black` = first mover, results from our side)."""
    res = float(g["our_res"])
    return {
        "game_id": game_id,
        "opponent": str(g["opponent"]),
        "rule": str(g["rule"]),
        "result": "win" if res > 0.5 else ("loss" if res < -0.5 else "draw"),
        "tengen_color": "black" if g["our_is_black"] else "white",
        "moves": [int(m) for m in g["moves"]],
        "moves_uci": [str(m) for m in g["moves_uci"]],
    }


def sample_internal_games(name, games):
    rules = tuple(_GOMOKU_RULES) if name == "gomoku15_multirule" else ()
    samples = []
    sampled = set()
    for game in games:
        opponent = game["opponent"]
        if opponent in sampled or (rules and game["rule"] != rules[len(samples) % len(rules)]):
            continue
        samples.append({
            key: game[key] for key in ("game_id", "opponent", "rule", "result", "tengen_color", "moves", "moves_uci")
        })
        sampled.add(opponent)
        if len(samples) == MAX_SAMPLE_GAMES:
            break
    return samples


@dataclass
class _InternalGame:
    state: Any
    opening_len: int
    moves: list[int]
    coords: list[str]
    our_is_black: bool
    result: float | None = None


def run_internal_ladder(
    name, model, device, *, spec, opponents, opponent_models, game_id_prefix,
    first_tier, inference_counts, on_batch_done, use_cuda_graphs=True, max_considered_actions: int = 16,
):
    """Batch current-weight decisions across all opponents, and reply in batches per checkpoint."""
    k_width = int(max_considered_actions)
    if k_width < 2:
        raise ValueError(f"max_considered_actions must be >= 2, got {k_width}")
    started = perf_counter()
    before_rows, before_calls = inference_counts
    tiers = internal_tiers(name, opponents)
    rules = {rule: opening_setup(name, rule) for rule in dict.fromkeys(rule for _, rule in tiers)}
    groups = []
    active = []
    for opponent_index, rule in tiers:
        game, initial, openings = rules[rule]
        games = []
        pairs = opponents[opponent_index].get("pairs", spec["pairs"])
        if not 1 <= pairs <= len(openings):
            raise ValueError(f"Invalid pair count {pairs} for opponent r{opponents[opponent_index]['milestone']}")
        for i, opening in enumerate(openings[:pairs]):
            state, coords = initial, []
            for action in opening:
                coords.append(move_coordinate(game, state, action))
                state = game.step(state, action)
            for side in range(2):
                black = paired_color(name, 2 * i + side, opening)
                slot = _InternalGame(state, len(opening), list(opening), coords.copy(), black)
                games.append(slot)
                active.append((opponent_index, slot))
        groups.append((opponent_index, rule, games))

    agents = [
        GumbelSearchAgent(
            game, weights, device, budget_evals=spec["our_evals"],
            max_considered_actions=k_width, use_proof_bounds=name != "go9",
        )
        for weights in (model, *opponent_models)
    ]
    inference = LadderInference(name, device, enabled=use_cuda_graphs)
    done = 0
    with ExitStack() as stack:
        contexts, samples = [copy_context()], []
        for _ in opponents:
            ctx = copy_context()
            capture = sample_roots(inference_counts=inference_counts)
            samples.append(ctx.run(capture.__enter__))
            stack.callback(ctx.run, capture.__exit__, None, None, None)
            contexts.append(ctx)
        while active:
            batches = [[] for _ in agents]
            for opponent_index, slot in active:
                ours = (len(slot.moves) % 2 == 0) == slot.our_is_black
                batches[0 if ours else opponent_index + 1].append((opponent_index, slot))
            active = []
            previous = done
            for ctx, agent, batch in zip(contexts, agents, batches):
                if not batch:
                    continue
                actions = ctx.run(
                    inference.select_actions, agent, [slot.state for _, slot in batch], max_batch=INTERNAL_BATCH_SIZE,
                )
                for (opponent_index, slot), action in zip(batch, actions):
                    slot.coords.append(move_coordinate(game, slot.state, action))
                    slot.moves.append(action)
                    slot.state = game.step(slot.state, action)
                    term = game.terminal_value(slot.state)
                    if term is None:
                        active.append((opponent_index, slot))
                    else:
                        black_to_move = len(slot.moves) % 2 == 0
                        slot.result = term if black_to_move == slot.our_is_black else -term
                        done += 1
            if done != previous:
                on_batch_done(done, inference_counts[0] - before_rows)

    rows, records = [], []
    for tier, (opponent_index, rule, games) in enumerate(groups, start=first_tier):
        opponent = opponents[opponent_index]
        points, lengths = [], []
        for i, slot in enumerate(games):
            points.append(1.0 if slot.result > 0 else 0.0 if slot.result < 0 else 0.5)
            lengths.append(len(slot.moves) - (slot.opening_len if name == "xiangqi" else 0))
            sample = _sample_game_record(f"{game_id_prefix}_t{tier}_g{i}", {
                "our_res": slot.result, "our_is_black": slot.our_is_black, "moves": slot.moves,
                "moves_uci": slot.coords, "rule": rule, "opponent": f"Checkpoint r{opponent['milestone']}",
            })
            record = {**sample, "tier": tier, "opening_id": i // 2}
            if name == "go9":
                record.update(final_score=internal_go_score(game, slot.state), dead=[])
            records.append(record)
        rows.append(internal_row(name, spec, opponent, rule, points, lengths))

    print(f"[hub_internal_eval:{name}] games={done} nn_rows={inference_counts[0] - before_rows} "
          f"forward_calls={inference_counts[1] - before_calls} seconds={perf_counter() - started:.3f}", flush=True)
    return rows, records, samples


def run_external_ladder(
    game_name: str,
    model: torch.nn.Module,
    device: torch.device,
    *,
    engine: dict[str, Any] | None,
    ladder: dict[str, Any],
    game_id_prefix: str,
    opponents=(),
    max_considered_actions: int | None = None,
    on_tier_done: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Play the external ladder and return the report body and selected sample games."""
    spec = ladder["games"][game_name]
    k_width = int(spec.get("max_considered_actions", 16) if max_considered_actions is None else max_considered_actions)
    if k_width < 2:
        raise ValueError(f"max_considered_actions must be >= 2, got {k_width}")
    tier_spec = {**spec, "max_considered_actions": k_width}
    our_evals, pairs = int(spec["our_evals"]), int(spec["pairs"])
    rows: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    games_done = evals_done = 0
    for idx, tier in enumerate(spec["tiers"] if engine is not None else []):
        row, games, nn_rows = _PLAY_TIER[engine["name"]](model, device, engine, tier, tier_spec)
        if int(row["games"]) != 2 * pairs or len(games) != 2 * pairs:
            raise RuntimeError(f"{game_name} tier {tier} played {row['games']} games, expected {2 * pairs}")
        wins_eq = float(row["wins"]) + 0.5 * float(row["draws"])
        rows.append({"weights": "raw", "our_evals": our_evals, "wilson_lcb95": wilson_one_sided_lcb(wins_eq, int(row["games"])), **row})
        for i, game_record in enumerate(games):
            sample = _sample_game_record(f"{game_id_prefix}_t{idx}_g{i}", game_record)
            record = {**sample, "tier": idx, "opening_id": i // 2}
            if "final_score" in game_record:
                record.update(final_score=game_record["final_score"], dead=game_record["dead"])
            records.append(record)
        if tier["sample"] and len(samples) < MAX_SAMPLE_GAMES:
            # Walk through openings and alternate colours so the samples show different games.
            pick = 2 * (len(samples) % pairs) + len(samples) % 2
            samples.append(_sample_game_record(f"{game_id_prefix}_t{idx}_g{pick}", games[pick]))
        games_done += int(row["games"])
        evals_done += int(nn_rows)
        print(
            f"[hub_eval:{game_name}] tier {idx + 1}/{len(spec['tiers'])} {tier}: {100.0 * float(row['score']):.1f}% "
            f"(W{row['wins']}-D{row['draws']}-L{row['losses']})",
            flush=True,
        )
        if on_tier_done is not None:
            on_tier_done(games_done, evals_done)
        if stops_ladder(spec, row["score"]):
            break

    wins, draws, losses = (sum(int(r[k]) for r in rows) for k in ("wins", "draws", "losses"))
    report = {
        "game": game_name, "games": records,
        "ladder_version": report_ladder_version(ladder, opponents),
        "engine": {"name": engine["name"], "binary_sha256": compute_file_sha256(engine["binary"])} if engine else None,
        "games_played": games_done,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": (wins + 0.5 * draws) / games_done if games_done else None,
        str(spec["rows_key"]): rows,
    }
    if k_width != 16:
        report["max_considered_actions"] = k_width
    return report, samples
