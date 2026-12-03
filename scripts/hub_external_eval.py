"""Fixed external-engine ladder shared by every Hub training run (Rapfi / Pikafish / KataGo)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.batched_external_eval import play_paired_pikafish_openings_batched, play_paired_rapfi_multirule_batched
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_RENJU, RULE_STANDARD
from minimax_flow.idea30_kit import compute_file_sha256, paired_stats_full, wilson_one_sided_lcb
from minimax_flow.katago_gtp import KataGoGTPPlayer, play_vs_katago
from minimax_flow.pb_bvw import GumbelSearchAgent
from minimax_flow.xiangqi import XiangqiGame
from scripts.run_gomoku15_multirule_scale import load_rule_eval_moves
from scripts.run_xiangqi_scale import load_xq_eval_openings

# The only definition of what Hub runs are rated against. Changing an existing tier breaks comparability with
# every rating already published, so only append new tiers. `tengen-worker` embeds the same file to know which
# KataGo networks a node needs.
LADDER_PATH = REPO / "data" / "external_eval_ladder.json"
MAX_SAMPLE_GAMES = 6

ENGINE_ENV = {"rapfi": "TENGEN_RAPFI_BIN", "pikafish": "TENGEN_PIKAFISH_BIN", "katago": "TENGEN_KATAGO_BIN"}
KATAGO_NETS_ENV = "TENGEN_KATAGO_NETS_DIR"

# Gomoku rule name -> (engine rule id, Gomocup rule id understood by Rapfi)
_GOMOKU_RULES = {"freestyle": (RULE_FREESTYLE, 0), "standard": (RULE_STANDARD, 1), "renju": (RULE_RENJU, 4)}


class ExternalEngineMissingError(RuntimeError):
    """This node cannot play the external ladder of the leased game."""


def load_ladder(path: Path = LADDER_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def _play_rapfi_tier(model, device, engine, tier, spec) -> tuple[dict, list[dict], int]:
    our_evals, pairs = spec["our_evals"], spec["pairs"]
    game = GAMES["gomoku15_multirule"]
    rule_name = str(tier["rule_name"])
    rule_id = _GOMOKU_RULES[rule_name][0]
    nodes = int(tier["rapfi_max_node"])
    openings = load_rule_eval_moves(REPO / "data" / f"gomoku15_eval_{rule_name}_50.json", expected_rule=rule_id)[:pairs]
    agent = GumbelSearchAgent(game, model, device, budget_evals=our_evals, max_considered_actions=16, use_proof_bounds=True)
    games: list[dict] = []
    res = play_paired_rapfi_multirule_batched(
        agent, rule=rule_id, openings_moves=openings, binary_path=engine["binary"], max_node=nodes,
        max_workers=spec["batch_size"], max_batch=spec["batch_size"], games_out=games,
    )
    for g in games:
        g["moves_uci"] = [f"{chr(ord('A') + m % 15)}{m // 15 + 1}" for m in g["moves"]]
        g["opponent"], g["rule"] = f"Rapfi (nodes={nodes})", rule_name
    return {"rule_name": rule_name, "rapfi_max_node": nodes, **res}, games, agent.stats_nn_rows


def _play_pikafish_tier(model, device, engine, tier, spec) -> tuple[dict, list[dict], int]:
    our_evals, pairs = spec["our_evals"], spec["pairs"]
    game = XiangqiGame(max_moves=0)
    nodes = int(tier["pikafish_nodes"])
    _, op_moves = load_xq_eval_openings(REPO / "data" / "xiangqi_balanced_eval_50.json")
    agent = GumbelSearchAgent(game, model, device, budget_evals=our_evals, max_considered_actions=16, use_proof_bounds=True)
    games: list[dict] = []
    res = play_paired_pikafish_openings_batched(
        agent, op_moves[:pairs], binary_path=engine["binary"], nodes=nodes,
        max_workers=spec["batch_size"], max_batch=spec["batch_size"], games_out=games,
    )
    for g in games:
        g["opponent"], g["rule"] = f"Pikafish (nodes={nodes})", "standard"
    return {"pikafish_nodes": nodes, **res}, games, agent.stats_nn_rows


def _play_katago_tier(model, device, engine, tier, spec) -> tuple[dict, list[dict], int]:
    our_evals, pairs = spec["our_evals"], spec["pairs"]
    game = Go9Game(max_moves=200)
    label, visits = str(tier["opponent_label"]), int(tier["opponent_visits"])
    payload = json.loads((REPO / "data" / "go9_eval_50.json").read_text(encoding="utf-8"))
    openings = [[int(m) for m in rec["moves"]] for rec in payload["openings"]][:pairs]
    agent = GumbelSearchAgent(game, model, device, budget_evals=our_evals, max_considered_actions=16)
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


def run_external_ladder(
    game_name: str,
    model: torch.nn.Module,
    device: torch.device,
    *,
    engine: dict[str, Any],
    ladder: dict[str, Any],
    game_id_prefix: str,
    on_tier_done: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Play every fixed tier of `game_name`; return the report body and one sample game per selected tier."""
    spec = ladder["games"][game_name]
    our_evals, pairs = int(spec["our_evals"]), int(spec["pairs"])
    rows: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    games_done = evals_done = 0
    for idx, tier in enumerate(spec["tiers"]):
        row, games, nn_rows = _PLAY_TIER[engine["name"]](model, device, engine, tier, spec)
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

    wins, draws, losses = (sum(int(r[k]) for r in rows) for k in ("wins", "draws", "losses"))
    report = {
        "game": game_name, "games": records,
        "ladder_version": int(ladder["version"]),
        "engine": {"name": engine["name"], "binary_sha256": compute_file_sha256(engine["binary"])},
        "games_played": games_done,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": (wins + 0.5 * draws) / games_done,
        str(spec["rows_key"]): rows,
    }
    return report, samples
