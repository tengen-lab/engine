"""CLI for idea-0044 horizontal same-model search-elasticity probe (`M_next` vs `M_curr`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.actor_weights import load_actor_weights
from minimax_flow.auto_budget import run_budget_probe
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.gomoku_recipe import SPECS as GM_SPECS, load_rule_eval_moves
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_RENJU, RULE_STANDARD
from minimax_flow.idea30_kit import build_idea30_model, save_json_atomic
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_recipe import XQ_SPECS, load_xq_eval_openings
from scripts.hub_eval_inference import LadderInference


def _load_openings(game_name: str, pairs: int, opening_file: str | None = None):
    if game_name == "xiangqi":
        game = XiangqiGame(max_moves=0)
        fp = Path(opening_file) if opening_file else (REPO / "data" / "xiangqi_ladder_openings_124.json")
        _, texts = load_xq_eval_openings(fp)
        openings = []
        for moves in texts[:pairs]:
            st, acts = game.initial_state(), []
            for m in moves:
                acts.append(game.uci_to_action(st, m))
                st = game.step(st, acts[-1])
            openings.append(acts)
        return game, [("standard", game.initial_state(), openings)]
    if game_name == "gomoku15_multirule":
        game = GAMES["gomoku15_multirule"]
        per_rule = max(1, pairs // 3)
        out = []
        for rname, rid in (("freestyle", RULE_FREESTYLE), ("standard", RULE_STANDARD), ("renju", RULE_RENJU)):
            ops = load_rule_eval_moves(REPO / "data" / f"gomoku15_eval_{rname}_50.json", rid)[:per_rule]
            out.append((rname, game.initial_state(rid), ops))
        return game, out
    if game_name == "go9":
        game = Go9Game(max_moves=200)
        ops = [r["moves"] for r in json.loads((REPO / "data" / "go9_eval_50.json").read_text())["openings"]][:pairs]
        return game, [("tromp_taylor", game.initial_state(), ops)]
    raise ValueError(f"Unsupported game: {game_name!r}")


def _load_model(game, arm: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    specs = XQ_SPECS if game.name == "xiangqi" else GM_SPECS
    if arm not in specs:
        raise ValueError(f"Unknown arm {arm!r} for game {game.name!r}; expected one of {sorted(specs)}")
    model = build_idea30_model(game, specs[arm], pass_token_mode="legacy", value_bins=3).to(device).eval()
    if ckpt_path.suffix == ".safetensors":
        sd = load_actor_weights(ckpt_path)
    else:
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description="Run same-model horizontal budget elasticity probe (idea-0044)")
    ap.add_argument("--game", choices=["xiangqi", "gomoku15_multirule", "go9"], required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--from-evals", type=int, required=True)
    ap.add_argument("--to-evals", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--opening-file", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    game, openings_by_rule = _load_openings(args.game, args.pairs, args.opening_file)
    model = _load_model(game, args.arm, args.checkpoint, device)
    inference = LadderInference(args.game, device, enabled=(device.type == "cuda" and not args.no_cuda_graphs))

    def _select(agent, states, max_batch):
        return inference.select_actions(agent, states, max_batch=max_batch)

    res = run_budget_probe(
        game,
        model,
        device,
        from_evals=args.from_evals,
        to_evals=args.to_evals,
        openings_by_rule=openings_by_rule,
        min_pairs=min(16, args.pairs),
        max_batch=args.batch_size,
        select_actions_fn=_select,
    )
    res["arm"] = args.arm
    res["checkpoint"] = str(args.checkpoint)

    print(
        f"[budget_probe:{args.game}|{args.arm}] M={args.to_evals} vs M={args.from_evals}: "
        f"+{res['wins']} ={res['draws']} -{res['losses']} "
        f"score={res['score']*100:.2f}% (SE={(res['paired_se'] or 0)*100:.2f}%, "
        f"LCB95={(res['paired_lcb95'] or 0)*100:.2f}%, Elo={res['elo_diff_logistic']:+.1f}) "
        f"promote={res['promote']} ({res['reason']}) in {res['seconds']:.1f}s",
        flush=True,
    )
    if args.out is not None:
        save_json_atomic(args.out, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
