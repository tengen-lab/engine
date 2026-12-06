#!/usr/bin/env python3
"""Paired head-to-head evaluation for same-round SWA vs raw extracted from a single resume.pt (or two checkpoints).

Exports both weights through `save_actor_weights` -> `load_actor_weights` by default so the bfloat16 rounding matches
production Actor/Evaluator artifacts bit-for-bit, runs batched paired matches via `LadderInference` (one instance per
side to avoid cross-weight copy thrashing), and measures policy entropy/KL and WDL MSE on the opening positions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.actor_weights import load_actor_weights, save_actor_weights
from minimax_flow.games import GAMES
from minimax_flow.idea30_kit import paired_stats_full, save_json_atomic, wilson_one_sided_lcb
from minimax_flow.pb_bvw import GumbelSearchAgent, _build_gumbel_model_and_eval
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_recipe import XQ_SPECS, build_xq_cfg, load_xq_eval_openings
from scripts.hub_eval_inference import LadderInference


@dataclass
class _MatchSlot:
    state: Any
    opening_len: int
    moves: list[int]
    a_is_first: bool
    result_a: float | None = None


def _estimate_ema_lag(swa_scale: int, swa_count: int) -> float | None:
    if swa_scale <= 0 or swa_count <= 0:
        return None
    if swa_count <= swa_scale:
        return 0.5 * (swa_count - 1)
    # Exact lag after swa_scale equal-weight warmup followed by (swa_count - swa_scale) EMA steps of 1/swa_scale.
    s = float(swa_scale)
    j = swa_count - swa_scale
    decay = ((s - 1.0) / s) ** j
    return (s - 1.0) - (0.5 * (s - 1.0)) * decay


def _elo_from_score(score: float) -> float | None:
    if score <= 0.0 or score >= 1.0:
        return None
    return -400.0 * math.log10((1.0 / score) - 1.0)


def _load_openings(game_name: str, openings_file: Path, pairs: int) -> tuple[Any, Any, list[list[int]]]:
    if game_name == "xiangqi":
        game = XiangqiGame(max_moves=0)
        _, moves_uci = load_xq_eval_openings(openings_file)
        openings: list[list[int]] = []
        for uci_seq in moves_uci:
            st = game.initial_state()
            acts: list[int] = []
            for mv in uci_seq:
                a = game.uci_to_action(st, mv)
                acts.append(a)
                st = game.step(st, a)
            openings.append(acts)
        if pairs > len(openings):
            raise ValueError(f"Requested pairs={pairs}, but {openings_file} only has {len(openings)} openings")
        return game, game.initial_state(), openings[:pairs]
    raise ValueError(f"Unsupported game {game_name!r} (currently supports 'xiangqi')")


def _prepare_models_from_resume(
    resume_path: Path,
    *,
    game_name: str,
    arm: str,
    device: torch.device,
    weight_rounding: str,
) -> tuple[Any, torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    if game_name != "xiangqi" or arm not in XQ_SPECS:
        raise ValueError(f"Unsupported game={game_name!r} arm={arm!r}; known arms: {sorted(XQ_SPECS)}")
    cfg = build_xq_cfg(
        XQ_SPECS[arm],
        lr_total_rounds=1,
        compile_eval=False,
        compile_train=False,
        use_grad_checkpoint=False,
        continual=True,
    )
    game = GAMES[game_name]
    ck = torch.load(resume_path, map_location="cpu", weights_only=False)
    ck_swa = ck.get("swa_params")
    ck_swa_count = int(ck.get("swa_count", 0))
    ck_swa_scale = int(ck.get("swa_scale", 0))
    if ck_swa is None or ck_swa_count <= 0:
        raise ValueError(f"Checkpoint {resume_path} has no active swa_params (swa_count={ck_swa_count})")

    meta = {
        "source": "resume",
        "resume_path": str(resume_path),
        "round": int(ck.get("round", 0)),
        "cum_evals": int(ck.get("cum_evals", 0)),
        "swa_scale": ck_swa_scale,
        "swa_count": ck_swa_count,
        "estimated_swa_lag_rounds": _estimate_ema_lag(ck_swa_scale, ck_swa_count),
        "weight_rounding": weight_rounding,
    }

    model_raw, _, _ = _build_gumbel_model_and_eval(game, cfg, device)
    model_raw.load_state_dict(ck["model"], strict=True)
    model_swa, _, _ = _build_gumbel_model_and_eval(game, cfg, device)

    if weight_rounding == "actor_bf16":
        with tempfile.TemporaryDirectory() as td:
            raw_sf = Path(td) / "raw.safetensors"
            swa_sf = Path(td) / "swa.safetensors"
            save_actor_weights(raw_sf, model_raw, game_name, arm, cfg)
            save_actor_weights(swa_sf, model_raw, game_name, arm, cfg, swa_params=ck_swa, swa_count=ck_swa_count)
            model_raw.load_state_dict(load_actor_weights(raw_sf, device=device), strict=True)
            model_swa.load_state_dict(load_actor_weights(swa_sf, device=device), strict=True)
    elif weight_rounding == "fp32":
        from minimax_flow.actor_weights import build_swa_state_dict

        model_swa.load_state_dict(build_swa_state_dict(model_raw, ck_swa), strict=True)
    else:
        raise ValueError(f"Unsupported weight_rounding={weight_rounding!r}")

    del ck
    return cfg, model_swa.eval(), model_raw.eval(), meta


def _prepare_models_from_ckpts(
    ckpt_a: Path,
    ckpt_b: Path,
    *,
    game_name: str,
    arm: str,
    device: torch.device,
) -> tuple[Any, torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    if game_name != "xiangqi" or arm not in XQ_SPECS:
        raise ValueError(f"Unsupported game={game_name!r} arm={arm!r}; known arms: {sorted(XQ_SPECS)}")
    cfg = build_xq_cfg(
        XQ_SPECS[arm],
        lr_total_rounds=1,
        compile_eval=False,
        compile_train=False,
        use_grad_checkpoint=False,
        continual=True,
    )
    game = GAMES[game_name]
    model_a, _, _ = _build_gumbel_model_and_eval(game, cfg, device)
    model_b, _, _ = _build_gumbel_model_and_eval(game, cfg, device)
    model_a.load_state_dict(load_actor_weights(ckpt_a, device=device), strict=True)
    model_b.load_state_dict(load_actor_weights(ckpt_b, device=device), strict=True)
    meta = {"source": "checkpoints", "ckpt_a": str(ckpt_a), "ckpt_b": str(ckpt_b)}
    return cfg, model_a.eval(), model_b.eval(), meta


@torch.no_grad()
def measure_root_distribution_shift(
    game: Any,
    states: list[Any],
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> dict[str, float]:
    """Compare raw policy entropy, KL(B || A), KL(A || B), top-1 agreement, and WDL MSE on fixed openings."""
    ent_a: list[float] = []
    ent_b: list[float] = []
    kl_b_to_a: list[float] = []
    kl_a_to_b: list[float] = []
    top1_agree = 0
    wdl_sq_err: list[float] = []
    v_sq_err: list[float] = []

    for start in range(0, len(states), batch_size):
        chunk = states[start : start + batch_size]
        toks = np.stack([game.encode_tokens(st) for st in chunk], axis=0)
        legal = np.stack([game.legal_mask(st) for st in chunk], axis=0)
        tok_t = torch.from_numpy(toks).to(device=device, dtype=torch.long)
        leg_t = torch.from_numpy(legal).to(device=device, dtype=torch.bool)

        def _eval_one(m: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = m(tok_t, leg_t, tau=1.0)
            logits = out["u"].float().masked_fill(~leg_t, -1e9)
            log_p = torch.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            v = out["v"].float()
            v_logits = out.get("v_logits")
            if v_logits is not None and v_logits.ndim == 2 and v_logits.shape[-1] == 3:
                wdl = torch.softmax(v_logits.float(), dim=-1)
            else:
                wdl = torch.stack([0.5 * (1.0 + v), torch.zeros_like(v), 0.5 * (1.0 - v)], dim=-1)
            return probs, log_p, torch.cat([wdl, v.unsqueeze(-1)], dim=-1)

        pa, lpa, va = _eval_one(model_a)
        pb, lpb, vb = _eval_one(model_b)

        ha = -(pa * lpa).where(leg_t, 0.0).sum(dim=-1)
        hb = -(pb * lpb).where(leg_t, 0.0).sum(dim=-1)
        kl_ba = (pb * (lpb - lpa)).where(leg_t, 0.0).sum(dim=-1).clamp_min(0.0)
        kl_ab = (pa * (lpa - lpb)).where(leg_t, 0.0).sum(dim=-1).clamp_min(0.0)

        ent_a.extend(ha.cpu().tolist())
        ent_b.extend(hb.cpu().tolist())
        kl_b_to_a.extend(kl_ba.cpu().tolist())
        kl_a_to_b.extend(kl_ab.cpu().tolist())
        top1_agree += int((pa.argmax(dim=-1) == pb.argmax(dim=-1)).sum().item())
        wdl_sq_err.extend(((va[:, :3] - vb[:, :3]) ** 2).mean(dim=-1).cpu().tolist())
        v_sq_err.extend(((va[:, 3] - vb[:, 3]) ** 2).cpu().tolist())

    mean_ha = float(np.mean(ent_a))
    mean_hb = float(np.mean(ent_b))
    return {
        "positions": len(states),
        "entropy_a": mean_ha,
        "entropy_b": mean_hb,
        "entropy_diff_a_minus_b": mean_ha - mean_hb,
        "kl_b_to_a": float(np.mean(kl_b_to_a)),
        "kl_a_to_b": float(np.mean(kl_a_to_b)),
        "top1_agreement": float(top1_agree / max(1, len(states))),
        "wdl_mse": float(np.mean(wdl_sq_err)),
        "v_mse": float(np.mean(v_sq_err)),
    }


def play_paired_match(
    game: Any,
    initial_state: Any,
    openings: list[list[int]],
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    device: torch.device,
    *,
    evals: int,
    max_batch: int = 128,
    use_cuda_graphs: bool = True,
) -> dict[str, Any]:
    started = perf_counter()
    slots: list[_MatchSlot] = []
    for opening in openings:
        st = initial_state
        for act in opening:
            st = game.step(st, act)
        for side in range(2):
            a_is_first = (side == 0) == (len(opening) % 2 == 0)
            slots.append(_MatchSlot(st, len(opening), list(opening), a_is_first))

    agent_a = GumbelSearchAgent(game, model_a, device, budget_evals=int(evals), use_proof_bounds=True)
    agent_b = GumbelSearchAgent(game, model_b, device, budget_evals=int(evals), use_proof_bounds=True)
    # Dedicated LadderInference per side avoids cross-weight `_foreach_copy_` on every ply.
    infer_a = LadderInference(game.name, device, enabled=use_cuda_graphs)
    infer_b = LadderInference(game.name, device, enabled=use_cuda_graphs)

    active = list(slots)
    done = 0
    last_log = perf_counter()
    while active:
        batch_a: list[_MatchSlot] = []
        batch_b: list[_MatchSlot] = []
        for slot in active:
            a_turn = (len(slot.moves) % 2 == 0) == slot.a_is_first
            (batch_a if a_turn else batch_b).append(slot)
        next_active: list[_MatchSlot] = []
        for infer, agent, batch in ((infer_a, agent_a, batch_a), (infer_b, agent_b, batch_b)):
            if not batch:
                continue
            actions = infer.select_actions(agent, [s.state for s in batch], max_batch=int(max_batch))
            for slot, action in zip(batch, actions, strict=True):
                slot.moves.append(int(action))
                slot.state = game.step(slot.state, int(action))
                term = game.terminal_value(slot.state)
                if term is None:
                    next_active.append(slot)
                else:
                    first_to_move = len(slot.moves) % 2 == 0
                    slot.result_a = float(term if first_to_move == slot.a_is_first else -term)
                    done += 1
        active = next_active
        now = perf_counter()
        if now - last_log >= 15.0 or not active:
            print(
                f"[paired_match] done={done}/{len(slots)} active={len(active)} "
                f"elapsed={now - started:.1f}s",
                flush=True,
            )
            last_log = now

    points = [1.0 if s.result_a > 0 else 0.0 if s.result_a < 0 else 0.5 for s in slots]
    lengths = [len(s.moves) - s.opening_len for s in slots]
    opening_scores = [0.5 * (a + b) for a, b in zip(points[::2], points[1::2], strict=True)]
    stats = paired_stats_full(opening_scores)
    score = float(sum(points) / len(points))
    se = stats["paired_se"]
    if se is not None:
        ci95_lo = max(0.0, score - 1.959963984540054 * float(se))
        ci95_hi = min(1.0, score + 1.959963984540054 * float(se))
        ci95_score: list[float | None] = [ci95_lo, ci95_hi]
        ci95_elo: list[float | None] = [_elo_from_score(ci95_lo), _elo_from_score(ci95_hi)]
    else:
        ci95_score = [None, None]
        ci95_elo = [None, None]
    return {
        "evals_per_move": int(evals),
        "pairs": len(opening_scores),
        "games": len(points),
        "wins_a": points.count(1.0),
        "draws": points.count(0.5),
        "losses_a": points.count(0.0),
        "score_a": score,
        "elo_a_minus_b": _elo_from_score(score),
        "ci95_score": ci95_score,
        "ci95_elo": ci95_elo,
        "wilson_lcb95": float(wilson_one_sided_lcb(sum(points), len(points))),
        "mean_plies": float(np.mean(lengths)),
        "wall_seconds": perf_counter() - started,
        **stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--resume", type=Path, help="Single *_resume.pt checkpoint; compares A=SWA vs B=raw.")
    src.add_argument("--ckpt-a", type=Path, help="First actor checkpoint (A); requires --ckpt-b.")
    ap.add_argument("--ckpt-b", type=Path, default=None, help="Second actor checkpoint (B).")
    ap.add_argument("--game", default="xiangqi")
    ap.add_argument("--arm", default="XQ_b6c512")
    ap.add_argument(
        "--openings-file",
        type=Path,
        default=REPO / "data" / "xiangqi_ladder_openings_124.json",
        help="Opening suite JSON (default: 124 held-out Xiangqi ladder openings = 248 games).",
    )
    ap.add_argument("--pairs", type=int, default=0, help="Number of openings to play (0 = all in --openings-file).")
    ap.add_argument("--evals", type=int, default=64, help="Gumbel MCTS evals per move for both sides.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--precision", choices=["actor_bf16", "fp32"], default="actor_bf16")
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.resume is not None:
        if args.ckpt_b is not None:
            raise ValueError("--ckpt-b cannot be combined with --resume")
        _, model_a, model_b, meta = _prepare_models_from_resume(
            args.resume, game_name=args.game, arm=args.arm, device=device, weight_rounding=args.precision,
        )
        label_a, label_b = "SWA", "raw"
    else:
        if args.ckpt_b is None:
            raise ValueError("--ckpt-a requires --ckpt-b")
        _, model_a, model_b, meta = _prepare_models_from_ckpts(
            args.ckpt_a, args.ckpt_b, game_name=args.game, arm=args.arm, device=device,
        )
        label_a, label_b = args.ckpt_a.name, args.ckpt_b.name

    raw_suite = json.loads(args.openings_file.read_text(encoding="utf-8"))
    n_avail = len(raw_suite.get("openings", []))
    pairs = n_avail if args.pairs <= 0 else int(args.pairs)
    game, initial, openings = _load_openings(args.game, args.openings_file, pairs)

    opening_states = []
    for opening in openings:
        st = initial
        for act in opening:
            st = game.step(st, act)
        opening_states.append(st)

    dist_shift = measure_root_distribution_shift(game, opening_states, model_a, model_b, device)
    match = play_paired_match(
        game,
        initial,
        openings,
        model_a,
        model_b,
        device,
        evals=args.evals,
        max_batch=args.batch_size,
        use_cuda_graphs=not args.no_cuda_graphs,
    )
    summary = {
        "game": args.game,
        "arm": args.arm,
        "label_a": label_a,
        "label_b": label_b,
        "openings_file": str(args.openings_file),
        "meta": meta,
        "root_distribution_shift": dist_shift,
        "match": match,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if args.out_json is not None:
        save_json_atomic(args.out_json, summary)


if __name__ == "__main__":
    main()
