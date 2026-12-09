from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
from minimax_flow.external_binaries import engine_binary
from minimax_flow.games import GAMES
from minimax_flow.pb_bvw import CONTINUAL_DEFAULT_ROUNDS, PBBVWConfig, apply_continual_selfplay_preset

REPO = Path(__file__).resolve().parents[1]

ARM_SPECS: dict[str, dict] = {
    "GM15_b3c320": {
        "arch": "u_dw_ray",
        "d_model": 320,
        "n_heads": 5,
        "depth": 9,
        "n_outer_override": 3,
        "d_outer_override": 320,
        "d_inner_override": 160,
        "n_heads_override": 5,
        "ffn_hidden_override": 320,
        "pos_mode": "edge_dist",
        "edge_dist_k": 8,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 5.0e-4,
    },
    "GM15_b4c384": {
        "arch": "u_dw_ray",
        "d_model": 384,
        "n_heads": 6,
        "depth": 12,
        "n_outer_override": 4,
        "d_outer_override": 384,
        "d_inner_override": 192,
        "n_heads_override": 6,
        "ffn_hidden_override": 512,
        "pos_mode": "edge_dist",
        "edge_dist_k": 8,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 5.0e-4,
    },
    "GM15_b6c512": {
        "arch": "u_dw_ray",
        "d_model": 512,
        "n_heads": 8,
        "depth": 18,
        "n_outer_override": 6,
        "d_outer_override": 512,
        "d_inner_override": 256,
        "n_heads_override": 8,
        "ffn_hidden_override": 768,
        "pos_mode": "edge_dist",
        "edge_dist_k": 8,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 4.0e-4,
    },
}


SPECS: dict[str, dict] = {
    "GM15_b3c320": {**ARM_SPECS["GM15_b3c320"], "lr_warmup_rounds": 8, "default_rounds": 512, "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000)},
    "GM15_b4c384": {**ARM_SPECS["GM15_b4c384"], "lr_warmup_rounds": 12, "default_rounds": 512, "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000)},
    "GM15_b6c512": {**ARM_SPECS["GM15_b6c512"], "lr_warmup_rounds": 16, "default_rounds": 512, "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000)},
}


def save_tag_for(arm: str, *, seed: int, continual: bool = False) -> str:
    mode_tag = "allrules_cont" if continual else "allrules"
    return f"{arm}_{mode_tag}_s{int(seed)}"


def load_rule_eval_moves(path: Path, expected_rule: int | None = None) -> list[list[int]]:
    game = GAMES["gomoku15_multirule"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if expected_rule is not None and "rule" in payload and int(payload["rule"]) != int(expected_rule):
        raise ValueError(f"Opening file {path} declares rule={payload['rule']}, expected rule={expected_rule}")
    default_rule = int(payload.get("rule", 0 if expected_rule is None else int(expected_rule)))
    out: list[list[int]] = []
    for idx, rec in enumerate(payload["openings"]):
        if expected_rule is not None and "rule" in rec and int(rec["rule"]) != int(expected_rule):
            raise ValueError(f"Opening {idx} in {path} declares rule={rec['rule']}, expected rule={expected_rule}")
        rule = int(expected_rule) if expected_rule is not None else int(rec.get("rule", default_rule))
        mvs = [int(m) for m in rec["moves"]]
        st = game.state_from_moves(rule, mvs) if mvs else game.initial_state(rule)
        if game.terminal_value(st) is not None:
            raise ValueError(f"Terminated eval opening not allowed in {path}: rule={rule} moves={mvs}")
        out.append(mvs)
    if not out:
        raise ValueError(f"Empty multi-rule eval opening suite: {path}")
    return out


def build_gm15_cfg(
    spec: dict,
    *,
    lr_total_rounds: int,
    n_evals_full: int = 32,
    n_evals_fast: int = 1,
    max_considered_actions: int = 16,
    compile_eval: bool = True,
    compile_eval_mode: str = "reduce-overhead",
    compile_train: bool = False,
    compile_train_mode: str = "default",
    use_grad_checkpoint: bool = True,
    n_parallel_sp: int = 256,
    root_buf_cap: int = 500000,
    swa_scale: int | None = None,
    swa_start_round: int = 32,
    publish_swa_actor: bool = False,
    fast_move_temp_early: float = 0.5,
    fast_move_temp_end: float = 0.15,
    fast_move_temp_halflife: float = 0.0,
    continual: bool = False,
    lr_decay_rounds: int = 256,
    migrate_continual: bool = False,
    auto_scale_evals_full: bool = False,
    value_loss_weight: float = 1.0,
    target_reuse: float = 0.0,
) -> PBBVWConfig:
    eff_swa_scale = 64 if swa_scale is None else int(swa_scale)
    cfg = PBBVWConfig(
        arch=str(spec["arch"]),
        d_model=int(spec["d_model"]),
        n_heads=int(spec["n_heads"]),
        depth=int(spec["depth"]),
        pos_mode=str(spec["pos_mode"]),
        edge_dist_k=int(spec["edge_dist_k"]),
        stem_mode="none",
        loop_mid_iters=int(spec["loop_mid_iters"]),
        loop_train_iters=tuple(int(x) for x in spec["loop_train_iters"]),
        d_inner_override=int(spec["d_inner_override"]),
        n_outer_override=int(spec["n_outer_override"]),
        ffn_hidden_override=int(spec["ffn_hidden_override"]),
        cond_mode=str(spec["cond_mode"]),
        cond_start_layer=int(spec["cond_start_layer"]),
        cond_norm=bool(spec["cond_norm"]),
        lr=float(spec["lr"]),
        lr_schedule="cosine",
        lr_min_ratio=0.1,
        lr_warmup_rounds=int(spec["lr_warmup_rounds"]),
        lr_total_rounds=int(lr_total_rounds),
        gate_lr_mult=10.0,
        gate_weight_decay=0.0,
        gate_min_floor=0.0,
        swa_scale=eff_swa_scale,
        swa_every=1,
        swa_start_round=int(swa_start_round),
        publish_swa_actor=bool(publish_swa_actor),
        n_evals_full=int(n_evals_full),
        n_evals_fast=int(n_evals_fast),
        max_considered_actions=int(max_considered_actions),
        p_full_mode="uniform",
        p_full_search=0.25,
        intra_tree_policy=True,
        intra_tree_min_visits=2,
        intra_scale_mode="prop",
        two_fold_replay=True,
        value_target_mode="mix50",
        field_balance_mode="interface_fixed",
        field_grad_target=0.035,
        field_balance_ema=0.90,
        field_weight=0.0,
        value_loss_weight=float(value_loss_weight),
        target_reuse=float(target_reuse),
        ownership_mode="stones",
        node_batch_size=256,
        td_batch_size=256,
        td_batch_trajs=12,
        n_parallel_sp=int(n_parallel_sp),
        root_buf_cap=int(root_buf_cap),
        use_d4=True,
        allow_fp16=True,
        use_proof_bounds=True,
        use_dag=False,
        use_grad_checkpoint=bool(use_grad_checkpoint),
        value_bins=3,
        train_fast_value_field=False,
        c_visit=50.0,
        c_scale=1.0,
        pass_token_mode="legacy",
        tau_schedule_evals=0,
        fast_search_add_gumbel=False,
        fast_move_temp_early=float(fast_move_temp_early),
        fast_move_temp_end=float(fast_move_temp_end),
        fast_move_temp_halflife=float(fast_move_temp_halflife),
        compile_eval=bool(compile_eval),
        compile_eval_mode=str(compile_eval_mode),
        compile_train=bool(compile_train),
        compile_train_mode=str(compile_train_mode),
    )
    if continual:
        apply_continual_selfplay_preset(
            cfg,
            "gomoku15_multirule",
            lr_decay_rounds=int(lr_decay_rounds),
            root_buf_cap=int(root_buf_cap),
            allow_schedule_migration=bool(migrate_continual),
            auto_scale_evals_full=bool(auto_scale_evals_full),
            swa_scale=swa_scale,
            publish_swa_actor=bool(publish_swa_actor),
        )
    return cfg


def resolve_round_horizon(args: argparse.Namespace) -> tuple[int, int]:
    """Return `(planned rounds, LR horizon)`; `--continual` has no real horizon, only a large loop bound."""
    if args.continual:
        rounds = int(args.rounds) if int(args.rounds) > 0 else int(CONTINUAL_DEFAULT_ROUNDS)
        return rounds, rounds
    rounds = int(args.rounds) if int(args.rounds) > 0 else int(SPECS[args.arm]["default_rounds"])
    return rounds, int(args.lr_total_rounds) if int(args.lr_total_rounds) > 0 else 512


def train_cfg_from_args(args: argparse.Namespace, device: torch.device) -> PBBVWConfig:
    """Build the exact training config of `--mode train`; the Hub task runner calls this too, so both stay identical."""
    _, lr_total_rounds = resolve_round_horizon(args)
    eff_buf_cap = int(args.root_buf_cap) if int(args.root_buf_cap) > 0 else (0 if args.continual else 500000)
    use_grad_ckpt = (device.type == "cuda") if args.grad_checkpoint == "auto" else (args.grad_checkpoint == "on")
    compile_eval = args.compile_eval != "off"
    compile_eval_mode = "reduce-overhead" if args.compile_eval == "on" else args.compile_eval
    if compile_eval_mode == "off":
        compile_eval_mode = "default"
    compile_train = args.compile_train != "off"
    compile_train_mode = "default" if args.compile_train == "on" else args.compile_train
    if compile_train_mode == "off":
        compile_train_mode = "default"

    raw_swa_scale = int(getattr(args, "swa_scale", -1))
    swa_scale_override = None if raw_swa_scale < 0 else raw_swa_scale
    pub_swa_mode = str(getattr(args, "publish_swa_actor", "auto"))
    publish_swa_actor = pub_swa_mode == "on"

    n_evals_fast = int(getattr(args, "n_evals_fast", 1))
    if n_evals_fast < 1:
        raise ValueError(f"n_evals_fast must be >= 1, got {n_evals_fast!r}")
    max_considered_actions = int(getattr(args, "max_considered_actions", 16))
    if max_considered_actions < 2:
        raise ValueError(f"max_considered_actions must be >= 2, got {max_considered_actions!r}")

    return build_gm15_cfg(
        SPECS[args.arm],
        lr_total_rounds=lr_total_rounds,
        n_evals_full=int(args.n_evals_full),
        n_evals_fast=n_evals_fast,
        max_considered_actions=max_considered_actions,
        compile_eval=compile_eval,
        compile_eval_mode=compile_eval_mode,
        compile_train=compile_train,
        compile_train_mode=compile_train_mode,
        use_grad_checkpoint=use_grad_ckpt,
        n_parallel_sp=int(args.n_parallel_sp),
        root_buf_cap=eff_buf_cap,
        swa_scale=swa_scale_override,
        publish_swa_actor=publish_swa_actor,
        continual=bool(args.continual),
        lr_decay_rounds=int(args.lr_decay_rounds),
        migrate_continual=bool(args.migrate_continual) or (args.migrate_from is not None),
        auto_scale_evals_full=bool(getattr(args, "auto_scale_evals_full", False)),
        value_loss_weight=float(getattr(args, "value_loss_weight", 1.0)),
        target_reuse=float(getattr(args, "target_reuse", 0.0)),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "train", "eval"], required=True)
    ap.add_argument("--arm", choices=sorted(SPECS), default="GM15_b3c320")
    ap.add_argument("--save-dir", default="/tmp/gm15_allrules")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--lr-total-rounds", type=int, default=512)
    ap.add_argument("--stop-after-round", type=int, default=0)
    ap.add_argument("--evals-per-round", type=int, default=32000)
    ap.add_argument("--train-steps", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--checkpoint-every", type=int, default=8)
    ap.add_argument("--n-parallel-sp", type=int, default=256)
    ap.add_argument("--n-evals-full", type=int, default=32)
    ap.add_argument("--n-evals-fast", type=int, default=1)
    ap.add_argument("--max-considered-actions", type=int, default=16)
    ap.add_argument("--auto-scale-evals-full", action="store_true")
    ap.add_argument("--value-loss-weight", type=float, default=1.0)
    ap.add_argument("--target-reuse", type=float, default=0.0)
    ap.add_argument("--milestones", default="")
    ap.add_argument("--continual", action="store_true", help="Enable horizon-free inv_sqrt LR, power-law replay window, and pure-rule openings.")
    ap.add_argument("--lr-decay-rounds", type=int, default=256)
    ap.add_argument("--migrate-continual", action="store_true", help="Allow migrating a legacy cosine resume checkpoint to continual mode.")
    ap.add_argument("--migrate-from", type=Path, default=None, help="Explicit legacy *_resume.pt checkpoint path to migrate into continual mode.")
    ap.add_argument("--root-buf-cap", type=int, default=0)
    ap.add_argument("--swa-scale", type=int, default=-1, help="Override SWA/EMA window scale (-1 keeps recipe/continual default; 0 disables SWA).")
    ap.add_argument(
        "--publish-swa-actor",
        choices=["auto", "on", "off"],
        default="auto",
        help="Publish SWA/EMA weights to Actor/Evaluator spool ('auto' follows preset, currently off).",
    )
    ap.add_argument("--external-restart-prob", type=float, default=-1.0)
    ap.add_argument("--train-openings-file", default=str(REPO / "data" / "gomoku15_multirule_train.json"))
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--compile-eval", choices=["on", "off", "default", "reduce-overhead"], default="reduce-overhead")
    ap.add_argument("--compile-train", choices=["on", "off", "default", "reduce-overhead"], default="off")
    ap.add_argument("--milestone", type=int, default=0)
    ap.add_argument("--our-eval-m", type=int, default=64)
    ap.add_argument("--ladder-eval-m", type=int, default=32)
    ap.add_argument("--rapfi-bin", default=str(engine_binary("rapfi")))
    ap.add_argument("--rapfi-nodes", default="64,256,1024")
    ap.add_argument("--rapfi-pairs", type=int, default=20)
    ap.add_argument("--rapfi-weights", choices=["auto", "raw", "swa"], default="raw")
    ap.add_argument("--skip-rapfi", action="store_true")
    ap.add_argument("--out-file", default="")
    ap.add_argument("--actor-spool-dir", type=Path, default=None)
    ap.add_argument("--max-model-lag", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    return ap
