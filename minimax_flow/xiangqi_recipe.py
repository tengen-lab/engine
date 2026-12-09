from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
from minimax_flow.external_binaries import engine_binary
from minimax_flow.pb_bvw import CONTINUAL_DEFAULT_ROUNDS, PBBVWConfig, apply_continual_selfplay_preset

REPO = Path(__file__).resolve().parents[1]

XQ_SPECS: dict[str, dict] = {
    "XQ_b3c320": {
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
        "edge_dist_k": 9,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 5.0e-4,
        "lr_warmup_rounds": 8,
        "default_rounds": 256,
        "default_milestones": (1024000, 2048000, 4096000, 8192000),
    },
    "XQ_b4c384": {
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
        "edge_dist_k": 9,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 5.0e-4,
        "lr_warmup_rounds": 16,
        "default_rounds": 512,
        "default_milestones": (1024000, 2048000, 4096000, 8192000, 16384000),
    },
    "XQ_b6c512": {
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
        "edge_dist_k": 9,
        "loop_mid_iters": 1,
        "loop_train_iters": (),
        "cond_mode": "sc_ada",
        "cond_start_layer": 1,
        "cond_norm": False,
        "lr": 4.0e-4,
        "lr_warmup_rounds": 24,
        "default_rounds": 512,
        "default_milestones": (1024000, 2048000, 4096000, 8192000, 16384000),
    },
}


def save_tag_for(arm: str, *, seed: int, continual: bool = False) -> str:
    mode_tag = "cont" if continual else "bal"
    return f"{arm}_r6b_{mode_tag}_s{int(seed)}"


def load_xq_eval_openings(path: Path) -> tuple[list[bytes], list[list[str]]]:
    from minimax_flow.xiangqi import XiangqiGame

    g_chk = XiangqiGame(max_moves=0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    states: list[bytes] = []
    moves_list: list[list[str]] = []
    for rec in payload["openings"]:
        raw_st = bytes.fromhex(rec["state_hex"])
        mvs = [str(m) for m in rec["moves"]]
        replayed = g_chk.initial_state()
        for mv_str in mvs:
            act = g_chk.uci_to_action(replayed, mv_str)
            replayed = g_chk.step(replayed, act)
        if replayed != raw_st:
            raise ValueError(f"Inconsistent state_hex vs moves={mvs!r} in {path}")
        if g_chk.terminal_value(replayed) is not None:
            raise ValueError(f"Terminal opening moves={mvs!r} in {path}")
        states.append(raw_st)
        moves_list.append(mvs)
    if not states:
        raise ValueError(f"Empty Xiangqi eval suite: {path}")
    return states, moves_list


def build_xq_cfg(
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
    tau_schedule_evals: int = 0,
    swa_scale: int | None = None,
    swa_start_round: int = 24,
    publish_swa_actor: bool = False,
    continual: bool = False,
    lr_decay_rounds: int = 256,
    migrate_continual: bool = False,
    auto_scale_evals_full: bool = False,
    value_loss_weight: float = 1.0,
    target_reuse: float = 0.0,
    game_name: str = "xiangqi",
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
        tau_schedule_evals=int(tau_schedule_evals),
        fast_search_add_gumbel=False,
        fast_move_temp_early=0.5,
        fast_move_temp_end=0.15,
        fast_move_temp_halflife=0.0,
        compile_eval=bool(compile_eval),
        compile_eval_mode=str(compile_eval_mode),
        compile_train=bool(compile_train),
        compile_train_mode=str(compile_train_mode),
    )
    if continual:
        apply_continual_selfplay_preset(
            cfg,
            game_name,
            lr_decay_rounds=int(lr_decay_rounds),
            root_buf_cap=int(root_buf_cap),
            allow_schedule_migration=bool(migrate_continual),
            auto_scale_evals_full=bool(auto_scale_evals_full),
            swa_scale=swa_scale,
            publish_swa_actor=bool(publish_swa_actor),
        )
    return cfg


def _default_pikafish_bin() -> str:
    return str(engine_binary("pikafish"))


def resolve_round_horizon(args: argparse.Namespace) -> tuple[int, int]:
    """Return `(planned rounds, LR horizon)`; `--continual` has no real horizon, only a large loop bound."""
    if args.continual:
        rounds = int(args.rounds) if int(args.rounds) > 0 else int(CONTINUAL_DEFAULT_ROUNDS)
        return rounds, rounds
    rounds = int(args.rounds) if int(args.rounds) > 0 else int(XQ_SPECS[args.arm]["default_rounds"])
    return rounds, int(args.lr_total_rounds) if int(args.lr_total_rounds) > 0 else rounds


def train_cfg_from_args(
    args: argparse.Namespace,
    device: torch.device,
    *,
    spec: dict | None = None,
    game_name: str = "xiangqi",
) -> PBBVWConfig:
    """Build the exact training config of `--mode train`; the Hub task runner calls this too, so both stay identical.

    `spec` / `game_name` let the Hub apply the same recipe to small networks of games without their own scale script.
    """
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

    return build_xq_cfg(
        spec if spec is not None else XQ_SPECS[args.arm],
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
        tau_schedule_evals=int(args.tau_schedule_evals),
        swa_scale=swa_scale_override,
        publish_swa_actor=publish_swa_actor,
        continual=bool(args.continual),
        lr_decay_rounds=int(args.lr_decay_rounds),
        migrate_continual=bool(args.migrate_continual) or (args.migrate_from is not None),
        auto_scale_evals_full=bool(getattr(args, "auto_scale_evals_full", False)),
        value_loss_weight=float(getattr(args, "value_loss_weight", 1.0)),
        target_reuse=float(getattr(args, "target_reuse", 0.0)),
        game_name=game_name,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "train", "eval"], required=True)
    ap.add_argument("--arm", choices=sorted(XQ_SPECS), default="XQ_b3c320")
    ap.add_argument("--save-dir", default="/tmp/xq_scale")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--lr-total-rounds", type=int, default=256)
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
    ap.add_argument("--external-restart-prob", type=float, default=-1.0)
    ap.add_argument("--train-openings-file", default=str(REPO / "data" / "xiangqi_balanced_train.json"))
    ap.add_argument("--eval-openings-file", default=str(REPO / "data" / "xiangqi_balanced_eval_50.json"))
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--compile-eval", choices=["on", "off", "default", "reduce-overhead"], default="reduce-overhead")
    ap.add_argument("--compile-train", choices=["on", "off", "default", "reduce-overhead"], default="off")
    ap.add_argument("--milestone", type=int, default=0)
    ap.add_argument("--arena-batch-size", type=int, default=32)
    ap.add_argument("--pikafish-bin", default=_default_pikafish_bin())
    ap.add_argument("--pikafish-nodes-m64", default="100,500,2000")
    ap.add_argument("--pikafish-nodes-m256", default="100,500,2000,10000")
    ap.add_argument("--pikafish-pairs", type=int, default=15)
    ap.add_argument("--pikafish-weights", choices=["auto", "raw", "swa"], default="raw")
    ap.add_argument("--skip-pikafish", action="store_true")
    ap.add_argument("--out-file", default="")
    ap.add_argument("--actor-spool-dir", type=Path, default=None)
    ap.add_argument("--max-model-lag", type=int, default=8)
    ap.add_argument("--root-buf-cap", type=int, default=0)
    ap.add_argument("--swa-scale", type=int, default=-1, help="Override SWA/EMA window scale (-1 keeps recipe/continual default; 0 disables SWA).")
    ap.add_argument(
        "--publish-swa-actor",
        choices=["auto", "on", "off"],
        default="auto",
        help="Publish SWA/EMA weights to Actor/Evaluator spool ('auto' follows preset, currently off).",
    )
    ap.add_argument("--tau-schedule-evals", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    return ap
