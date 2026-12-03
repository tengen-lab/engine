"""Chinese Xiangqi 10x9 scaling runner: XQ_b3c320 (U_dw_ray 3x320/160 + edge_dist_k=9 + Pure 6B) + Pikafish eval."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import minimax_flow.games  # noqa: F401
from minimax_flow.games import GAMES  # noqa: E402
from minimax_flow.idea30_kit import (  # noqa: E402
    Idea30Arena,
    _load_ladder_json_strict,
    build_idea30_model,
    compute_file_sha256,
    compute_openings_digest,
    fit_bradley_terry_elo,
    is_allowed_meta_player,
    is_reusable_suite_match,
    is_recorded_milestone,
    load_idea30_model_with_sha,
    paths_refer_to_same_target,
    resolve_eval_identities,
    resolve_milestone_swa_count,
    runtime_hardware_info,
    save_json_atomic,
    select_eval_checkpoint,
    state_dicts_equal,
    update_milestone_ladder_file,
    wilson_one_sided_lcb,
)
from minimax_flow.pb_bvw import (  # noqa: E402
    CONTINUAL_DEFAULT_ROUNDS,
    CONTINUAL_MILESTONES,
    GumbelSearchAgent,
    PBBVWConfig,
    apply_continual_selfplay_preset,
    experiment_lock,
    train_gumbel_az,
)
from minimax_flow.xiangqi_external import PikafishUCIPlayer, play_paired_pikafish_openings  # noqa: E402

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


def load_xq_train_restarts(path: Path) -> list[tuple[bytes, list[int]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    from minimax_flow.xiangqi import XiangqiGame
    game = XiangqiGame(max_moves=0)
    out = []
    for rec in payload["openings"]:
        st = game.initial_state()
        moves = []
        for uci in rec["moves"]:
            moves.append(game.uci_to_action(st, uci))
            st = game.step(st, moves[-1])
        if st != bytes.fromhex(rec["state_hex"]):
            raise ValueError(f"Opening history differs from state in {path}")
        out.append((st, moves))
    if not out:
        raise ValueError(f"Empty Xiangqi balanced training pool: {path}")
    return out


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
    compile_eval: bool = True,
    compile_eval_mode: str = "reduce-overhead",
    compile_train: bool = False,
    compile_train_mode: str = "default",
    use_grad_checkpoint: bool = True,
    n_parallel_sp: int = 256,
    root_buf_cap: int = 500000,
    tau_schedule_evals: int = 0,
    swa_scale: int = 64,
    swa_start_round: int = 24,
    continual: bool = False,
    lr_decay_rounds: int = 256,
    migrate_continual: bool = False,
    game_name: str = "xiangqi",
) -> PBBVWConfig:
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
        swa_scale=int(swa_scale),
        swa_every=1,
        swa_start_round=int(swa_start_round),
        n_evals_full=int(n_evals_full),
        n_evals_fast=int(n_evals_fast),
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
        value_loss_weight=0.35,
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
        )
    return cfg


def _default_pikafish_bin() -> str:
    for cand in (
        "/home/user/tengen-pgrm/engines/pikafish/src/pikafish",
        "/home/user/tengen-pgrm/engines/pikafish/src/pikafish",
    ):
        if Path(cand).exists():
            return cand
    return "/home/user/tengen-pgrm/engines/pikafish/src/pikafish"


def run_smoke(device: torch.device) -> int:
    game = GAMES["xiangqi"]
    st = game.initial_state()
    tok = torch.from_numpy(game.encode_tokens(st)).unsqueeze(0).to(device)
    msk = torch.from_numpy(game.legal_mask(st)).unsqueeze(0).to(device)
    for arm, spec in XQ_SPECS.items():
        _ = build_xq_cfg(spec, lr_total_rounds=256, use_grad_checkpoint=(device.type == "cuda"))
        m = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).to(device).eval()
        with torch.no_grad():
            out = m(tok, msk, tau=1.0)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        m2 = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).to(device)
        m2.load_state_dict(torch.load(buf, map_location=device, weights_only=True), strict=True)
        n_params = sum(p.numel() for p in m.parameters())
        assert tuple(m.pos_emb.e_top.weight.shape) == (int(spec["edge_dist_k"]) + 1, int(spec["d_model"]))
        assert tuple(out["log_pi"].shape) == (1, game.n_actions)
        print(
            f"[xq_scale:smoke] {arm:12s}: params={n_params:,} v_shape={tuple(out['v'].shape)} "
            f"log_pi_shape={tuple(out['log_pi'].shape)} e_top={tuple(m.pos_emb.e_top.weight.shape)}",
            flush=True,
        )
    return 0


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
    eff_buf_cap = int(args.root_buf_cap) if int(args.root_buf_cap) > 0 else (250000 if args.continual else 500000)
    use_grad_ckpt = (device.type == "cuda") if args.grad_checkpoint == "auto" else (args.grad_checkpoint == "on")
    compile_eval = args.compile_eval != "off"
    compile_eval_mode = "reduce-overhead" if args.compile_eval == "on" else args.compile_eval
    if compile_eval_mode == "off":
        compile_eval_mode = "default"
    compile_train = args.compile_train != "off"
    compile_train_mode = "default" if args.compile_train == "on" else args.compile_train
    if compile_train_mode == "off":
        compile_train_mode = "default"

    return build_xq_cfg(
        spec if spec is not None else XQ_SPECS[args.arm],
        lr_total_rounds=lr_total_rounds,
        n_evals_full=int(args.n_evals_full),
        n_evals_fast=1,
        compile_eval=compile_eval,
        compile_eval_mode=compile_eval_mode,
        compile_train=compile_train,
        compile_train_mode=compile_train_mode,
        use_grad_checkpoint=use_grad_ckpt,
        n_parallel_sp=int(args.n_parallel_sp),
        root_buf_cap=eff_buf_cap,
        tau_schedule_evals=int(args.tau_schedule_evals),
        continual=bool(args.continual),
        lr_decay_rounds=int(args.lr_decay_rounds),
        migrate_continual=bool(args.migrate_continual) or (args.migrate_from is not None),
        game_name=game_name,
    )


def run_train(args: argparse.Namespace, device: torch.device) -> int:
    spec = XQ_SPECS[args.arm]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    continual = bool(args.continual)
    save_tag = save_tag_for(args.arm, seed=args.seed, continual=continual)
    meta_fp = save_dir / f"xiangqi_{save_tag}_meta.json"
    ckpt_fp = save_dir / f"xiangqi_{save_tag}.pt"
    swa_fp = save_dir / f"xiangqi_{save_tag}_swa.pt"

    rounds, lr_total_rounds = resolve_round_horizon(args)
    if continual:
        default_ms = CONTINUAL_MILESTONES
    else:
        default_ms = tuple(int(x) for x in spec["default_milestones"])
    stop_after_round = int(args.stop_after_round)
    target_rounds = min(rounds, stop_after_round) if stop_after_round > 0 else rounds
    milestones = (
        tuple(int(x.strip()) for x in args.milestones.split(",") if x.strip())
        if args.milestones.strip()
        else default_ms
    )

    if ckpt_fp.exists() and meta_fp.exists():
        old_meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        old_evals = int(old_meta.get("cum_nn_evals", 0))
        old_migrated_at = int(old_meta.get("migrated_at_evals", 0))
        old_ms_recs = old_meta.get("milestone_records") or {}
        if (
            int(old_meta.get("completed_rounds", 0)) >= target_rounds
            and (int(old_meta.get("swa_count", 0)) <= 0 or swa_fp.exists())
        ):
            missing_ms = [
                int(m)
                for m in milestones
                if 0 < int(m) <= old_evals
                and (int(m) > old_migrated_at or str(int(m)) in old_ms_recs)
                and not (save_dir / f"xiangqi_{save_tag}_e{int(m)}.pt").exists()
            ]
            if missing_ms:
                raise ValueError(
                    f"Cannot retroactively request or recover missing milestone(s) {missing_ms} on completed run at cum_nn_evals={old_evals}"
                )
            print(f"[xq_scale:train] skipping completed {args.arm} ({old_meta.get('cum_nn_evals')} evals)", flush=True)
            return 0

    migrate_continual = bool(args.migrate_continual) or (args.migrate_from is not None)
    if migrate_continual and not continual:
        raise ValueError("--migrate-continual / --migrate-from requires --continual")
    if continual and float(args.external_restart_prob) > 0.0:
        print(
            f"[WARN] --continual running with explicit external_restart_prob={args.external_restart_prob} (ablation override)",
            flush=True,
        )
    ext_prob = (
        max(0.0, float(args.external_restart_prob))
        if float(args.external_restart_prob) >= 0.0
        else (0.0 if continual else 0.50)
    )
    migrate_from_resume: Path | None = None
    target_resume = save_dir / f"xiangqi_{save_tag}_resume.pt"
    if args.migrate_from is not None:
        cand_src = Path(args.migrate_from)
        if not cand_src.is_file():
            raise FileNotFoundError(f"--migrate-from file not found: {cand_src}")
        if target_resume.is_file() and target_resume.resolve() != cand_src.resolve():
            raise FileExistsError(f"--migrate-from {cand_src} conflicts with existing target resume {target_resume}")
        if not target_resume.is_file():
            migrate_from_resume = cand_src
    elif bool(args.migrate_continual) and not target_resume.is_file():
        legacy_tag = save_tag_for(args.arm, seed=args.seed, continual=False)
        cand_src = save_dir / f"xiangqi_{legacy_tag}_resume.pt"
        if not cand_src.is_file():
            raise FileNotFoundError(
                f"--migrate-continual found neither {target_resume} nor legacy resume {cand_src}"
            )
        migrate_from_resume = cand_src
    train_openings = load_xq_train_restarts(Path(args.train_openings_file)) if ext_prob > 0.0 else []
    cfg = train_cfg_from_args(args, device)
    compile_eval, compile_eval_mode, use_grad_ckpt = cfg.compile_eval, cfg.compile_eval_mode, cfg.use_grad_checkpoint

    game = GAMES["xiangqi"]
    dev_name, amp_name = runtime_hardware_info(device)
    print(
        f"=== [xq_scale|{device}|s{args.seed}] Train {args.arm} (arch={spec['arch']}, "
        f"outer={spec['n_outer_override']}x{spec['d_model']}/{spec['d_inner_override']}, ffn={spec['ffn_hidden_override']}, "
        f"edge_k={spec['edge_dist_k']}, cond={spec['cond_mode']}, lr={spec['lr']}, "
        f"sched={cfg.lr_schedule}(wu={cfg.lr_warmup_rounds},decay={cfg.lr_decay_rounds}/tot={lr_total_rounds}), "
        f"M_full={cfg.n_evals_full}, ext_openings={len(train_openings)}@{ext_prob}, "
        f"rand_open={cfg.random_opening_max_plies}@{cfg.random_opening_prob}, rgsc={cfg.rgsc_prob}, "
        f"win_c={cfg.replay_window_c}, win_r0={cfg.replay_window_r0}, buf_cap={cfg.root_buf_cap}, "
        f"rounds={rounds}, stop_after={stop_after_round}, milestones={len(milestones)}x, "
        f"compile_eval={compile_eval}:{compile_eval_mode}, grad_ckpt={use_grad_ckpt}) ===",
        flush=True,
    )

    def _build_meta(
        *,
        completed_rounds: int,
        last_tau_play: float,
        cum_evals: int,
        train_rows: int,
        swa_count: int,
        ext_restarts: int,
        total_petaflops: float,
        wall_seconds: float,
        migrated_at_evals: int = 0,
        milestone_records: dict | None,
        history: list | None,
        compile_eval_active: bool,
        param_count: int | None = None,
    ) -> dict:
        return {
            "game": "xiangqi",
            "arm": save_tag,
            "arm_short": args.arm,
            "arch": str(spec["arch"]),
            "d_model": int(spec["d_model"]),
            "n_heads": int(spec["n_heads"]),
            "depth": int(spec["depth"]),
            "pos_mode": str(spec["pos_mode"]),
            "edge_dist_k": int(spec["edge_dist_k"]),
            "pass_token_mode": "legacy",
            "value_bins": 3,
            "loop_mid_iters": int(spec["loop_mid_iters"]),
            "loop_train_iters": list(spec["loop_train_iters"]),
            "n_outer_override": int(spec["n_outer_override"]),
            "d_outer_override": int(spec["d_outer_override"]),
            "d_inner_override": int(spec["d_inner_override"]),
            "n_heads_override": int(spec["n_heads_override"]),
            "ffn_hidden_override": int(spec["ffn_hidden_override"]),
            "cond_mode": str(spec["cond_mode"]),
            "cond_start_layer": int(spec["cond_start_layer"]),
            "cond_norm": bool(spec["cond_norm"]),
            "lr": float(spec["lr"]),
            "lr_schedule": str(cfg.lr_schedule),
            "lr_min_ratio": float(cfg.lr_min_ratio),
            "lr_warmup_rounds": int(cfg.lr_warmup_rounds),
            "lr_decay_rounds": int(cfg.lr_decay_rounds),
            "lr_power_alpha": float(cfg.lr_power_alpha),
            "decouple_wd_groups": bool(cfg.decouple_wd_groups),
            "adam_beta2": float(cfg.adam_beta2),
            "lr_total_rounds": lr_total_rounds,
            "replay_window_enabled": bool(cfg.replay_window_enabled),
            "replay_window_r0": float(cfg.replay_window_r0),
            "replay_window_c": float(cfg.replay_window_c),
            "replay_window_beta": float(cfg.replay_window_beta),
            "replay_window_min": int(cfg.replay_window_min),
            "balanced_opening_prob": float(cfg.balanced_opening_prob),
            "random_opening_prob": float(cfg.random_opening_prob),
            "random_opening_max_plies": int(cfg.random_opening_max_plies),
            "rgsc_prob": float(cfg.rgsc_prob),
            "continual": bool(continual),
            "planned_rounds": rounds,
            "stop_after_round": stop_after_round,
            "n_evals_full": int(cfg.n_evals_full),
            "n_evals_fast": int(cfg.n_evals_fast),
            "p_full_mode": str(cfg.p_full_mode),
            "intra_tree_min_visits": int(cfg.intra_tree_min_visits),
            "value_target_mode": str(cfg.value_target_mode),
            "external_restart_file": (str(args.train_openings_file) if ext_prob > 0.0 else ""),
            "external_restart_count": len(train_openings),
            "external_restart_prob": float(ext_prob),
            "compile_eval": bool(compile_eval_active),
            "compile_eval_mode": str(compile_eval_mode),
            "swa_scale": int(cfg.swa_scale),
            "swa_every": int(cfg.swa_every),
            "swa_start_round": int(cfg.swa_start_round),
            "swa_count": int(swa_count),
            "base_lrs": res.get("base_lrs") if param_count is not None else None,
            "seed": int(args.seed),
            "device": str(device),
            "device_name": dev_name,
            "amp_dtype": amp_name,
            "completed_rounds": int(completed_rounds),
            "last_tau_play": float(last_tau_play),
            "evals_per_round": int(args.evals_per_round),
            "train_steps": int(args.train_steps),
            "n_parallel_sp": int(cfg.n_parallel_sp),
            "root_buf_cap": int(cfg.root_buf_cap),
            "tau_schedule_evals": int(cfg.tau_schedule_evals),
            "milestones": list(milestones),
            "param_count": (
                int(param_count)
                if param_count is not None
                else sum(p.numel() for p in build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).parameters())
            ),
            "cum_nn_evals": int(cum_evals),
            "train_rows": int(train_rows),
            "migrated_at_evals": int(migrated_at_evals),
            "milestone_records": dict(milestone_records or {}),
            "ext_restarts": int(ext_restarts),
            "total_petaflops": float(total_petaflops),
            "wall_seconds": float(wall_seconds),
            "history": list(history or ()),
        }

    def _on_round_callback(r_done: int, _model, _swa_params, _buf, cb_entry: dict) -> None:
        if cb_entry.get("new_milestone"):
            meta_live = _build_meta(
                completed_rounds=int(r_done),
                last_tau_play=float(cb_entry.get("tau_play", cfg.tau_play_start)),
                cum_evals=int(cb_entry.get("cum_nn_evals", 0)),
                train_rows=int(cb_entry.get("train_rows", 0)),
                swa_count=int(cb_entry.get("swa_count", 0)),
                ext_restarts=int(cb_entry.get("ext_restarts", 0)),
                total_petaflops=float(cb_entry.get("total_petaflops", 0.0)),
                wall_seconds=float(cb_entry.get("wall_seconds", 0.0)),
                migrated_at_evals=int(cb_entry.get("migrated_at_evals", 0)),
                milestone_records=cb_entry.get("milestone_records") or {},
                history=cb_entry.get("history") or [],
                compile_eval_active=bool(compile_eval),
                param_count=None,
            )
            save_json_atomic(meta_fp, meta_live)

    with experiment_lock(save_dir, f"xiangqi_{save_tag}"):
        res = train_gumbel_az(
            game,
            cfg,
            seed=int(args.seed),
            rounds=rounds,
            evals_per_round=int(args.evals_per_round),
            train_steps_per_round=int(args.train_steps),
            device=device,
            save_dir=save_dir,
            arm_name=save_tag,
            milestone_evals=milestones,
            eval_every=int(args.eval_every),
            checkpoint_every=int(args.checkpoint_every),
            resume=True,
            stop_after_round=stop_after_round,
            external_restart_states=train_openings,
            external_restart_prob=float(ext_prob),
            round_callback=_on_round_callback,
            actor_spool_dir=args.actor_spool_dir,
            max_model_lag_rounds=int(args.max_model_lag),
            migrate_from_resume=migrate_from_resume,
        )
        meta = _build_meta(
            completed_rounds=int(res.get("completed_rounds", target_rounds)),
            last_tau_play=float(res.get("last_tau_play", 0.0)),
            cum_evals=int(res["cum_nn_evals"]),
            train_rows=int(res["train_rows"]),
            swa_count=int(res.get("swa_count", 0)),
            ext_restarts=int(res.get("ext_restarts", 0)),
            total_petaflops=float(res["total_petaflops"]),
            wall_seconds=float(res["wall_seconds"]),
            migrated_at_evals=int(res.get("migrated_at_evals", 0)),
            milestone_records=res.get("milestone_records"),
            history=res.get("history"),
            compile_eval_active=bool(res.get("compile_eval_active", False)),
            param_count=int(res["param_count"]),
        )
        save_json_atomic(meta_fp, meta)
        print(
            f"[xq_scale:train] DONE {args.arm} r={meta['completed_rounds']}/{rounds} "
            f"evals={meta['cum_nn_evals']} ext_restarts={meta['ext_restarts']} PF={meta['total_petaflops']:.4f}",
            flush=True,
        )
    return 0


def _resolve_cand_paths(save_dir: Path, save_tag: str, milestone: int, *, weights: str = "raw") -> tuple[Path, Path | None, Path]:
    ms = int(milestone)
    if ms < 0:
        raise ValueError(f"--milestone must be >= 0, got {ms}")
    meta_fp = save_dir / f"xiangqi_{save_tag}_meta.json"
    if not meta_fp.exists():
        raise FileNotFoundError(f"Missing meta JSON: {meta_fp}")
    meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    if ms > 0 and not is_recorded_milestone(meta, ms):
        raise FileNotFoundError(f"Milestone {ms} not recorded in metadata {meta_fp}")
    select_eval_checkpoint(save_dir, "xiangqi", save_tag, meta, weights, milestone=ms)
    ms_suf = f"_e{ms}" if ms > 0 else ""
    raw_fp = save_dir / f"xiangqi_{save_tag}{ms_suf}.pt"
    if not raw_fp.exists():
        raise FileNotFoundError(f"Requested checkpoint not found: {raw_fp}")
    swa_fp = save_dir / f"xiangqi_{save_tag}{ms_suf}_swa.pt"
    swa_cnt = resolve_milestone_swa_count(meta, ms)
    if swa_cnt > 0 and not swa_fp.exists() and weights != "raw":
        raise FileNotFoundError(f"Metadata reports swa_count={swa_cnt} but SWA checkpoint is missing: {swa_fp}")
    return raw_fp, (swa_fp if (swa_cnt > 0 and swa_fp.exists()) else None), meta_fp


def run_eval(args: argparse.Namespace, device: torch.device) -> int:
    t0 = perf_counter()
    save_dir = Path(args.save_dir)
    save_tag = save_tag_for(args.arm, seed=args.seed, continual=bool(args.continual))
    ms_int = int(args.milestone)
    if ms_int < 0:
        raise ValueError(f"--milestone must be >= 0, got {ms_int}")
    ladder_fp = save_dir / f"ladder_{save_tag}.json"
    out_path = Path(args.out_file) if args.out_file else (save_dir / f"eval_{save_tag}_m{ms_int}.json")
    if paths_refer_to_same_target(out_path, ladder_fp):
        raise ValueError(f"--out-file {out_path} refuses to overwrite persisted ladder file {ladder_fp}")
    if ladder_fp.exists():
        _load_ladder_json_strict(ladder_fp)
    from minimax_flow.xiangqi import XiangqiGame

    raw_fp, swa_fp, meta_fp = _resolve_cand_paths(
        save_dir, save_tag, ms_int, weights=str(getattr(args, "pikafish_weights", "raw"))
    )
    eval_match_game = XiangqiGame(max_moves=0)
    game = eval_match_game
    dev_name, amp_name = runtime_hardware_info(device)

    eval_models: dict[str, tuple] = {}
    ckpts_info: dict[str, dict] = {}
    m_raw, meta_cand, sha_raw = load_idea30_model_with_sha(raw_fp, meta_fp, device)
    ms_recs = meta_cand.get("milestone_records") or {}
    cum_ev_meta = int(meta_cand.get("cum_nn_evals", 0))
    ms_rec = ms_recs.get(str(ms_int), {}) if isinstance(ms_recs, dict) else {}
    ms_evals = ms_rec.get("cum_evals", ms_rec.get("cum_nn_evals", ms_int if ms_int > 0 else cum_ev_meta))
    eval_models["cand_raw"] = (m_raw, None)
    ckpts_info["cand_raw"] = {"ckpt": str(raw_fp), "sha256": sha_raw, "cum_nn_evals": ms_evals}
    m_swa = None
    if swa_fp is not None:
        m_swa, _, sha_swa = load_idea30_model_with_sha(swa_fp, meta_fp, device)
        eval_models["cand_swa"] = (m_swa, None)
        ckpts_info["cand_swa"] = {
            "ckpt": str(swa_fp),
            "sha256": sha_swa,
            "distinct_from_raw": not state_dicts_equal(m_raw.state_dict(), m_swa.state_dict()),
        }

    op50_states, op50_moves = load_xq_eval_openings(Path(args.eval_openings_file))
    ops_digest = compute_openings_digest(op50_states)
    suite_id = f"m64_n{len(op50_states)}_{ops_digest}"

    ms_pat = re.compile(rf"^xiangqi_{re.escape(save_tag)}_e([0-9]+)\.pt$")
    ckpt_ms_list: list[tuple[int, Path]] = []
    for p in save_dir.iterdir():
        if not p.is_file():
            continue
        m = ms_pat.match(p.name)
        if m:
            mv = int(m.group(1))
            if is_recorded_milestone(meta_cand, mv):
                ckpt_ms_list.append((mv, p))

    current_player_shas: dict[str, str] = {}
    for mv, p_ckpt in ckpt_ms_list:
        current_player_shas[f"e{mv}"] = compute_file_sha256(p_ckpt)
        if resolve_milestone_swa_count(meta_cand, mv) > 0:
            p_sw = save_dir / f"xiangqi_{save_tag}_e{mv}_swa.pt"
            if p_sw.is_file():
                current_player_shas[f"e{mv}_swa"] = compute_file_sha256(p_sw)
    swa_ms_pat = re.compile(rf"^xiangqi_{re.escape(save_tag)}_e([0-9]+)_swa\.pt$")
    for p in save_dir.iterdir():
        if not p.is_file():
            continue
        m = swa_ms_pat.match(p.name)
        if m:
            mv = int(m.group(1))
            if is_recorded_milestone(meta_cand, mv) and resolve_milestone_swa_count(meta_cand, mv) > 0:
                current_player_shas.setdefault(f"e{mv}_swa", compute_file_sha256(p))

    old_lad: dict | None = None
    reserved_names: set[str] = set()
    if ladder_fp.exists():
        old_lad = _load_ladder_json_strict(ladder_fp)
        reserved_names = {
            p
            for r in (old_lad.get("matches", []) + old_lad.get("archived_matches", []))
            if isinstance(r, dict)
            for p in (str(r.get("player_a", "")), str(r.get("player_b", "")))
            if p
        }

    id_info = resolve_eval_identities(
        save_dir,
        "xiangqi",
        save_tag,
        meta_cand,
        ms_int,
        ckpt_ms_list,
        m_raw.state_dict(),
        m_swa.state_dict() if m_swa is not None else None,
        reserved_names=reserved_names,
    )
    current_player_shas.setdefault(str(id_info["cand_raw_name"]), sha_raw)
    if m_swa is not None and id_info.get("cand_swa_name"):
        current_player_shas.setdefault(str(id_info["cand_swa_name"]), sha_swa)

    existing_match_ids: set[str] = set()
    if old_lad is not None:
        existing_match_ids = {
            str(r.get("match_id", ""))
            for r, is_arch in (
                [(row, False) for row in old_lad.get("matches", [])]
                + [(row, True) for row in old_lad.get("archived_matches", [])]
            )
            if is_reusable_suite_match(
                r,
                suite_id=suite_id,
                allowed_player_fn=lambda p: is_allowed_meta_player(meta_cand, p),
                current_player_shas=current_player_shas,
                is_archived_row=is_arch,
                prev_active_suite_id=old_lad.get("suite_id"),
            )
        }
    eff_ms = int(id_info["eff_ms"])
    cand_name = str(id_info["cand_raw_name"])
    raw_prev: list[int] = list(id_info["raw_prev"])
    cand_swa_name = id_info["cand_swa_name"]
    swa_prev: list[int] = list(id_info["swa_prev"])
    all_prev = sorted(set(raw_prev) | set(swa_prev))

    target_raw_ms: list[int] = list(raw_prev[-2:]) if raw_prev else []
    if 1024000 in raw_prev and 1024000 not in target_raw_ms:
        target_raw_ms = [1024000] + target_raw_ms
    target_swa_ms: list[int] = sorted(set(([swa_prev[-1]] if swa_prev else []) + ([1024000] if 1024000 in swa_prev else [])))

    def _ensure_ms_loaded(pms: int) -> bool:
        lbl = f"e{pms}"
        if lbl in eval_models:
            return True
        pfp = save_dir / f"xiangqi_{save_tag}_e{pms}.pt"
        if pfp.exists():
            m_prev, _, sha_prev = load_idea30_model_with_sha(pfp, meta_fp, device)
            eval_models[lbl] = (m_prev, None)
            ckpts_info[lbl] = {"ckpt": str(pfp), "sha256": sha_prev}
            return True
        return False

    for pms in sorted(set(target_raw_ms) | set(target_swa_ms)):
        _ensure_ms_loaded(pms)
    if "e1024000" in eval_models:
        eval_models["anchor_1m"] = eval_models["e1024000"]

    h2h_summary: dict[str, dict] = {}

    ladder_matches: list[dict] = []
    if eff_ms > 0 and (raw_prev or ("cand_swa" in eval_models and swa_prev)):
        arena = Idea30Arena(game, eval_models, device, arena_batch_size=int(args.arena_batch_size), log_prefix=f"[xq_eval:{args.arm}]")
        cands_to_play: list[tuple[str, str, list[int]]] = [("cand_raw", cand_name, target_raw_ms)]
        if "cand_swa" in eval_models and cand_swa_name is not None and target_swa_ms:
            cands_to_play.append(("cand_swa", str(cand_swa_name), target_swa_ms))
        for clbl, player_a, opp_list in cands_to_play:
            summary_row: dict[str, float | int] = {}
            for pms in opp_list:
                ref_lbl = f"e{pms}"
                if ref_lbl not in eval_models:
                    continue
                _, rec64, _ = arena.play_cached(clbl, 64, ref_lbl, 64, op50_states, opening_seed=9301, max_considered_actions=16)
                summary_row[f"vs_e{pms}_m64"] = float(rec64["score_a"])
                summary_row[f"elo_vs_e{pms}"] = float(rec64["elo_diff"])
                if rec64.get("paired_lcb95_conservative") is not None:
                    summary_row[f"paired_lcb95_vs_e{pms}_m64"] = float(rec64["paired_lcb95_conservative"])
                if rec64.get("paired_lcb95_normal") is not None:
                    summary_row[f"paired_lcb95_normal_vs_e{pms}_m64"] = float(rec64["paired_lcb95_normal"])
                if pms == 1024000:
                    summary_row["vs_anchor_1m_m64"] = float(rec64["score_a"])
                    summary_row["elo"] = float(rec64["elo_diff"])
                ladder_matches.append(
                    {
                        "player_a": player_a,
                        "player_b": ref_lbl,
                        "sha_a": current_player_shas.get(player_a),
                        "sha_b": current_player_shas.get(ref_lbl),
                        "budget": 64,
                        "ops_digest": ops_digest,
                        "suite_id": suite_id,
                        "wins_a": int(rec64["wins_a"]),
                        "draws": int(rec64["draws"]),
                        "losses_a": int(rec64["losses_a"]),
                        "score_a": float(rec64["score_a"]),
                        "elo_diff": float(rec64["elo_diff"]),
                        "paired_se": rec64.get("paired_se"),
                        "paired_lcb95": rec64.get("paired_lcb95"),
                        "paired_lcb95_normal": rec64.get("paired_lcb95_normal"),
                        "paired_lcb95_conservative": rec64.get("paired_lcb95_conservative"),
                        "wilson_lcb95": rec64.get("wilson_lcb95"),
                    }
                )
            if summary_row:
                h2h_summary[clbl] = summary_row

        # Ensure full adjacent stepping-stone connectivity back to the earliest milestone
        for idx in range(1, len(all_prev)):
            hi_p, lo_p = all_prev[idx], all_prev[idx - 1]
            link_id = f"e{hi_p}__vs__e{lo_p}__m64"
            if link_id not in existing_match_ids and _ensure_ms_loaded(hi_p) and _ensure_ms_loaded(lo_p):
                _, rec_link, _ = arena.play_cached(f"e{hi_p}", 64, f"e{lo_p}", 64, op50_states, opening_seed=9301, max_considered_actions=16)
                ladder_matches.append(
                    {
                        "player_a": f"e{hi_p}",
                        "player_b": f"e{lo_p}",
                        "sha_a": current_player_shas.get(f"e{hi_p}"),
                        "sha_b": current_player_shas.get(f"e{lo_p}"),
                        "budget": 64,
                        "ops_digest": ops_digest,
                        "suite_id": suite_id,
                        "wins_a": int(rec_link["wins_a"]),
                        "draws": int(rec_link["draws"]),
                        "losses_a": int(rec_link["losses_a"]),
                        "score_a": float(rec_link["score_a"]),
                        "elo_diff": float(rec_link["elo_diff"]),
                        "paired_se": rec_link.get("paired_se"),
                        "paired_lcb95": rec_link.get("paired_lcb95"),
                        "paired_lcb95_normal": rec_link.get("paired_lcb95_normal"),
                        "paired_lcb95_conservative": rec_link.get("paired_lcb95_conservative"),
                        "wilson_lcb95": rec_link.get("wilson_lcb95"),
                    }
                )

    ladder_payload: dict | None = None
    if ladder_matches or (ms_int > 0 and ladder_fp.exists()):
        eph_players = ({cand_name} | ({str(cand_swa_name)} if ("cand_swa" in eval_models and cand_swa_name is not None) else set())) if ms_int == 0 else None
        ladder_payload = update_milestone_ladder_file(
            ladder_fp,
            ladder_matches,
            anchor_player=(f"e{all_prev[0]}" if all_prev else None),
            anchor_elo=1000.0,
            suite_id=suite_id,
            allowed_player_fn=lambda p: is_allowed_meta_player(meta_cand, p),
            ephemeral_players=eph_players,
            current_player_shas=current_player_shas,
            persist=(ms_int > 0),
        )
        if ladder_payload.get("leaderboard"):
            print(
                f"[xq_ladder:{args.arm}] Bradley-Terry Elo (anchor {ladder_payload['anchor_player']}=1000.0, components={ladder_payload.get('n_components')}):",
                flush=True,
            )
            for row in ladder_payload["leaderboard"]:
                d_s = f"{row['delta_vs_prev']:+.1f}" if row["delta_vs_prev"] is not None else "   N/A"
                se_v = float(row.get("elo_se", 0.0))
                se_s = f"±{se_v:4.0f}" if se_v > 0.0 else " ±0  "
                disc_s = " [disconnected]" if not row.get("connected_to_anchor", True) else ""
                print(
                    f"  {row['player']:14s}: Elo {row['elo']:7.1f} ({se_s}, step {d_s:>6s}, G={row['games']}, W{row['wins']}-D{row['draws']}-L{row['losses']}){disc_s}",
                    flush=True,
                )

    pikafish_rows: list[dict] = []
    pf_bin = Path(args.pikafish_bin) if args.pikafish_bin else Path("")
    if not bool(getattr(args, "skip_pikafish", False)):
        if not args.pikafish_bin or not pf_bin.exists():
            raise FileNotFoundError(f"Missing Pikafish binary {args.pikafish_bin!r}; pass --skip-pikafish to omit")
        n_pairs = int(args.pikafish_pairs)
        if n_pairs <= 0:
            raise ValueError(f"--pikafish-pairs must be >= 1 when Pikafish eval is enabled, got {n_pairs}")
        if args.pikafish_weights == "swa":
            if "cand_swa" not in eval_models:
                raise FileNotFoundError("Requested --pikafish-weights swa, but SWA weights do not exist for this milestone")
            eval_w_lbl = "cand_swa"
        elif args.pikafish_weights == "raw":
            eval_w_lbl = "cand_raw"
        else:
            eval_w_lbl = "cand_swa" if "cand_swa" in eval_models else "cand_raw"
        eval_m = eval_models[eval_w_lbl][0]

        nodes_m64 = [int(x) for x in args.pikafish_nodes_m64.split(",") if x.strip()]
        nodes_m256 = [int(x) for x in args.pikafish_nodes_m256.split(",") if x.strip()]
        if not nodes_m64 and not nodes_m256:
            raise ValueError("At least one Pikafish node budget must be specified unless --skip-pikafish is set")
        if len(op50_moves) < n_pairs:
            raise ValueError(
                f"Requested --pikafish-pairs={n_pairs}, but {args.eval_openings_file} only contains {len(op50_moves)} openings"
            )
        op_moves = op50_moves[:n_pairs]
        for our_m, n_list in ((64, nodes_m64), (256, nodes_m256)):
            for p_nodes in n_list:
                ag = GumbelSearchAgent(
                    eval_match_game, eval_m, device, budget_evals=int(our_m), max_considered_actions=16,
                    c_visit=50.0, c_scale=1.0, use_proof_bounds=True,
                )
                with PikafishUCIPlayer(binary_path=pf_bin, nodes=p_nodes, threads=1) as pf:
                    res = play_paired_pikafish_openings(ag, pf, eval_match_game, op_moves, opening_seed=9400 + our_m, eval_max_moves=0)
                wins_eq = float(res["wins"]) + 0.5 * float(res["draws"])
                rec = {
                    "weights": eval_w_lbl,
                    "our_evals": int(our_m),
                    "pikafish_nodes": int(p_nodes),
                    "wilson_lcb95": wilson_one_sided_lcb(wins_eq, int(res["games"])),
                    **res,
                }
                pikafish_rows.append(rec)
                pl_v = rec.get("paired_lcb95_conservative")
                n_p = int(rec.get("pairs", len(rec.get("opening_scores", []))))
                pl_s = f"{pl_v*100:5.1f}%" if (n_p >= 2 and pl_v is not None) else "  N/A "
                print(
                    f"[xq_pikafish:{args.arm}] {eval_w_lbl}@M{our_m} vs Pikafish(nodes={p_nodes}): "
                    f"{rec['score']*100:5.1f}% (pLCB95={pl_s}, W{rec['wins']}-D{rec['draws']}-L{rec['losses']}, "
                    f"Elo {rec['elo_diff']:+.1f}, Red={rec['score_red']*100:5.1f}%, Black={rec['score_black']*100:5.1f}%)",
                    flush=True,
                )

    payload = {
        "exp": "xiangqi_scale_eval",
        "arm": args.arm,
        "milestone": int(args.milestone),
        "eff_milestone": int(eff_ms),
        "device": str(device),
        "device_name": dev_name,
        "amp_dtype": amp_name,
        "ckpts": ckpts_info,
        "h2h_summary": h2h_summary,
        "ladder": ladder_payload,
        "pikafish_rows": pikafish_rows,
        "seconds": float(perf_counter() - t0),
    }
    if paths_refer_to_same_target(out_path, ladder_fp):
        raise ValueError(f"--out-file {out_path} refuses to overwrite persisted ladder file {ladder_fp}")
    save_json_atomic(out_path, payload)
    print(f"[xq_scale:eval] SAVED {out_path} seconds={payload['seconds']:.2f}", flush=True)
    return 0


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
    ap.add_argument("--tau-schedule-evals", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.mode == "smoke":
        return run_smoke(dev)
    if args.mode == "train":
        return run_train(args, dev)
    return run_eval(args, dev)


if __name__ == "__main__":
    raise SystemExit(main())
