"""Multi-rule 15x15 Gomoku (Freestyle + Standard + Renju) & Pro-Opening scaling trainer/evaluator."""
from __future__ import annotations

import argparse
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

from minimax_flow.external_binaries import engine_binary
import minimax_flow.games  # noqa: F401
from minimax_flow.games import GAMES
from minimax_flow.gomoku_external import RapfiGomocupPlayer, play_paired_rapfi_multirule
from minimax_flow.gomoku_multirule import RULE_FREESTYLE, RULE_NAMES, RULE_RENJU, RULE_STANDARD
from minimax_flow.gomoku_opening import GumbelOpeningEvaluator, OpeningController, OpeningRule
from minimax_flow.idea30_kit import (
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
    paired_stats_full,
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
from minimax_flow.pb_bvw import (
    CONTINUAL_DEFAULT_ROUNDS,
    CONTINUAL_MILESTONES,
    GumbelSearchAgent,
    PBBVWConfig,
    apply_continual_selfplay_preset,
    experiment_lock,
    train_gumbel_az,
)
from scripts.upgrade_gm15_resume_to_multirule import ARM_SPECS

SPECS: dict[str, dict] = {
    "GM15_b3c320": {**ARM_SPECS["GM15_b3c320"], "lr_warmup_rounds": 8, "default_rounds": 512, "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000)},
    "GM15_b4c384": {**ARM_SPECS["GM15_b4c384"], "lr_warmup_rounds": 12, "default_rounds": 512, "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000)},
    "GM15_b6c512": {**ARM_SPECS["GM15_b6c512"], "lr_warmup_rounds": 16, "default_rounds": 512, "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000)},
}


def save_tag_for(arm: str, *, seed: int, continual: bool = False) -> str:
    mode_tag = "allrules_cont" if continual else "allrules"
    return f"{arm}_{mode_tag}_s{int(seed)}"


def load_multirule_train_restarts(path: Path) -> list[tuple[bytes, list[int]]]:
    game = GAMES["gomoku15_multirule"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: list[tuple[bytes, list[int]]] = []
    for rec in payload["openings"]:
        rule = int(rec["rule"])
        moves = [int(m) for m in rec["moves"]]
        st = game.state_from_moves(rule, moves) if moves else game.initial_state(rule)
        if game.terminal_value(st) is not None:
            raise ValueError(f"Terminated training opening not allowed in pool {path}: rule={rule} moves={moves}")
        out.append((st, moves))
    if not out:
        raise ValueError(f"Empty multi-rule training pool: {path}")
    return out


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
    compile_eval: bool = True,
    compile_eval_mode: str = "reduce-overhead",
    compile_train: bool = False,
    compile_train_mode: str = "default",
    use_grad_checkpoint: bool = True,
    n_parallel_sp: int = 256,
    root_buf_cap: int = 500000,
    swa_scale: int = 64,
    swa_start_round: int = 32,
    fast_move_temp_early: float = 0.5,
    fast_move_temp_end: float = 0.15,
    fast_move_temp_halflife: float = 0.0,
    continual: bool = False,
    lr_decay_rounds: int = 256,
    migrate_continual: bool = False,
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
        )
    return cfg


def run_smoke(device: torch.device) -> int:
    game = GAMES["gomoku15_multirule"]
    sts = [game.initial_state(r) for r in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU)]
    tok = torch.from_numpy(np.stack([game.encode_tokens(s) for s in sts], axis=0)).to(device)
    msk = torch.from_numpy(np.stack([game.legal_mask(s) for s in sts], axis=0)).to(device)
    for arm, spec in SPECS.items():
        m = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).to(device).eval()
        with torch.no_grad():
            out = m(tok, msk, tau=1.0)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        m2 = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).to(device)
        m2.load_state_dict(torch.load(buf, map_location=device, weights_only=True), strict=True)
        print(
            f"[gm15_allrules:smoke] {arm:14s}: params={sum(p.numel() for p in m.parameters()):,} "
            f"rule_emb={tuple(m.rule_cls_emb.weight.shape)} v_shape={tuple(out['v'].shape)}",
            flush=True,
        )
    return 0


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
    eff_buf_cap = int(args.root_buf_cap) if int(args.root_buf_cap) > 0 else 500000
    use_grad_ckpt = (device.type == "cuda") if args.grad_checkpoint == "auto" else (args.grad_checkpoint == "on")
    compile_eval = args.compile_eval != "off"
    compile_eval_mode = "reduce-overhead" if args.compile_eval == "on" else args.compile_eval
    if compile_eval_mode == "off":
        compile_eval_mode = "default"
    compile_train = args.compile_train != "off"
    compile_train_mode = "default" if args.compile_train == "on" else args.compile_train
    if compile_train_mode == "off":
        compile_train_mode = "default"

    return build_gm15_cfg(
        SPECS[args.arm],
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
        continual=bool(args.continual),
        lr_decay_rounds=int(args.lr_decay_rounds),
        migrate_continual=bool(args.migrate_continual) or (args.migrate_from is not None),
    )


def run_train(args: argparse.Namespace, device: torch.device) -> int:
    spec = SPECS[args.arm]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    continual = bool(args.continual)
    save_tag = save_tag_for(args.arm, seed=args.seed, continual=continual)
    meta_fp = save_dir / f"gomoku15_multirule_{save_tag}_meta.json"
    ckpt_fp = save_dir / f"gomoku15_multirule_{save_tag}.pt"
    swa_fp = save_dir / f"gomoku15_multirule_{save_tag}_swa.pt"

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
                and not (save_dir / f"gomoku15_multirule_{save_tag}_e{int(m)}.pt").exists()
            ]
            if missing_ms:
                raise ValueError(
                    f"Cannot retroactively request or recover missing milestone(s) {missing_ms} on completed run at cum_nn_evals={old_evals}"
                )
            print(f"[gm15_allrules:train] skipping completed {args.arm} ({old_meta.get('cum_nn_evals')} evals)", flush=True)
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
        else (0.0 if continual else 1.0)
    )
    migrate_from_resume: Path | None = None
    target_resume = save_dir / f"gomoku15_multirule_{save_tag}_resume.pt"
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
        cand_src = save_dir / f"gomoku15_multirule_{legacy_tag}_resume.pt"
        if not cand_src.is_file():
            raise FileNotFoundError(
                f"--migrate-continual found neither {target_resume} nor legacy resume {cand_src}"
            )
        migrate_from_resume = cand_src
    train_restarts = load_multirule_train_restarts(Path(args.train_openings_file)) if ext_prob > 0.0 else []
    cfg = train_cfg_from_args(args, device)
    compile_eval, compile_eval_mode, use_grad_ckpt = cfg.compile_eval, cfg.compile_eval_mode, cfg.use_grad_checkpoint

    game = GAMES["gomoku15_multirule"]
    dev_name, amp_name = runtime_hardware_info(device)
    print(
        f"=== [gm15_allrules|{device}|s{args.seed}] Train {args.arm} (Freestyle+Standard+Renju, "
        f"sched={cfg.lr_schedule}(wu={cfg.lr_warmup_rounds},decay={cfg.lr_decay_rounds}/tot={lr_total_rounds}), "
        f"restarts={len(train_restarts)}@{ext_prob}, rand_open={cfg.random_opening_max_plies}@{cfg.random_opening_prob}, "
        f"rgsc={cfg.rgsc_prob}, win_c={cfg.replay_window_c}, win_r0={cfg.replay_window_r0}, buf_cap={cfg.root_buf_cap}, "
        f"rounds={rounds}, stop_after={stop_after_round}, "
        f"compile_eval={compile_eval}:{compile_eval_mode}, grad_ckpt={use_grad_ckpt}) ===",
        flush=True,
    )

    def _build_meta(
        *,
        completed_rounds: int,
        cum_evals: int,
        train_rows: int,
        swa_count: int,
        ext_restarts: int,
        total_petaflops: float,
        wall_seconds: float,
        migrated_at_evals: int = 0,
        milestone_records: dict,
        history: list,
    ) -> dict:
        return {
            "game": "gomoku15_multirule",
            "rule_cond_modes": 4,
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
            "root_buf_cap": int(cfg.root_buf_cap),
            "planned_rounds": rounds,
            "stop_after_round": stop_after_round,
            "n_evals_full": int(cfg.n_evals_full),
            "n_evals_fast": int(cfg.n_evals_fast),
            "external_restart_file": (str(args.train_openings_file) if ext_prob > 0.0 else ""),
            "external_restart_count": len(train_restarts),
            "external_restart_prob": float(ext_prob),
            "swa_scale": int(cfg.swa_scale),
            "swa_every": int(cfg.swa_every),
            "swa_start_round": int(cfg.swa_start_round),
            "swa_count": int(swa_count),
            "completed_rounds": int(completed_rounds),
            "param_count": sum(p.numel() for p in build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).parameters()),
            "cum_nn_evals": int(cum_evals),
            "train_rows": int(train_rows),
            "ext_restarts": int(ext_restarts),
            "total_petaflops": float(total_petaflops),
            "wall_seconds": float(wall_seconds),
            "migrated_at_evals": int(migrated_at_evals),
            "milestone_records": dict(milestone_records),
            "history": list(history),
            "device": str(device),
            "device_name": dev_name,
            "amp_dtype": amp_name,
            "seed": int(args.seed),
        }

    def _on_round_callback(r_done: int, _model, _swa_params, _buf, cb_entry: dict) -> None:
        if cb_entry.get("new_milestone"):
            meta_live = _build_meta(
                completed_rounds=int(r_done),
                cum_evals=int(cb_entry.get("cum_nn_evals", 0)),
                train_rows=int(cb_entry.get("train_rows", 0)),
                swa_count=int(cb_entry.get("swa_count", 0)),
                ext_restarts=int(cb_entry.get("ext_restarts", 0)),
                total_petaflops=float(cb_entry.get("total_petaflops", 0.0)),
                wall_seconds=float(cb_entry.get("wall_seconds", 0.0)),
                migrated_at_evals=int(cb_entry.get("migrated_at_evals", 0)),
                milestone_records=cb_entry.get("milestone_records") or {},
                history=cb_entry.get("history") or [],
            )
            save_json_atomic(meta_fp, meta_live)

    with experiment_lock(save_dir, f"gomoku15_multirule_{save_tag}"):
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
            external_restart_states=train_restarts,
            external_restart_prob=float(ext_prob),
            round_callback=_on_round_callback,
            actor_spool_dir=args.actor_spool_dir,
            max_model_lag_rounds=int(args.max_model_lag),
            migrate_from_resume=migrate_from_resume,
        )
        meta = _build_meta(
            completed_rounds=int(res.get("completed_rounds", target_rounds)),
            cum_evals=int(res.get("cum_nn_evals", 0)),
            train_rows=int(res.get("train_rows", 0)),
            swa_count=int(res.get("swa_count", 0)),
            ext_restarts=int(res.get("ext_restarts", 0)),
            total_petaflops=float(res.get("total_petaflops", 0.0)),
            wall_seconds=float(res.get("wall_seconds", 0.0)),
            migrated_at_evals=int(res.get("migrated_at_evals", 0)),
            milestone_records=res.get("milestone_records", {}),
            history=res.get("history", []),
        )
        meta["param_count"] = int(res.get("param_count", meta["param_count"]))
        save_json_atomic(meta_fp, meta)
    return 0


def run_eval(args: argparse.Namespace, device: torch.device) -> int:
    t0 = perf_counter()
    save_dir = Path(args.save_dir)
    save_tag = save_tag_for(args.arm, seed=args.seed, continual=bool(args.continual))
    ms = int(args.milestone)
    if ms < 0:
        raise ValueError(f"--milestone must be >= 0, got {ms}")
    ladder_fp = save_dir / f"ladder_{save_tag}.json"
    out_path = Path(args.out_file) if args.out_file else (save_dir / f"eval_{save_tag}_m{ms}.json")
    if paths_refer_to_same_target(out_path, ladder_fp):
        raise ValueError(f"--out-file {out_path} refuses to overwrite persisted ladder file {ladder_fp}")
    if ladder_fp.exists():
        _load_ladder_json_strict(ladder_fp)
    meta_fp = save_dir / f"gomoku15_multirule_{save_tag}_meta.json"
    eff_ms = ms
    if not meta_fp.exists():
        if ms != 0 or str(args.rapfi_weights) == "swa":
            raise FileNotFoundError(
                f"Metadata {meta_fp} missing; refusing fallback to _resume.pt for explicit milestone={ms} / weights={args.rapfi_weights}"
            )
        resume_fp = save_dir / f"gomoku15_multirule_{save_tag}_resume.pt"
        if not resume_fp.exists():
            raise FileNotFoundError(f"Missing both metadata {meta_fp} and resume checkpoint {resume_fp}")
        ck = torch.load(resume_fp, map_location=device, weights_only=False)
        game = GAMES["gomoku15_multirule"]
        m_eval = build_idea30_model(game, SPECS[args.arm], pass_token_mode="legacy", value_bins=3).to(device).eval()
        m_eval.load_state_dict(ck["model"], strict=True)
        eval_lbl = f"resume_r{ck.get('round', 0)}"
    else:
        meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        eff_ms = ms if ms > 0 else int(meta.get("cum_nn_evals", 0))
        if ms > 0 and not is_recorded_milestone(meta, ms):
            raise FileNotFoundError(f"Milestone {ms} not recorded in metadata {meta_fp}")
        swa_cnt = resolve_milestone_swa_count(meta, ms)
        target_fp, eval_lbl = select_eval_checkpoint(
            save_dir, "gomoku15_multirule", save_tag, meta, str(args.rapfi_weights), milestone=ms
        )
        raw_fp = save_dir / (f"gomoku15_multirule_{save_tag}_e{ms}.pt" if ms > 0 else f"gomoku15_multirule_{save_tag}.pt")
        swa_fp = save_dir / (f"gomoku15_multirule_{save_tag}_e{ms}_swa.pt" if ms > 0 else f"gomoku15_multirule_{save_tag}_swa.pt")
        swa_ok = (swa_cnt > 0 and swa_fp.exists())
        m_eval, _, sha_eval = load_idea30_model_with_sha(target_fp, meta_fp, device)
        game = GAMES["gomoku15_multirule"]

    rapfi_bin = Path(args.rapfi_bin)
    data_dir = Path(args.data_dir)
    rapfi_rows: list[dict] = []
    if not bool(getattr(args, "skip_rapfi", False)):
        if not rapfi_bin.exists():
            raise FileNotFoundError(f"Missing Rapfi binary {rapfi_bin}; pass --skip-rapfi to run probe-only eval")
        nodes_list = [int(x) for x in args.rapfi_nodes.split(",") if x.strip()]
        if not nodes_list:
            raise ValueError("--rapfi-nodes must specify at least one node budget unless --skip-rapfi is set")
        n_pairs = int(args.rapfi_pairs)
        if n_pairs <= 0:
            raise ValueError(f"--rapfi-pairs must be >= 1 unless --skip-rapfi is set, got {n_pairs}")
        our_m = int(args.our_eval_m)
        ag = GumbelSearchAgent(game, m_eval, device, budget_evals=our_m, max_considered_actions=16, use_proof_bounds=True)
        for rule_id, rp_rule in ((RULE_FREESTYLE, 0), (RULE_STANDARD, 1), (RULE_RENJU, 4)):
            rname = RULE_NAMES[rule_id]
            all_ops = load_rule_eval_moves(data_dir / f"gomoku15_eval_{rname}_50.json", expected_rule=rule_id)
            if len(all_ops) < n_pairs:
                raise ValueError(f"Requested --rapfi-pairs={n_pairs}, but {rname} eval suite has only {len(all_ops)} openings")
            ops = all_ops[:n_pairs]
            for r_nodes in nodes_list:
                ag._cache.clear()
                with RapfiGomocupPlayer(binary_path=rapfi_bin, max_node=r_nodes, threads=1, rule=rp_rule) as rp:
                    res = play_paired_rapfi_multirule(ag, rp, rule=rule_id, openings_moves=ops)
                w_eq = float(res["wins"]) + 0.5 * float(res["draws"])
                rec = {"weights": eval_lbl, "rule_name": rname, "our_evals": our_m, "rapfi_max_node": r_nodes, "wilson_lcb95": wilson_one_sided_lcb(w_eq, res["games"]), **res}
                rapfi_rows.append(rec)
                pl_v = rec.get("paired_lcb95_conservative")
                n_p = int(rec.get("pairs", len(rec.get("opening_scores", []))))
                pl_s = f"{pl_v*100:5.1f}%" if (n_p >= 2 and pl_v is not None) else "  N/A "
                print(
                    f"[gm15_allrules_eval:{args.arm}|{rname}] {eval_lbl}@M{our_m} vs Rapfi(n={r_nodes}): "
                    f"{rec['score']*100:5.1f}% (pLCB95={pl_s}, W{rec['wins']}-D{rec['draws']}-L{rec['losses']}, Elo {rec['elo_diff']:+.1f})",
                    flush=True,
                )

    # Pro opening protocol self-play sanity probe (`Swap2` and `Taraguchi-10` under Renju)
    ag_open = GumbelSearchAgent(game, m_eval, device, budget_evals=8, max_considered_actions=16, use_proof_bounds=True)
    ev = GumbelOpeningEvaluator(ag_open, budget_evals=8)
    ctrl = OpeningController(game)
    rng = np.random.default_rng(2026)
    opening_probes = []
    for op_rule in (OpeningRule.SWAP2, OpeningRule.TARAGUCHI10):
        st_op, b_holder, mvs, oinfo = ctrl.run_opening(rule=RULE_RENJU, op_rule=op_rule, eval_p1=ev, eval_p2=ev, rng=rng)
        opening_probes.append({"moves": mvs, "black_holder": b_holder, **oinfo})

    h2h_summary: dict[str, dict] = {}
    ladder_payload: dict | None = None
    data_dir_p = Path(args.data_dir)
    eval_suite_paths = [data_dir_p / f"gomoku15_eval_{RULE_NAMES[r]}_50.json" for r in (RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU)]
    if meta_fp.exists() and all(p.exists() for p in eval_suite_paths):
        ladder_states: list[bytes] = []
        rule_slices: dict[str, tuple[int, int]] = {}
        for rule_id, ep in zip((RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU), eval_suite_paths):
            rname = RULE_NAMES[rule_id]
            s_idx = len(ladder_states)
            for mvs in load_rule_eval_moves(ep, expected_rule=rule_id)[:16]:
                ladder_states.append(game.state_from_moves(rule_id, mvs) if mvs else game.initial_state(rule_id))
            rule_slices[rname] = (s_idx, len(ladder_states))

        ops_digest = compute_openings_digest(ladder_states)
        ladder_m = int(args.ladder_eval_m)
        suite_id = f"m{ladder_m}_n{len(ladder_states)}_{ops_digest}"

        ms_pat = re.compile(rf"^gomoku15_multirule_{re.escape(save_tag)}_e([0-9]+)\.pt$")
        ckpt_ms_list: list[tuple[int, Path]] = []
        for p in save_dir.iterdir():
            if p.is_file() and (m := ms_pat.match(p.name)) is not None:
                mv = int(m.group(1))
                if is_recorded_milestone(meta, mv):
                    ckpt_ms_list.append((mv, p))

        current_player_shas: dict[str, str] = {}
        for mv, p_ckpt in ckpt_ms_list:
            current_player_shas[f"e{mv}"] = compute_file_sha256(p_ckpt)
            if resolve_milestone_swa_count(meta, mv) > 0:
                p_sw = save_dir / f"gomoku15_multirule_{save_tag}_e{mv}_swa.pt"
                if p_sw.is_file():
                    current_player_shas[f"e{mv}_swa"] = compute_file_sha256(p_sw)
        swa_ms_pat = re.compile(rf"^gomoku15_multirule_{re.escape(save_tag)}_e([0-9]+)_swa\.pt$")
        for p in save_dir.iterdir():
            if not p.is_file():
                continue
            m = swa_ms_pat.match(p.name)
            if m:
                mv = int(m.group(1))
                if is_recorded_milestone(meta, mv) and resolve_milestone_swa_count(meta, mv) > 0:
                    current_player_shas.setdefault(f"e{mv}_swa", compute_file_sha256(p))

        if eval_lbl == "raw":
            cand_raw_m, sha_raw_cand = m_eval, sha_eval
        else:
            cand_raw_m, _, sha_raw_cand = load_idea30_model_with_sha(raw_fp, meta_fp, device)
        cand_swa_m = None
        sha_swa_cand: str | None = None
        if swa_ok:
            if eval_lbl == "swa":
                cand_swa_m, sha_swa_cand = m_eval, sha_eval
            else:
                cand_swa_m, _, sha_swa_cand = load_idea30_model_with_sha(swa_fp, meta_fp, device)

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
            "gomoku15_multirule",
            save_tag,
            meta,
            ms,
            ckpt_ms_list,
            cand_raw_m.state_dict(),
            cand_swa_m.state_dict() if cand_swa_m is not None else None,
            reserved_names=reserved_names,
        )
        current_player_shas.setdefault(str(id_info["cand_raw_name"]), sha_raw_cand)
        if sha_swa_cand is not None and id_info.get("cand_swa_name"):
            current_player_shas.setdefault(str(id_info["cand_swa_name"]), sha_swa_cand)

        existing_ids: set[str] = set()
        if old_lad is not None:
            existing_ids = {
                str(r.get("match_id", ""))
                for r, is_arch in (
                    [(row, False) for row in old_lad.get("matches", [])]
                    + [(row, True) for row in old_lad.get("archived_matches", [])]
                )
                if is_reusable_suite_match(
                    r,
                    suite_id=suite_id,
                    allowed_player_fn=lambda p: is_allowed_meta_player(meta, p),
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

        ladder_matches: list[dict] = []
        if eff_ms > 0 and (raw_prev or (cand_swa_m is not None and swa_prev)):
            def _rule_breakdown(rec_m: dict) -> dict[str, dict]:
                oscores_all = [float(x) for x in rec_m.get("opening_scores_a", [])]
                owdl_all = rec_m.get("opening_wdl_a")
                out_br: dict[str, dict] = {}
                for rn, (si, ei) in rule_slices.items():
                    sub_sc = oscores_all[si:ei]
                    if not sub_sc:
                        continue
                    g_r = 2 * len(sub_sc)
                    w_eq = 2.0 * float(sum(sub_sc))
                    if not (isinstance(owdl_all, list) and len(owdl_all) >= ei):
                        raise ValueError(f"Arena record missing exact opening_wdl_a slice for rule={rn}")
                    sub_wdl = owdl_all[si:ei]
                    w_cnt = int(sum(int(w) for w, _, _ in sub_wdl))
                    d_cnt = int(sum(int(d) for _, d, _ in sub_wdl))
                    l_cnt = int(sum(int(l) for _, _, l in sub_wdl))
                    pst_r = paired_stats_full(sub_sc)
                    out_br[rn] = {
                        "games": int(g_r),
                        "wins_a": int(w_cnt),
                        "draws": int(d_cnt),
                        "losses_a": int(l_cnt),
                        "score_a": float(w_eq / g_r),
                        "paired_se": pst_r["paired_se"],
                        "paired_lcb95": pst_r["paired_lcb95"],
                        "paired_lcb95_normal": pst_r["paired_lcb95_normal"],
                        "paired_lcb95_conservative": pst_r["paired_lcb95_conservative"],
                        "wilson_lcb95": wilson_one_sided_lcb(w_eq, g_r),
                    }
                return out_br

            ladder_models: dict[str, tuple] = {"cand_raw": (cand_raw_m, None)}
            if cand_swa_m is not None:
                ladder_models["cand_swa"] = (cand_swa_m, None)
            target_raw = raw_prev[-2:]
            target_swa = [swa_prev[-1]] if (cand_swa_m is not None and swa_prev) else []

            def _ensure_gm_ms(pms: int) -> bool:
                lbl = f"e{pms}"
                if lbl in ladder_models:
                    return True
                pfp = save_dir / f"gomoku15_multirule_{save_tag}_e{pms}.pt"
                if pfp.exists():
                    mp, _, _ = load_idea30_model_with_sha(pfp, meta_fp, device)
                    ladder_models[lbl] = (mp, None)
                    return True
                return False

            for pms in sorted(set(target_raw) | set(target_swa)):
                _ensure_gm_ms(pms)

            arena = Idea30Arena(game, ladder_models, device, arena_batch_size=64, log_prefix=f"[gm15_ladder:{args.arm}]")
            cands_gm: list[tuple[str, str, list[int]]] = [("cand_raw", cand_name, target_raw)]
            if "cand_swa" in ladder_models and cand_swa_name is not None and target_swa:
                cands_gm.append(("cand_swa", str(cand_swa_name), target_swa))
            for clbl, player_a, opps in cands_gm:
                srow: dict[str, float] = {}
                for pms in opps:
                    ref_lbl = f"e{pms}"
                    if ref_lbl not in ladder_models:
                        continue
                    _, rec_l, _ = arena.play_cached(clbl, ladder_m, ref_lbl, ladder_m, ladder_states, opening_seed=9501, max_considered_actions=16)
                    rec_br = _rule_breakdown(rec_l)
                    srow[f"vs_e{pms}_m{ladder_m}"] = float(rec_l["score_a"])
                    srow[f"elo_vs_e{pms}"] = float(rec_l["elo_diff"])
                    if rec_l.get("paired_lcb95_conservative") is not None:
                        srow[f"paired_lcb95_vs_e{pms}"] = float(rec_l["paired_lcb95_conservative"])
                    if rec_l.get("paired_lcb95_normal") is not None:
                        srow[f"paired_lcb95_normal_vs_e{pms}"] = float(rec_l["paired_lcb95_normal"])
                    for rn, rinfo in rec_br.items():
                        srow[f"vs_e{pms}_{rn}"] = float(rinfo["score_a"])
                        if rinfo.get("paired_lcb95_conservative") is not None:
                            srow[f"paired_lcb95_vs_e{pms}_{rn}"] = float(rinfo["paired_lcb95_conservative"])
                        if rinfo.get("paired_lcb95_normal") is not None:
                            srow[f"paired_lcb95_normal_vs_e{pms}_{rn}"] = float(rinfo["paired_lcb95_normal"])
                    ladder_matches.append(
                        {
                            "player_a": player_a,
                            "player_b": ref_lbl,
                            "sha_a": current_player_shas.get(player_a),
                            "sha_b": current_player_shas.get(ref_lbl),
                            "budget": ladder_m,
                            "ops_digest": ops_digest,
                            "suite_id": suite_id,
                            "wins_a": int(rec_l["wins_a"]),
                            "draws": int(rec_l["draws"]),
                            "losses_a": int(rec_l["losses_a"]),
                            "score_a": float(rec_l["score_a"]),
                            "elo_diff": float(rec_l["elo_diff"]),
                            "paired_se": rec_l.get("paired_se"),
                            "paired_lcb95": rec_l.get("paired_lcb95"),
                            "paired_lcb95_normal": rec_l.get("paired_lcb95_normal"),
                            "paired_lcb95_conservative": rec_l.get("paired_lcb95_conservative"),
                            "wilson_lcb95": rec_l.get("wilson_lcb95"),
                            "by_rule": rec_br,
                        }
                    )
                if srow:
                    h2h_summary[clbl] = srow

            # Backfill any missing adjacent milestone links across the full chain
            for idx in range(1, len(all_prev)):
                hi_p, lo_p = all_prev[idx], all_prev[idx - 1]
                link_id = f"e{hi_p}__vs__e{lo_p}__m{ladder_m}"
                if link_id not in existing_ids and _ensure_gm_ms(hi_p) and _ensure_gm_ms(lo_p):
                    _, rec_lk, _ = arena.play_cached(f"e{hi_p}", ladder_m, f"e{lo_p}", ladder_m, ladder_states, opening_seed=9501, max_considered_actions=16)
                    ladder_matches.append(
                        {
                            "player_a": f"e{hi_p}",
                            "player_b": f"e{lo_p}",
                            "sha_a": current_player_shas.get(f"e{hi_p}"),
                            "sha_b": current_player_shas.get(f"e{lo_p}"),
                            "budget": ladder_m,
                            "ops_digest": ops_digest,
                            "suite_id": suite_id,
                            "wins_a": int(rec_lk["wins_a"]),
                            "draws": int(rec_lk["draws"]),
                            "losses_a": int(rec_lk["losses_a"]),
                            "score_a": float(rec_lk["score_a"]),
                            "elo_diff": float(rec_lk["elo_diff"]),
                            "paired_se": rec_lk.get("paired_se"),
                            "paired_lcb95": rec_lk.get("paired_lcb95"),
                            "paired_lcb95_normal": rec_lk.get("paired_lcb95_normal"),
                            "paired_lcb95_conservative": rec_lk.get("paired_lcb95_conservative"),
                            "wilson_lcb95": rec_lk.get("wilson_lcb95"),
                            "by_rule": _rule_breakdown(rec_lk),
                        }
                    )

        if ladder_matches or (ms > 0 and ladder_fp.exists()):
            eph_players = ({cand_name} | ({str(cand_swa_name)} if (cand_swa_m is not None and cand_swa_name is not None) else set())) if ms == 0 else None
            ladder_payload = update_milestone_ladder_file(
                ladder_fp,
                ladder_matches,
                anchor_player=(f"e{all_prev[0]}" if all_prev else None),
                anchor_elo=1000.0,
                suite_id=suite_id,
                by_rule_names=("freestyle", "standard", "renju"),
                allowed_player_fn=lambda p: is_allowed_meta_player(meta, p),
                ephemeral_players=eph_players,
                current_player_shas=current_player_shas,
                persist=(ms > 0),
            )
            if ladder_payload.get("leaderboard"):
                anc_p = str(ladder_payload.get("anchor_player") or (f"e{all_prev[0]}" if all_prev else ""))
                by_rule_ladders = ladder_payload.get("by_rule") or {}
                print(
                    f"[gm15_ladder:{args.arm}] Multi-rule Bradley-Terry Elo (anchor {anc_p}=1000.0, components={ladder_payload.get('n_components')}):",
                    flush=True,
                )
                for row in ladder_payload["leaderboard"]:
                    d_s = f"{row['delta_vs_prev']:+.1f}" if row["delta_vs_prev"] is not None else "   N/A"
                    se_v = float(row.get("elo_se", 0.0))
                    se_s = f"±{se_v:4.0f}" if se_v > 0.0 else " ±0  "
                    pn = row["player"]
                    rule_s = " ".join(
                        f"{rn[:2]}={by_rule_ladders[rn]['ratings'][pn]['elo']:.0f}"
                        for rn in ("freestyle", "standard", "renju")
                        if rn in by_rule_ladders and pn in by_rule_ladders[rn].get("ratings", {})
                    )
                    disc_s = " [disconnected]" if not row.get("connected_to_anchor", True) else ""
                    print(
                        f"  {pn:14s}: Elo {row['elo']:7.1f} ({se_s}, step {d_s:>6s}, G={row['games']}, W{row['wins']}-D{row['draws']}-L{row['losses']}) [{rule_s}]{disc_s}",
                        flush=True,
                    )
    payload = {
        "exp": "gomoku15_multirule_eval",
        "arm": args.arm,
        "milestone": int(ms),
        "eff_milestone": int(eff_ms),
        "weights": eval_lbl,
        "h2h_summary": h2h_summary,
        "ladder": ladder_payload,
        "rapfi_rows": rapfi_rows,
        "opening_probes": opening_probes,
        "seconds": float(perf_counter() - t0),
    }
    if paths_refer_to_same_target(out_path, ladder_fp):
        raise ValueError(f"--out-file {out_path} refuses to overwrite persisted ladder file {ladder_fp}")
    save_json_atomic(out_path, payload)
    print(f"[gm15_allrules:eval] SAVED {out_path}", flush=True)
    return 0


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
    ap.add_argument("--milestones", default="")
    ap.add_argument("--continual", action="store_true", help="Enable horizon-free inv_sqrt LR, power-law replay window, and pure-rule openings.")
    ap.add_argument("--lr-decay-rounds", type=int, default=256)
    ap.add_argument("--migrate-continual", action="store_true", help="Allow migrating a legacy cosine resume checkpoint to continual mode.")
    ap.add_argument("--migrate-from", type=Path, default=None, help="Explicit legacy *_resume.pt checkpoint path to migrate into continual mode.")
    ap.add_argument("--root-buf-cap", type=int, default=0)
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
