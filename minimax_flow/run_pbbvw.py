"""Unified 3-axis experiment runner for idea-0023 (PB-BVW) on Level 1 (Gomoku15 + Othello8)
and Level 2 (9x9 Go vs PGRM-L1 and real C++ KataGo GTP).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import record
from minimax_flow.arena import AlphaBetaAgent, PolicyAgent, RandomAgent, generate_diverse_openings, play_paired_match
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.katago_gtp import KataGoGTPPlayer, play_vs_katago
from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import (
    GumbelSearchAgent,
    PBBVWConfig,
    PBSearchAgent,
    estimate_fwd_flops_per_state,
    experiment_lock,
    begin_artifact_update,
    train_gumbel_az,
    train_pbbvw,
)
from minimax_flow.run_pgrm_go9 import _gpu_index, _katago_opponents
from minimax_flow.run_pgrm_l3 import _PUCTAgent
from minimax_flow.run_stage0 import _device_label
from minimax_flow.train import ArmConfig, run_arm


LAB = Path(__file__).resolve().parents[1]
TRACK_L1 = "pbbvw-level1"
TRACK_GO9 = "pbbvw-go9"

KATAGO_BIN = Path.home() / "tengen" / "engines" / "katago" / "katago"
ENV_SH = Path.home() / "tengen" / "env.sh"


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record._write_json(str(path), obj)


def _check_unsupported_lr_swa_flags(args, arm_name: str) -> None:
    lr_schedule = str(getattr(args, "lr_schedule", "constant"))
    lr_min_ratio = float(getattr(args, "lr_min_ratio", 0.1))
    lr_warmup_rounds = int(getattr(args, "lr_warmup_rounds", 0))
    swa_scale = int(getattr(args, "swa_scale", 0))
    swa_every = int(getattr(args, "swa_every", 1))
    swa_start_round = int(getattr(args, "swa_start_round", 16))
    if (
        lr_schedule != "constant"
        or not math.isclose(lr_min_ratio, 0.1, rel_tol=1e-9, abs_tol=1e-12)
        or lr_warmup_rounds != 0
        or swa_scale != 0
        or swa_every != 1
        or swa_start_round != 16
    ):
        raise ValueError(
            f"Option B flags (--lr-schedule/--lr-min-ratio/--lr-warmup-rounds, --swa-*) "
            f"are only supported by Gumbel trainer arms, not --arm {arm_name}"
        )


def run_train_arm(args) -> dict:
    save_arm = f"{args.arm}{getattr(args, 'arm_tag', '')}"
    args.save_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.game}_{save_arm}"
    with experiment_lock(args.save_dir, prefix):
        return _run_train_arm(args, save_arm)


def _run_train_arm(args, save_arm: str) -> dict:
    game = Go9Game(max_moves=args.max_moves) if args.game == "go9" else GAMES[args.game]
    save_dir = args.save_dir

    milestones = tuple(int(x) for x in args.milestones.split(",") if x.strip())
    eval_every_arg = int(getattr(args, "eval_every", 0))
    effective_eval_every = eval_every_arg if eval_every_arg > 0 else max(2, args.rounds // 8)
    if args.arm in ("pb_bvw", "gumbel_az", "gumbel_az_l1", "pb_gumbel_l1", "pb_gumbel_hl", "pb_gumbel_dag", "pb_gumbel_wdl"):
        is_wdl = args.arm == "pb_gumbel_wdl"
        is_hl = args.arm in ("pb_gumbel_hl", "pb_gumbel_dag")
        use_pb_arg = getattr(args, "use_proof_bounds", "auto")
        is_pb_gumbel = args.arm in ("pb_gumbel_l1", "pb_gumbel_hl", "pb_gumbel_dag", "pb_gumbel_wdl") if use_pb_arg == "auto" else (use_pb_arg == "on")
        is_dag_arm = args.arm == "pb_gumbel_dag"
        fast_vf_arg = getattr(args, "fast_vf", "auto")
        train_fast_vf = (False if is_wdl else is_pb_gumbel) if fast_vf_arg == "auto" else (fast_vf_arg == "on")
        pass_token_arg = getattr(args, "pass_token_mode", "auto")
        pass_token_mode = ("cls" if is_wdl else "legacy") if pass_token_arg == "auto" else pass_token_arg
        use_dag = bool(is_dag_arm or getattr(args, "use_dag", False))
        use_ews = bool(is_dag_arm or getattr(args, "use_ews", False))
        rgsc_arg = float(getattr(args, "rgsc_prob", -1.0))
        rgsc_prob = (0.25 if is_dag_arm else 0.0) if rgsc_arg < 0.0 else rgsc_arg
        arch = ("hybrid" if (is_hl or is_wdl) else "transformer") if args.arch == "auto" else args.arch
        value_bins = (3 if is_wdl else (31 if is_hl else 0)) if int(args.value_bins) < 0 else int(args.value_bins)
        p_full_search = float(getattr(args, "p_full_search", 0.25))
        field_w_arg = float(getattr(args, "field_weight", -1.0))
        field_weight = (0.0 if args.arm == "gumbel_az" else 0.05) if field_w_arg < 0.0 else field_w_arg
        ownership_mode = str(getattr(args, "ownership_mode", "stones"))
        enable_aux_heads = bool(getattr(args, "enable_aux_heads", False))
        score_loss_weight = float(getattr(args, "score_loss_weight", 0.0))
        st_value_weight = float(getattr(args, "st_value_weight", 0.0))
        opp_policy_weight = float(getattr(args, "opp_policy_weight", 0.0))
        policy_surprise_weight = float(getattr(args, "policy_surprise_weight", 0.0))
        cond_mode = str(getattr(args, "cond_mode", "none"))
        cond_start_layer = int(getattr(args, "cond_start_layer", 0))
        cond_norm = bool(getattr(args, "cond_norm", False))
        n_experts = int(getattr(args, "n_experts", 4))
        lora_rank = int(getattr(args, "lora_rank", 8))
        n_buckets = int(getattr(args, "n_buckets", 8))
        optimizer_name = str(getattr(args, "optimizer", "adamw"))
        muon_lr = float(getattr(args, "muon_lr", 0.002))
        muon_wd = float(getattr(args, "muon_wd", 0.01))
        intra_tree = bool(getattr(args, "intra_tree", False))
        intra_min_visits = int(getattr(args, "intra_min_visits", 1))
        intra_scale_mode = str(getattr(args, "intra_scale_mode", "root"))
        field_reduction = str(getattr(args, "field_reduction", "mean"))
        field_balance_mode = str(getattr(args, "field_balance_mode", "fixed"))
        field_grad_target = float(getattr(args, "field_grad_target", 0.25))
        field_balance_every = int(getattr(args, "field_balance_every", 16))
        two_fold_replay = bool(getattr(args, "two_fold_replay", False))
        tau_schedule_evals = int(getattr(args, "tau_schedule_evals", 0))
        lr_schedule = str(getattr(args, "lr_schedule", "constant"))
        lr_min_ratio = float(getattr(args, "lr_min_ratio", 0.1))
        lr_warmup_rounds = int(getattr(args, "lr_warmup_rounds", 0))
        swa_scale = int(getattr(args, "swa_scale", 0))
        swa_every = int(getattr(args, "swa_every", 1))
        swa_start_round = int(getattr(args, "swa_start_round", 16))
        cfg = PBBVWConfig(
            arch=arch,
            d_model=args.d_model,
            n_heads=4,
            depth=args.depth,
            lr=args.lr,
            n_evals_full=16,
            p_full_search=p_full_search,
            reanalyze_frac=0.25,
            field_weight=field_weight,
            node_batch_size=args.node_batch,
            td_batch_size=args.td_batch_size,
            td_batch_trajs=args.td_batch_trajs,
            n_parallel_sp=args.n_parallel_sp,
            use_d4=not args.no_d4,
            allow_fp16=not args.no_fp16,
            use_proof_bounds=is_pb_gumbel,
            value_bins=value_bins,
            train_fast_value_field=train_fast_vf,
            use_dag=use_dag,
            use_ews_flow=use_ews,
            rgsc_prob=rgsc_prob,
            c_visit=args.c_visit,
            c_scale=args.c_scale,
            root_buf_cap=args.root_buf_cap,
            pass_token_mode=pass_token_mode,
            value_loss_weight=float(getattr(args, "value_loss_weight", 1.0)),
            ownership_mode=ownership_mode,
            enable_aux_heads=enable_aux_heads,
            score_loss_weight=score_loss_weight,
            st_value_weight=st_value_weight,
            opp_policy_weight=opp_policy_weight,
            policy_surprise_weight=policy_surprise_weight,
            cond_mode=cond_mode,
            cond_start_layer=cond_start_layer,
            cond_norm=cond_norm,
            n_experts=n_experts,
            lora_rank=lora_rank,
            n_buckets=n_buckets,
            optimizer=optimizer_name,
            muon_lr=muon_lr,
            muon_wd=muon_wd,
            intra_tree_policy=intra_tree,
            intra_tree_min_visits=intra_min_visits,
            intra_scale_mode=intra_scale_mode,
            field_reduction=field_reduction,
            field_balance_mode=field_balance_mode,
            field_grad_target=field_grad_target,
            field_balance_every=field_balance_every,
            two_fold_replay=two_fold_replay,
            tau_schedule_evals=tau_schedule_evals,
            lr_schedule=lr_schedule,
            lr_min_ratio=lr_min_ratio,
            lr_warmup_rounds=lr_warmup_rounds,
            swa_scale=swa_scale,
            swa_every=swa_every,
            swa_start_round=swa_start_round,
        )
        if args.arm == "pb_bvw":
            _check_unsupported_lr_swa_flags(args, args.arm)
            if (
                field_balance_mode != "fixed"
                or field_reduction != "mean"
                or intra_tree
                or intra_scale_mode != "root"
                or two_fold_replay
                or tau_schedule_evals > 0
            ):
                raise ValueError(
                    "Gumbel-only flags (--field-balance-mode != fixed, --field-reduction != mean, --intra-tree, "
                    "--intra-scale-mode != root, --two-fold-replay, --tau-schedule-evals > 0) "
                    "are not supported by --arm pb_bvw"
                )
            res = train_pbbvw(
                game, cfg,
                seed=args.seed,
                rounds=args.rounds,
                evals_per_round=args.evals_per_round,
                train_steps_per_round=args.train_steps,
                device=args.device_obj,
                save_dir=save_dir,
                arm_name=save_arm,
                milestone_evals=milestones,
                eval_every=effective_eval_every,
            )
        else:
            res = train_gumbel_az(
                game, cfg,
                seed=args.seed,
                rounds=args.rounds,
                evals_per_round=args.evals_per_round,
                train_steps_per_round=args.train_steps,
                device=args.device_obj,
                save_dir=save_dir,
                arm_name=save_arm,
                milestone_evals=milestones,
                eval_every=effective_eval_every,
                checkpoint_every=int(getattr(args, "checkpoint_every", 0)),
                resume=bool(getattr(args, "resume", False)),
            )
        gr_fv = res.get("grad_ratio_field_to_v")
        gr_fm = res.get("grad_ratio_field_to_main")
        meta = {
            "game": args.game,
            "arm": save_arm,
            "base_arm": args.arm,
            "arch": arch,
            "value_bins": value_bins,
            "use_proof_bounds": is_pb_gumbel,
            "train_fast_value_field": train_fast_vf,
            "use_dag": use_dag,
            "use_ews_flow": use_ews,
            "rgsc_prob": rgsc_prob,
            "c_visit": float(args.c_visit),
            "c_scale": float(args.c_scale),
            "root_buf_cap": int(args.root_buf_cap),
            "pass_token_mode": pass_token_mode,
            "value_loss_weight": float(getattr(args, "value_loss_weight", 1.0)),
            "p_full_search": p_full_search,
            "field_weight": field_weight,
            "ownership_mode": ownership_mode,
            "enable_aux_heads": enable_aux_heads,
            "score_bins": cfg.score_bins,
            "score_loss_weight": score_loss_weight,
            "st_value_weight": st_value_weight,
            "opp_policy_weight": opp_policy_weight,
            "policy_surprise_weight": policy_surprise_weight,
            "cond_mode": cond_mode,
            "cond_start_layer": cond_start_layer,
            "cond_norm": cond_norm,
            "n_experts": n_experts,
            "lora_rank": lora_rank,
            "n_buckets": n_buckets,
            "optimizer": optimizer_name,
            "muon_lr": muon_lr,
            "muon_wd": muon_wd,
            "intra_tree_policy": intra_tree,
            "intra_tree_min_visits": intra_min_visits,
            "intra_scale_mode": intra_scale_mode,
            "field_reduction": field_reduction,
            "field_balance_mode": field_balance_mode,
            "field_grad_target": field_grad_target,
            "field_balance_every": field_balance_every,
            "two_fold_replay": bool(two_fold_replay or field_balance_mode in ("rmsnorm_cos", "interface_fixed")),
            "tau_schedule_evals": tau_schedule_evals,
            "lr_schedule": lr_schedule,
            "lr_min_ratio": lr_min_ratio,
            "lr_warmup_rounds": lr_warmup_rounds,
            "final_lr": float(res.get("final_lr", args.lr)),
            "swa_scale": swa_scale,
            "swa_every": swa_every,
            "swa_start_round": swa_start_round,
            "swa_count": int(res.get("swa_count", 0)),
            "field_eff_weight": float(res.get("field_eff_weight", field_weight)),
            "eval_every": int(effective_eval_every),
            "completed_rounds": int(res.get("completed_rounds", args.rounds)),
            "grad_ratio_field_to_main": None if gr_fm is None else float(gr_fm),
            "grad_ratio_field_to_v": None if gr_fv is None else float(gr_fv),
            "grad_ratio_intra_to_root": float(res.get("grad_ratio_intra_to_root", 0.0)),
            "iface_steps": int(res.get("iface_steps", 0)),
            "iface_cross_cos_steps": int(res.get("iface_cross_cos_steps", 0)),
            "iface_skipped_steps": int(res.get("iface_skipped_steps", 0)),
            "iface_rho_mean": float(res.get("iface_rho_mean", 0.0)),
            "iface_cross_cos_mean": float(res.get("iface_cross_cos_mean", 0.0)),
            "iface_cos_pf_mean": float(res.get("iface_cos_pf_mean", 0.0)),
            "iface_ratio_mean": float(res.get("iface_ratio_mean", 0.0)),
            "field_priv_ce_mean": float(res.get("field_priv_ce_mean", 0.0)),
            "lr": float(args.lr),
            "enable_work_head": use_ews,
            "detach_work_head": not use_ews,
            "use_d4": not args.no_d4,
            "seed": args.seed,
            "device": _device_label(args.device_obj),
            "param_count": res["param_count"],
            "d_model": args.d_model,
            "depth": args.depth,
            "cum_nn_evals": res["cum_nn_evals"],
            "train_rows": res["train_rows"],
            "online_train_rows": res.get("online_train_rows", res["train_rows"]),
            "target_fwd_rows": res.get("target_fwd_rows", 0),
            "total_dag_hits": res.get("total_dag_hits", 0),
            "rgsc_restarts": res.get("rgsc_restarts", 0),
            "ews_nonzero_grad_frac": res.get("ews_nonzero_grad_frac", 0.0),
            "total_petaflops": res["total_petaflops"],
            "estimated_petaflops": res.get("estimated_petaflops", res["total_petaflops"]),
            "wall_seconds": res["wall_seconds"],
            "history": res["history"],
        }
    else:
        _check_unsupported_lr_swa_flags(args, args.arm)
        ckpt_path = str(save_dir / f"{args.game}_{save_arm}.pt")
        acfg = ArmConfig(
            arm=args.arm,
            d_model=args.d_model,
            n_heads=4,
            depth=args.depth,
            lr=args.lr,
            field_weight=0.05 if args.arm == "pgrm_l1" else 0.0,
            n_evals_per_move=16,
            td_batch_trajs=args.td_batch_trajs,
            search_n_parallel=4,
        )
        t0 = perf_counter()
        begin_artifact_update(save_dir, f"{args.game}_{save_arm}")
        res = run_arm(
            game, None, None, acfg,
            seed=args.seed,
            rounds=args.rounds,
            evals_per_round=args.evals_per_round,
            train_steps_per_round=args.train_steps,
            device=args.device_obj,
            eval_every=effective_eval_every,
            checkpoint_path=ckpt_path,
            checkpoint_every=max(4, args.rounds // 6),
        )
        wall_sec = perf_counter() - t0
        torch.save(res["model"].state_dict(), ckpt_path)
        cum_ev = int(res["history"][-1]["cum_nn_evals"])
        fwd_flops = estimate_fwd_flops_per_state(res["model"], game)
        # Compute matched train_rows accurately
        avg_len = float(np.mean([len(t.actions) for t in res["trajectories"]])) if res["trajectories"] else float(game.n_cells // 2)
        if args.arm == "az_fixed":
            est_rows = args.rounds * args.train_steps * 256
        else:
            est_rows = int(args.rounds * args.train_steps * args.td_batch_trajs * avg_len)
        pf = (fwd_flops * cum_ev + 3.0 * fwd_flops * est_rows) / 1e15
        meta = {
            "game": args.game,
            "arm": save_arm,
            "base_arm": args.arm,
            "seed": args.seed,
            "device": _device_label(args.device_obj),
            "param_count": res["param_count"],
            "d_model": args.d_model,
            "depth": args.depth,
            "eval_every": int(effective_eval_every),
            "cum_nn_evals": cum_ev,
            "train_rows": est_rows,
            "total_petaflops": float(pf),
            "wall_seconds": float(wall_sec),
            "n_trajs": len(res["trajectories"]),
            "avg_game_plies": avg_len,
            "history": res["history"],
        }
    _save_json(save_dir / f"{args.game}_{save_arm}_meta.json", meta)
    print(f"[pbbvw:train:{args.game}:{save_arm}] evals={meta['cum_nn_evals']} rows={meta['train_rows']} PF={meta['total_petaflops']:.4f} time={meta['wall_seconds']:.1f}s", flush=True)
    return meta


def _load_model(
    game,
    path: Path,
    d_model: int,
    depth: int,
    enable_work_head: bool,
    device: torch.device,
    *,
    arch: str = "transformer",
    value_bins: int = 0,
    detach_work_head: bool = True,
    pass_token_mode: str = "legacy",
    enable_aux_heads: bool = False,
    score_bins: int = 21,
    cond_mode: str = "none",
    cond_start_layer: int = 0,
    cond_norm: bool = False,
    n_experts: int = 4,
    lora_rank: int = 8,
    n_buckets: int = 8,
) -> BoardTransformer:
    m = BoardTransformer(
        game, d_model=d_model, n_heads=4, depth=depth,
        enable_work_head=enable_work_head, detach_work_head=detach_work_head,
        arch=arch, value_bins=value_bins, pass_token_mode=pass_token_mode,
        enable_aux_heads=enable_aux_heads, score_bins=score_bins,
        cond_mode=cond_mode, cond_start_layer=cond_start_layer,
        cond_norm=cond_norm,
        n_experts=n_experts, lora_rank=lora_rank, n_buckets=n_buckets,
    ).to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    return m


def _load_arm_model(
    game,
    sd: Path,
    gname: str,
    arm: str,
    d_model: int,
    depth: int,
    enable_work_head: bool,
    device: torch.device,
    *,
    arch_override: str = "auto",
    value_bins_override: int = -1,
) -> tuple[BoardTransformer, dict]:
    meta_fp = sd / f"{gname}_{arm}_meta.json"
    meta = json.loads(meta_fp.read_text(encoding="utf-8")) if meta_fp.exists() else {}
    is_wdl_like = "wdl" in arm
    is_hl_like = arm in ("pb_gumbel_hl", "pb_gumbel_dag") or "hl" in arm or "dag" in arm
    default_arch = "hybrid" if (is_hl_like or is_wdl_like) else "transformer"
    default_bins = 3 if is_wdl_like else (31 if is_hl_like else 0)
    arch = meta.get("arch", default_arch) if arch_override == "auto" else arch_override
    if arch == "auto":
        arch = default_arch
    vb = int(meta.get("value_bins", default_bins)) if value_bins_override < 0 else int(value_bins_override)
    ew = bool(meta.get("enable_work_head", meta.get("use_ews_flow", enable_work_head or arm == "pb_gumbel_dag")))
    dwh = bool(meta.get("detach_work_head", not ew))
    ptm = str(meta.get("pass_token_mode", "cls" if is_wdl_like else "legacy"))
    aux_heads = bool(meta.get("enable_aux_heads", ("uos_p12" in arm) or ("s1b" in arm)))
    sc_bins = int(meta.get("score_bins", 21))
    m = _load_model(
        game, sd / f"{gname}_{arm}.pt",
        int(meta.get("d_model", d_model)), int(meta.get("depth", depth)),
        ew, device, arch=arch, value_bins=vb, detach_work_head=dwh, pass_token_mode=ptm,
        enable_aux_heads=aux_heads, score_bins=sc_bins,
        cond_mode=str(meta.get("cond_mode", "none")),
        cond_start_layer=int(meta.get("cond_start_layer", 0)),
        cond_norm=bool(meta.get("cond_norm", False)),
        n_experts=int(meta.get("n_experts", 4)),
        lora_rank=int(meta.get("lora_rank", 8)),
        n_buckets=int(meta.get("n_buckets", 8)),
    )
    return m, meta


def run_eval_l1(args) -> dict:
    game = GAMES[args.game]
    dev = args.device_obj
    sd = args.save_dir
    openings = generate_diverse_openings(game, args.openings, plies=4, seed=2029)

    agents = {}
    if (sd / f"{args.game}_pb_bvw.pt").exists():
        m_pb, _ = _load_arm_model(game, sd, args.game, "pb_bvw", args.d_model, args.depth, True, dev, arch_override=args.arch, value_bins_override=args.value_bins)
        agents["PB-BVW(M=1)"] = PBSearchAgent(game, m_pb, dev, budget_evals=1)
        agents["PB-BVW(PB16)"] = PBSearchAgent(game, m_pb, dev, budget_evals=16)
    if (sd / f"{args.game}_gumbel_az_l1.pt").exists():
        m_gl1, _ = _load_arm_model(game, sd, args.game, "gumbel_az_l1", args.d_model, args.depth, False, dev, arch_override=args.arch, value_bins_override=args.value_bins)
        agents["Gumbel-L1(M=1)"] = GumbelSearchAgent(game, m_gl1, dev, budget_evals=1)
        agents["Gumbel-L1(G16)"] = GumbelSearchAgent(game, m_gl1, dev, budget_evals=16)
    if (sd / f"{args.game}_pb_gumbel_l1.pt").exists():
        m_pgl1, _ = _load_arm_model(game, sd, args.game, "pb_gumbel_l1", args.d_model, args.depth, False, dev, arch_override=args.arch, value_bins_override=args.value_bins)
        agents["PB-Gumbel(M=1)"] = GumbelSearchAgent(game, m_pgl1, dev, budget_evals=1, use_proof_bounds=True)
        agents["PB-Gumbel(PG16)"] = GumbelSearchAgent(game, m_pgl1, dev, budget_evals=16, use_proof_bounds=True)
    if (sd / f"{args.game}_pb_gumbel_hl.pt").exists():
        m_pghl, _ = _load_arm_model(game, sd, args.game, "pb_gumbel_hl", args.d_model, args.depth, False, dev, arch_override=args.arch, value_bins_override=args.value_bins)
        agents["PB-Gumbel-HL(M=1)"] = GumbelSearchAgent(game, m_pghl, dev, budget_evals=1, use_proof_bounds=True)
        agents["PB-Gumbel-HL(PG16)"] = GumbelSearchAgent(game, m_pghl, dev, budget_evals=16, use_proof_bounds=True)
    if (sd / f"{args.game}_gumbel_az.pt").exists():
        m_g, _ = _load_arm_model(game, sd, args.game, "gumbel_az", args.d_model, args.depth, False, dev, arch_override=args.arch, value_bins_override=args.value_bins)
        agents["Gumbel-AZ(M=1)"] = GumbelSearchAgent(game, m_g, dev, budget_evals=1)
        agents["Gumbel-AZ(G16)"] = GumbelSearchAgent(game, m_g, dev, budget_evals=16)
    if (sd / f"{args.game}_pgrm_l1.pt").exists():
        m_l1 = _load_model(game, sd / f"{args.game}_pgrm_l1.pt", args.d_model, args.depth, False, dev)
        agents["PGRM-L1(M=1)"] = PolicyAgent(game, m_l1, dev, tau=0.025, search_evals=0)
        agents["PGRM-L1(FE16)"] = PolicyAgent(game, m_l1, dev, tau=0.025, search_evals=16)
    if (sd / f"{args.game}_az_fixed.pt").exists():
        m_az = _load_model(game, sd / f"{args.game}_az_fixed.pt", args.d_model, args.depth, False, dev)
        agents["AZ(M=1)"] = PolicyAgent(game, m_az, dev, tau=1.0, search_evals=0)
        agents["AZ(PUCT16)"] = _PUCTAgent(game, m_az, dev, n_evals=16, tau_model=1.0)

    agents["Random"] = RandomAgent(game, seed=2029)
    if args.game == "othello8":
        agents["AB3"] = AlphaBetaAgent(game, depth=3)

    matchups = [
        ("pg_l1_1_vs_gl1_1", "PB-Gumbel(M=1)", "Gumbel-L1(M=1)"),
        ("pg_l1_16_vs_gl1_16", "PB-Gumbel(PG16)", "Gumbel-L1(G16)"),
        ("pg_l1_16_vs_m1", "PB-Gumbel(PG16)", "PB-Gumbel(M=1)"),
        ("pg_l1_16_vs_pb16", "PB-Gumbel(PG16)", "PB-BVW(PB16)"),
        ("pg_hl_1_vs_gl1_1", "PB-Gumbel-HL(M=1)", "Gumbel-L1(M=1)"),
        ("pg_hl_16_vs_gl1_16", "PB-Gumbel-HL(PG16)", "Gumbel-L1(G16)"),
        ("pg_hl_16_vs_pg_l1_16", "PB-Gumbel-HL(PG16)", "PB-Gumbel(PG16)"),
        ("pg_hl_16_vs_m1", "PB-Gumbel-HL(PG16)", "PB-Gumbel-HL(M=1)"),
        ("pg_hl_16_vs_pb16", "PB-Gumbel-HL(PG16)", "PB-BVW(PB16)"),
        ("pg_l1_16_vs_random", "PB-Gumbel(PG16)", "Random"),
        ("pg_hl_16_vs_random", "PB-Gumbel-HL(PG16)", "Random"),
        ("pb1_vs_gumbel_l1_m1", "PB-BVW(M=1)", "Gumbel-L1(M=1)"),
        ("pb16_vs_gumbel_l1_16", "PB-BVW(PB16)", "Gumbel-L1(G16)"),
        ("pb1_vs_gumbel16", "PB-BVW(M=1)", "Gumbel-L1(G16)"),
        ("pb16_vs_gumbel_az16", "PB-BVW(PB16)", "Gumbel-AZ(G16)"),
        ("pb1_vs_l1_1", "PB-BVW(M=1)", "PGRM-L1(M=1)"),
        ("pb1_vs_az16", "PB-BVW(M=1)", "AZ(PUCT16)"),
        ("pb16_vs_l1_fe16", "PB-BVW(PB16)", "PGRM-L1(FE16)"),
        ("pb16_vs_az16", "PB-BVW(PB16)", "AZ(PUCT16)"),
        ("pb16_vs_pb1", "PB-BVW(PB16)", "PB-BVW(M=1)"),
        ("gumbel_l1_16_vs_m1", "Gumbel-L1(G16)", "Gumbel-L1(M=1)"),
        ("pb16_vs_random", "PB-BVW(PB16)", "Random"),
        ("gumbel_l1_16_vs_random", "Gumbel-L1(G16)", "Random"),
        ("l1_fe16_vs_random", "PGRM-L1(FE16)", "Random"),
        ("az16_vs_random", "AZ(PUCT16)", "Random"),
    ]
    if args.game == "othello8":
        matchups += [
            ("pg_l1_16_vs_ab3", "PB-Gumbel(PG16)", "AB3"),
            ("pg_hl_16_vs_ab3", "PB-Gumbel-HL(PG16)", "AB3"),
            ("pb1_vs_ab3", "PB-BVW(M=1)", "AB3"),
            ("pb16_vs_ab3", "PB-BVW(PB16)", "AB3"),
            ("gumbel_l1_16_vs_ab3", "Gumbel-L1(G16)", "AB3"),
            ("l1_fe16_vs_ab3", "PGRM-L1(FE16)", "AB3"),
            ("az16_vs_ab3", "AZ(PUCT16)", "AB3"),
        ]

    t0 = perf_counter()
    results = {}
    for key, a_name, b_name in matchups:
        if a_name not in agents or b_name not in agents:
            continue
        res = play_paired_match(game, agents[a_name], agents[b_name], openings)
        results[key] = {"agent_a": a_name, "agent_b": b_name, **res}
        print(f"[eval_l1:{args.game}] {a_name} vs {b_name}: {res['score_a']*100:.1f}% (W{res['wins_a']}-D{res['draws']}-L{res['losses_a']}, Elo {res['elo_diff']:+.1f})", flush=True)
    out = {"game": args.game, "device": _device_label(dev), "openings": args.openings, "seconds": perf_counter() - t0, "results": results}
    _save_json(sd / f"{args.game}_arena.json", out)
    return out


def _load_go9_pbbvw_agents(save_dir: Path, ref_dir: Path, game_eval: Go9Game, device: torch.device) -> dict[str, object]:
    agents: dict[str, object] = {}
    for label, fname in (
        ("PB-BVW@1M", "go9_pb_bvw_e1024000.pt"),
        ("PB-BVW@2M", "go9_pb_bvw_e2048000.pt"),
        ("PB-BVW@4M", "go9_pb_bvw.pt"),
    ):
        p = save_dir / fname
        if p.exists():
            m = _load_model(game_eval, p, 128, 6, True, device)
            agents[f"{label}(M=1)"] = PBSearchAgent(game_eval, m, device, budget_evals=1)
            agents[f"{label}(PB16)"] = PBSearchAgent(game_eval, m, device, budget_evals=16)
            agents[f"{label}(PB64)"] = PBSearchAgent(game_eval, m, device, budget_evals=64)

    for prefix, arm, tag, use_pb in (
        ("Gumbel-L1", "gumbel_az_l1", "G", False),
        ("Gumbel-L1-Hyb", "gumbel_az_l1_hyb_cls", "GH", False),
        ("PB-Gumbel", "pb_gumbel_l1", "PG", True),
        ("PB-Gumbel-Huber", "pb_gumbel_l1_hyb_cls_huber", "PGH", True),
        ("PB-Gumbel-HL", "pb_gumbel_hl", "PG", True),
        ("PB-Gumbel-DAG", "pb_gumbel_dag", "PGD", True),
        ("PB-Gumbel-DAG-v2", "pb_gumbel_dag_v2", "PGDv2", True),
        ("PB-Gumbel-WDL", "pb_gumbel_wdl", "PGW", True),
        ("PB-Gumbel-WDL-Cal", "pb_gumbel_wdl_vw035", "PGWC", True),
        ("Gumbel-WDL-Cal", "pb_gumbel_wdl_nopb_vw035", "GWC", False),
        ("UOS-P1", "pb_gumbel_wdl_uos_p1", "U1_", True),
        ("UOS-P12", "pb_gumbel_wdl_uos_p12", "U12_", True),
        ("UOS-P123", "pb_gumbel_wdl_uos_p123", "U123_", True),
        ("S1b-Clean", "pb_gumbel_wdl_s1b_clean", "S1C_", False),
        ("S1b-Full", "pb_gumbel_wdl_s1b_full", "S1F_", False),
        ("S1b-Clean-128", "pb_gumbel_wdl_s1b_clean128", "S1C128_", False),
        ("S1b-ScAda-128", "pb_gumbel_wdl_s1b_scada128", "S1A128_", False),
        ("S1b-Full-128", "pb_gumbel_wdl_s1b_full128", "S1F128_", False),
        ("PB-Gumbel-WDL-DAG", "pb_gumbel_wdl_dag", "PGWD", True),
    ):
        meta_fp = save_dir / f"go9_{arm}_meta.json"
        if not meta_fp.exists() and not (save_dir / f"go9_{arm}.pt").exists():
            continue
        meta = json.loads(meta_fp.read_text(encoding="utf-8")) if meta_fp.exists() else {}
        d_m = int(meta.get("d_model", 128))
        dep = int(meta.get("depth", 6))
        is_wdl_arm = "wdl" in arm
        is_hyb_arm = ("hl" in arm) or ("dag" in arm) or ("hyb" in arm) or is_wdl_arm
        arch = meta.get("arch", "hybrid" if is_hyb_arm else "transformer")
        vb = int(meta.get("value_bins", 0 if "huber" in arm else (3 if is_wdl_arm else (31 if ("hl" in arm or "dag" in arm) else 0))))
        ew = bool(meta.get("enable_work_head", meta.get("use_ews_flow", arm in ("pb_gumbel_dag", "pb_gumbel_dag_v2"))))
        dwh = bool(meta.get("detach_work_head", not ew))
        use_dag = bool(meta.get("use_dag", "dag" in arm))
        use_pb_actual = bool(meta.get("use_proof_bounds", use_pb))
        aux_heads = bool(meta.get("enable_aux_heads", ("uos_p12" in arm) or ("s1b" in arm)))
        sc_bins = int(meta.get("score_bins", 21))
        cond_mode = str(meta.get("cond_mode", "none"))
        cond_start_layer = int(meta.get("cond_start_layer", 0))
        cond_norm = bool(meta.get("cond_norm", False))
        n_experts = int(meta.get("n_experts", 4))
        lora_rank = int(meta.get("lora_rank", 8))
        n_buckets = int(meta.get("n_buckets", 8))
        cv = float(meta.get("c_visit", 50.0))
        cs = float(meta.get("c_scale", 1.0))
        ptm = str(meta.get("pass_token_mode", "cls" if (is_wdl_arm or "cls" in arm) else "legacy"))
        for ms_tag, fname in (
            ("@1M", f"go9_{arm}_e1024000.pt"),
            ("@2M", f"go9_{arm}_e2048000.pt"),
            ("@4M", f"go9_{arm}.pt"),
        ):
            p = save_dir / fname
            if p.exists():
                m = _load_model(
                    game_eval, p, d_m, dep, ew, device,
                    arch=arch, value_bins=vb, detach_work_head=dwh, pass_token_mode=ptm,
                    enable_aux_heads=aux_heads, score_bins=sc_bins,
                    cond_mode=cond_mode, cond_start_layer=cond_start_layer, cond_norm=cond_norm,
                    n_experts=n_experts, lora_rank=lora_rank, n_buckets=n_buckets,
                )
                agents[f"{prefix}{ms_tag}(M=1)"] = GumbelSearchAgent(game_eval, m, device, budget_evals=1, c_visit=cv, c_scale=cs, use_proof_bounds=use_pb_actual, use_dag=use_dag)
                agents[f"{prefix}{ms_tag}({tag}16)"] = GumbelSearchAgent(game_eval, m, device, budget_evals=16, c_visit=cv, c_scale=cs, use_proof_bounds=use_pb_actual, use_dag=use_dag)
                agents[f"{prefix}{ms_tag}({tag}64)"] = GumbelSearchAgent(game_eval, m, device, budget_evals=64, c_visit=cv, c_scale=cs, use_proof_bounds=use_pb_actual, use_dag=use_dag)
                if ms_tag == "@4M" and arm in ("pb_gumbel_hl", "pb_gumbel_dag"):
                    agents[f"{prefix}@4M({tag}16c)"] = GumbelSearchAgent(game_eval, m, device, budget_evals=16, c_visit=10.0, c_scale=0.1, use_proof_bounds=use_pb, use_dag=use_dag)
                    agents[f"{prefix}@4M({tag}64c)"] = GumbelSearchAgent(game_eval, m, device, budget_evals=64, c_visit=10.0, c_scale=0.1, use_proof_bounds=use_pb, use_dag=use_dag)

    for label, fname, tau_m in (
        ("PGRM-L1@1M", "go9_pgrm_l1.pt", 0.025),
        ("PyTorch-AZ@1M", "go9_az_fixed.pt", 1.0),
    ):
        p = ref_dir / fname
        if p.exists():
            m = _load_model(game_eval, p, 128, 6, False, device)
            if "PGRM" in label:
                agents[f"{label}(M=1)"] = PolicyAgent(game_eval, m, device, tau=tau_m, search_evals=0)
                agents[f"{label}(FE16)"] = PolicyAgent(game_eval, m, device, tau=tau_m, search_evals=16)
            else:
                agents[f"{label}(PUCT16)"] = _PUCTAgent(game_eval, m, device, n_evals=16, tau_model=tau_m)
    return agents


def run_eval_go9_pytorch(args) -> dict:
    game_eval = Go9Game(max_moves=200)
    agents = _load_go9_pbbvw_agents(args.save_dir, args.ref_dir, game_eval, args.device_obj)
    openings = generate_diverse_openings(game_eval, args.openings, plies=4, seed=2026)

    matchups = [
        ("gl1_1m_16_vs_m1", "Gumbel-L1@1M(G16)", "Gumbel-L1@1M(M=1)"),
        ("gl1_1m_m1_vs_pgrm1m_m1", "Gumbel-L1@1M(M=1)", "PGRM-L1@1M(M=1)"),
        ("gl1_1m_16_vs_pgrm1m_fe16", "Gumbel-L1@1M(G16)", "PGRM-L1@1M(FE16)"),
        ("gl1_4m_16_vs_m1", "Gumbel-L1@4M(G16)", "Gumbel-L1@4M(M=1)"),
        ("gl1_4m_m1_vs_pgrm1m_m1", "Gumbel-L1@4M(M=1)", "PGRM-L1@1M(M=1)"),
        ("gl1_4m_16_vs_pgrm1m_fe16", "Gumbel-L1@4M(G16)", "PGRM-L1@1M(FE16)"),
        ("gl1_4m_16_vs_az1m_16", "Gumbel-L1@4M(G16)", "PyTorch-AZ@1M(PUCT16)"),
        ("pb1m_m1_vs_pgrm1m_m1", "PB-BVW@1M(M=1)", "PGRM-L1@1M(M=1)"),
        ("pb1m_16_vs_pgrm1m_fe16", "PB-BVW@1M(PB16)", "PGRM-L1@1M(FE16)"),
        ("pb1m_16_vs_pb1m_m1", "PB-BVW@1M(PB16)", "PB-BVW@1M(M=1)"),
        ("pb1m_16_vs_az1m_16", "PB-BVW@1M(PB16)", "PyTorch-AZ@1M(PUCT16)"),
        ("pb4m_16_vs_pb4m_m1", "PB-BVW@4M(PB16)", "PB-BVW@4M(M=1)"),
        ("pb4m_m1_vs_pgrm1m_m1", "PB-BVW@4M(M=1)", "PGRM-L1@1M(M=1)"),
        ("pb4m_16_vs_pgrm1m_fe16", "PB-BVW@4M(PB16)", "PGRM-L1@1M(FE16)"),
        ("pb4m_16_vs_az1m_16", "PB-BVW@4M(PB16)", "PyTorch-AZ@1M(PUCT16)"),
    ]
    t0 = perf_counter()
    results = {}
    for key, a_name, b_name in matchups:
        if a_name not in agents or b_name not in agents:
            continue
        res = play_paired_match(game_eval, agents[a_name], agents[b_name], openings)
        results[key] = {"agent_a": a_name, "agent_b": b_name, **res}
        print(f"[eval_go9_py] {a_name} vs {b_name}: {res['score_a']*100:.1f}% (W{res['wins_a']}-D{res['draws']}-L{res['losses_a']}, Elo {res['elo_diff']:+.1f})", flush=True)
    out = {"device": _device_label(args.device_obj), "openings": args.openings, "seconds": perf_counter() - t0, "results": results}
    _save_json(args.save_dir / "go9_pytorch_arena.json", out)
    return out


def run_eval_go9_katago(args) -> dict:
    game_eval = Go9Game(max_moves=300)
    agents = _load_go9_pbbvw_agents(args.save_dir, args.ref_dir, game_eval, args.device_obj)
    opps = _katago_opponents()
    gpu_id = _gpu_index(args.device_obj)
    challengers = [x.strip() for x in args.challengers.split(",") if x.strip()]
    opp_names = [x.strip() for x in args.opponents.split(",") if x.strip()]

    t0 = perf_counter()
    rows = []
    for opp_name in opp_names:
        opp_info = opps[opp_name]
        with KataGoGTPPlayer(
            katago_bin=KATAGO_BIN, model_path=opp_info["model"],
            visits=opp_info["visits"], gpu_id=gpu_id, env_sh=ENV_SH,
        ) as kg:
            for ch in challengers:
                ag = agents[ch]
                if hasattr(ag, "_cache"):
                    ag._cache.clear()
                res = play_vs_katago(game_eval, ag, kg, args.games, verify_score=True)
                sc = res["score"]
                elo_diff = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else max(-400.0, min(400.0, 400.0 * math.log10(sc / (1.0 - sc)))))
                row = {"challenger": ch, "opponent": opp_name, "opponent_label": opp_info["label"], "opponent_visits": opp_info["visits"], "opponent_elo": opp_info["elo"], "elo_diff": float(elo_diff), **res}
                rows.append(row)
                print(
                    f"[eval_go9_katago] {ch} vs {opp_name}: {sc*100:.1f}% "
                    f"(W{res['wins']}-D{res['draws']}-L{res['losses']}, mismatch={res['score_mismatches']}, dead_diff={res.get('dead_stone_diffs', 0)}, plies={res['avg_plies']:.1f})",
                    flush=True,
                )
    out_fp = args.out_file or (args.save_dir / "go9_katago_arena.json")
    out = {"device": _device_label(args.device_obj), "seconds": perf_counter() - t0, "rows": rows}
    _save_json(out_fp, out)
    return out


def run_write_records(args) -> None:
    import shutil

    rr = args.records
    sd = args.save_dir

    # Declare Level 1 track + write per-game runs if present
    l1_labels = {
        "pb1_vs_gumbel_l1_m1": "纯网络 · PB-BVW(M=1) 对战 Gumbel-L1(M=1) 得分率",
        "pb16_vs_gumbel_l1_16": "16 评估 · PB-BVW(PB16) 对战 Gumbel-L1(G16) 得分率",
        "pb1_vs_gumbel16": "PB-BVW(M=1) 对战 Gumbel-L1(G16) 得分率",
        "pb16_vs_pb1": "同权重缩放 · PB-BVW(PB16) 对战 PB-BVW(M=1) 得分率",
        "gumbel_l1_16_vs_m1": "同权重缩放 · Gumbel-L1(G16) 对战 Gumbel-L1(M=1) 得分率",
        "pb16_vs_random": "PB-BVW(PB16) 对战 Random 得分率",
        "gumbel_l1_16_vs_random": "Gumbel-L1(G16) 对战 Random 得分率",
        "pb1_vs_ab3": "PB-BVW(M=1) 对战 AlphaBeta(depth=3) 得分率",
        "pb16_vs_ab3": "PB-BVW(PB16) 对战 AlphaBeta(depth=3) 得分率",
        "gumbel_l1_16_vs_ab3": "Gumbel-L1(G16) 对战 AlphaBeta(depth=3) 得分率",
        "pb16_vs_rapfi_n1": "PB-BVW(PB16) 对战 Rapfi(nodes=1) 得分率",
        "pb16_vs_rapfi_n4": "PB-BVW(PB16) 对战 Rapfi(nodes=4) 得分率",
        "pb16_vs_rapfi_n16": "PB-BVW(PB16) 对战 Rapfi(nodes=16) 得分率",
        "gumbel16_vs_rapfi_n1": "Gumbel-L1(G16) 对战 Rapfi(nodes=1) 得分率",
        "gumbel16_vs_rapfi_n4": "Gumbel-L1(G16) 对战 Rapfi(nodes=4) 得分率",
        "gumbel16_vs_rapfi_n16": "Gumbel-L1(G16) 对战 Rapfi(nodes=16) 得分率",
        "pb1_vs_l1_1": "PB-BVW(M=1) 对战 PGRM-L1(M=1) 得分率",
        "pb1_vs_az16": "PB-BVW(M=1) 对战 AZ(PUCT16) 得分率",
        "pb16_vs_l1_fe16": "PB-BVW(PB16) 对战 PGRM-L1(FE16) 得分率",
        "pb16_vs_az16": "PB-BVW(PB16) 对战 AZ(PUCT16) 得分率",
        "cum_nn_evals": "PB-BVW 总前向评估预算（全额计入 Reanalyze）",
        "online_train_rows": "PB-BVW 反向传播训练总样本行",
        "target_fwd_rows": "PB-BVW 目标网络额外前向评估行",
        "estimated_petaflops": "PB-BVW 估算总浮点算力（PetaFLOPs）",
        "gumbel_cum_nn_evals": "Gumbel-L1 总前向评估预算",
        "gumbel_online_train_rows": "Gumbel-L1 反向传播训练总样本行",
        "gumbel_estimated_petaflops": "Gumbel-L1 估算总浮点算力（PetaFLOPs）",
    }
    has_l1 = any((sd / f"{g}_arena.json").exists() for g in ("gomoku15", "othello8"))
    if has_l1:
        _save_json(rr / "tracks" / f"{TRACK_L1}.json", {
            "id": TRACK_L1,
            "title": "Level 1 双棋验证 · 15×15 五子棋 + 8×8 黑白棋（PB-BVW vs 现代 Gumbel-L1 + Rapfi/AB3）",
            "description": "在统一 Rust 位棋盘引擎与严格 3 轴等账（前向评估 / 训练行与 PetaFLOPs / 同卡墙钟）下，对比 PB-BVW 与现代 Gumbel AlphaZero + L1 规范场、AlphaBeta(depth=3) 及外部 SOTA 五子棋引擎 Rapfi。",
            "device": "NVIDIA RTX 4070 Ti SUPER + RTX 2080 Ti ×2",
            "budget": {"value": 2, "unit": "双棋独立严格 3 轴等账（黑白棋 512K / 五子棋 1.024M 等评估）"},
            "metric": {"key": "pb16_vs_gumbel_l1_16", "label": l1_labels["pb16_vs_gumbel_l1_16"], "unit": "分", "direction": "higher"},
            "labels": l1_labels,
            "noise": None,
        })
        for gname, gtitle, gbudget in (
            ("gomoku15", "15×15 无禁手五子棋 (1.024M)", "1.024M"),
            ("othello8", "8×8 标准黑白棋 (512K)", "512K"),
        ):
            ap = sd / f"{gname}_arena.json"
            if not ap.exists():
                continue
            ar = json.loads(ap.read_text(encoding="utf-8"))
            metas = {
                arm: json.loads((sd / f"{gname}_{arm}_meta.json").read_text(encoding="utf-8"))
                for arm in ("pb_bvw", "gumbel_az_l1", "gumbel_az", "pgrm_l1", "az_fixed")
                if (sd / f"{gname}_{arm}_meta.json").exists()
            }
            rid = f"pbbvw-l1-{gname}"
            if (rr / "runs" / rid).exists():
                shutil.rmtree(rr / "runs" / rid)
            dev_str = str(ar.get("device") or metas.get("pb_bvw", {}).get("device") or "NVIDIA GeForce RTX 2080 Ti")
            run = record.Run.create(
                str(rr), rid, title=f"{gtitle} · PB-BVW vs 现代 Gumbel-L1（含外部锚点）",
                track=TRACK_L1, contributor="home-lab", backend="local",
                device=dev_str, kind="experiment",
                change="严格 Codex 审计后 3 轴等账：Score-Bounded Minimax + 全树蒸馏 + 后向值波 + MM-CES vs 现代 Gumbel-L1 (Sequential Halving + Playout Cap + D4 + L1)。",
                idea="idea-0023",
                sources=[
                    "arxiv-1712.01815", "arxiv-1902.10565", "arxiv-2404.16364",
                    "arxiv-2405.05594", "arxiv-2506.13249", "arxiv-2503.13178",
                    "web-gumbel-muzero", "web-rapfi",
                ],
            )
            r = ar["results"]
            metrics = {k: float(v["score_a"]) for k, v in r.items() if k in l1_labels}
            if "pb_bvw" in metas:
                mpb = metas["pb_bvw"]
                metrics["cum_nn_evals"] = float(mpb["cum_nn_evals"])
                metrics["online_train_rows"] = float(mpb.get("online_train_rows", mpb["train_rows"]))
                metrics["target_fwd_rows"] = float(mpb.get("target_fwd_rows", 0))
                metrics["estimated_petaflops"] = float(mpb.get("estimated_petaflops", mpb["total_petaflops"]))
            if "gumbel_az_l1" in metas:
                mg = metas["gumbel_az_l1"]
                metrics["gumbel_cum_nn_evals"] = float(mg["cum_nn_evals"])
                metrics["gumbel_online_train_rows"] = float(mg.get("online_train_rows", mg["train_rows"]))
                metrics["gumbel_estimated_petaflops"] = float(mg.get("estimated_petaflops", mg["total_petaflops"]))

            details_obj: dict = {"arena": ar, "train_metas": metas}
            if gname == "gomoku15":
                rapfi_data = {}
                for rname, prefix, fname in (
                    ("pb_bvw", "pb16_vs_rapfi", "rapfi_v2_pbbvw.json"),
                    ("gumbel_az_l1", "gumbel16_vs_rapfi", "rapfi_v2_gumbel.json"),
                ):
                    rfp = sd / fname
                    if rfp.exists():
                        rd = json.loads(rfp.read_text(encoding="utf-8"))
                        rapfi_data[rname] = rd
                        for row in rd.get("rows", []):
                            mn = int(row["rapfi_max_node"])
                            mk = f"{prefix}_n{mn}"
                            if mk in l1_labels:
                                metrics[mk] = float(row["score"])
                if rapfi_data:
                    details_obj["rapfi"] = rapfi_data

            _save_json(Path(run.dir) / "details.json", details_obj)
            ok = (metrics.get("pb16_vs_pb1", 0.0) >= 0.55) and (metrics.get("pb16_vs_gumbel_l1_16", 0.0) >= 0.50)
            note_parts = [
                f"{gbudget} M=1 vs Gumbel(M=1)={metrics.get('pb1_vs_gumbel_l1_m1', 0.0)*100:.1f}%",
                f"PB16 vs G16={metrics.get('pb16_vs_gumbel_l1_16', 0.0)*100:.1f}%",
                f"PB16 vs M1={metrics.get('pb16_vs_pb1', 0.0)*100:.1f}%",
            ]
            if gname == "othello8" and "pb16_vs_ab3" in metrics:
                note_parts.append(f"vs AB3: PB16={metrics['pb16_vs_ab3']*100:.1f}% / G16={metrics.get('gumbel_l1_16_vs_ab3', 0.0)*100:.1f}%")
            if gname == "gomoku15" and "gumbel16_vs_rapfi_n1" in metrics:
                note_parts.append(
                    f"vs Rapfi(n=1): PB16={metrics.get('pb16_vs_rapfi_n1', 0.0)*100:.1f}% / G16={metrics['gumbel16_vs_rapfi_n1']*100:.1f}% (n=4: {metrics.get('gumbel16_vs_rapfi_n4', 0.0)*100:.1f}%)"
                )
            tot_wall = float(ar.get("seconds", 0.0)) + sum(float(m.get("wall_seconds", 0.0)) for m in metas.values())
            run.finish(metrics, seconds=tot_wall, cost_basis=f"同卡（{dev_str}）3 轴等账实测。", verdict={
                "decision": "pass" if ok else "fail",
                "note": " | ".join(note_parts),
                "rule": "Level 1 门禁：同权重 PB16 胜 M=1 >= 55% 且 16-eval 对抗现代 Gumbel-L1(G16) >= 50%",
            })

    # Declare Go9 Level 2 track & records if present
    go9_labels = {
        "pb1m_m1_vs_pgrm1m_m1": "等 1M 评估 · PB-BVW@1M(M=1) vs PGRM-L1@1M(M=1)",
        "pb1m_16_vs_pgrm1m_fe16": "等 1M 评估 · PB-BVW@1M(PB16) vs PGRM-L1@1M(FE16)",
        "pb1m_16_vs_pb1m_m1": "同权重 @1M · PB-BVW@1M(PB16) vs PB-BVW@1M(M=1)",
        "pb1m_16_vs_az1m_16": "等 1M 评估 · PB-BVW@1M(PB16) vs PyTorch-AZ@1M(PUCT16)",
        "pb4m_16_vs_pb4m_m1": "同权重 @4M · PB-BVW@4M(PB16) vs PB-BVW@4M(M=1)",
        "pb4m_m1_vs_pgrm1m_m1": "PB-BVW@4M(M=1) vs PGRM-L1@1M(M=1)",
        "pb4m_16_vs_pgrm1m_fe16": "PB-BVW@4M(PB16) vs PGRM-L1@1M(FE16)",
        "pb4m_16_vs_az1m_16": "PB-BVW@4M(PB16) vs PyTorch-AZ@1M(PUCT16)",
        "pb4m_m1_vs_katago_b6_v1": "PB-BVW@4M(M=1) vs KataGo b6-v1",
        "pb4m_16_vs_katago_b6_v1": "PB-BVW@4M(PB16) vs KataGo b6-v1",
        "pb4m_64_vs_katago_b6_v1": "PB-BVW@4M(PB64) vs KataGo b6-v1",
        "pb4m_64_vs_katago_4h5_v1": "PB-BVW@4M(PB64) vs 同机 KataGo 4.5h (v=1)",
        "pb4m_64_vs_katago_4h5_v16": "PB-BVW@4M(PB64) vs 同机 KataGo 4.5h (v=16)",
        "pb4m_64_vs_katago_g6_v1": "PB-BVW@4M(PB64) vs go9-v2 锚点 g6-v1 (0 Elo)",
        "pb4m_64_vs_katago_g10a_v1": "PB-BVW@4M(PB64) vs go9-v2 锚点 g10a-v1",
        "score_mismatches": "KataGo GTP 判分不一致局数（必须为 0）",
        "verified_games": "双虚手正常终局核验局数",
        "capped_games": "达 max_moves 截断局数",
        "cum_nn_evals": "PB-BVW@4M 总前向评估数",
        "online_train_rows": "PB-BVW@4M 反向传播训练总样本行",
        "target_fwd_rows": "PB-BVW@4M 目标网络额外前向评估行",
        "estimated_petaflops": "PB-BVW@4M 估算总浮点算力（PetaFLOPs）",
    }
    go9_py_path = sd / "go9_pytorch_arena.json"
    go9_kg_files = sorted(sd.glob("go9_katago_arena*.json"))
    if go9_py_path.exists() or go9_kg_files:
        _save_json(rr / "tracks" / f"{TRACK_GO9}.json", {
            "id": TRACK_GO9,
            "title": "Level 2 · 9×9 围棋 PB-BVW 三轴效率对比 PGRM-L1 与 KataGo",
            "description": "使用 RTX 4070 Ti SUPER (BF16) + Rust pgrm_core 运行 PB-BVW 至 4.096M 评估（4.19M 训练行），在 1M 等前向评估与 4M 下对阵 Phase 4 PGRM-L1@1M、PyTorch-AZ@1M 与真实 KataGo 4.5h/b6/g6。",
            "device": "NVIDIA RTX 4070 Ti SUPER (train BF16) + RTX 2080 Ti (eval)",
            "budget": {"value": 4096000, "unit": "前向评估（4.19M 在线训练行，全额计入搜索与后向波前 Reanalyze）"},
            "metric": {"key": "pb4m_64_vs_katago_4h5_v1", "label": go9_labels["pb4m_64_vs_katago_4h5_v1"], "unit": "分", "direction": "higher"},
            "labels": go9_labels,
            "noise": None,
        })
        meta_path = sd / "go9_pb_bvw_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        py_data = json.loads(go9_py_path.read_text(encoding="utf-8")) if go9_py_path.exists() else {"results": {}, "seconds": 0.0}
        kg_map: dict[tuple[str, str], dict] = {}
        kg_sec = 0.0
        for fp in go9_kg_files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            kg_sec += float(d.get("seconds", 0.0))
            for row in d.get("rows", []):
                kg_map[(row["challenger"], row["opponent"])] = row
        kg_rows = list(kg_map.values())

        rid_go9 = "pbbvw-go9-eval"
        if (rr / "runs" / rid_go9).exists():
            shutil.rmtree(rr / "runs" / rid_go9)
        run = record.Run.create(
            str(rr), rid_go9, title="9×9 围棋 · PB-BVW (@1M/@4M) 对决 PGRM-L1@1M 与真实 KataGo GTP",
            track=TRACK_GO9, contributor="home-lab", backend="local",
            device="NVIDIA RTX 4070 Ti SUPER (train BF16) + RTX 2080 Ti (GTP)", kind="experiment",
            change="验证 Codex 审计后 PB-BVW 在 9×9 围棋上的 3 轴表现（4.03M 评估 / 4.19M 训练行，中盘 proven≈0.0175），对比 Phase 4 PGRM-L1@1M（1.02M 评估 / 11.19M 训练行）及真实 KataGo 阶梯。",
            idea="idea-0023",
            sources=["arxiv-1902.10565", "arxiv-2403.00564", "arxiv-2404.16364", "arxiv-2405.05594", "arxiv-2506.13249"],
        )
        metrics = {k: float(v["score_a"]) for k, v in py_data.get("results", {}).items() if k in go9_labels}
        if meta:
            metrics["cum_nn_evals"] = float(meta["cum_nn_evals"])
            metrics["online_train_rows"] = float(meta.get("online_train_rows", meta["train_rows"]))
            metrics["target_fwd_rows"] = float(meta.get("target_fwd_rows", 0))
            metrics["estimated_petaflops"] = float(meta.get("estimated_petaflops", meta["total_petaflops"]))
        metrics["score_mismatches"] = float(sum(int(r.get("score_mismatches", 0)) for r in kg_rows))
        metrics["verified_games"] = float(sum(int(r.get("verified_games", 0)) for r in kg_rows))
        metrics["capped_games"] = float(sum(int(r.get("capped_games", 0)) for r in kg_rows))
        for mk, ch, opp in (
            ("pb4m_m1_vs_katago_b6_v1", "PB-BVW@4M(M=1)", "b6-v1"),
            ("pb4m_16_vs_katago_b6_v1", "PB-BVW@4M(PB16)", "b6-v1"),
            ("pb4m_64_vs_katago_b6_v1", "PB-BVW@4M(PB64)", "b6-v1"),
            ("pb4m_64_vs_katago_4h5_v1", "PB-BVW@4M(PB64)", "katago-ctrl-4.5h-v1"),
            ("pb4m_64_vs_katago_4h5_v16", "PB-BVW@4M(PB64)", "katago-ctrl-4.5h-v16"),
            ("pb4m_64_vs_katago_g6_v1", "PB-BVW@4M(PB64)", "g6-v1"),
            ("pb4m_64_vs_katago_g10a_v1", "PB-BVW@4M(PB64)", "g10a-v1"),
        ):
            if (ch, opp) in kg_map:
                metrics[mk] = float(kg_map[(ch, opp)]["score"])
        _save_json(Path(run.dir) / "details.json", {"train_meta": meta, "pytorch": py_data, "katago": kg_rows})
        tot_s = float(meta.get("wall_seconds", 0.0)) + float(py_data.get("seconds", 0.0)) + kg_sec
        note = (
            f"等 1M: M=1 vs PGRM={metrics.get('pb1m_m1_vs_pgrm1m_m1', 0.0)*100:.1f}%, PB16 vs FE16={metrics.get('pb1m_16_vs_pgrm1m_fe16', 0.0)*100:.1f}%, vs AZ16={metrics.get('pb1m_16_vs_az1m_16', 0.0)*100:.1f}% | "
            f"@4M: M=1 vs b6-v1={metrics.get('pb4m_m1_vs_katago_b6_v1', 0.0)*100:.1f}%, PB64 vs b6-v1={metrics.get('pb4m_64_vs_katago_b6_v1', 0.0)*100:.1f}%, "
            f"vs 4.5h-v1={metrics.get('pb4m_64_vs_katago_4h5_v1', 0.0)*100:.1f}%, vs g6-v1={metrics.get('pb4m_64_vs_katago_g6_v1', 0.0)*100:.1f}% (mismatch={int(metrics['score_mismatches'])})"
        )
        ok_go9 = (metrics.get("pb1m_16_vs_pgrm1m_fe16", 0.0) >= 0.50) and (metrics.get("pb4m_64_vs_katago_4h5_v1", 0.0) >= 0.50)
        run.finish(metrics, seconds=tot_s, cost_basis="RTX 4070 Ti SUPER BF16 训练 + RTX 2080 Ti GTP 实测。", verdict={
            "decision": "pass" if ok_go9 else "fail",
            "note": note,
            "rule": "Level 2 门禁：等 1M 评估不弱于 PGRM-L1(FE16) 且 @4M 突破同机 KataGo 4.5h-v1 (>= 50%)",
        })


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["train", "eval_l1", "eval_go9_pytorch", "eval_go9_katago", "write_records"])
    ap.add_argument("--game", default="gomoku15", choices=["gomoku15", "othello8", "go9"])
    ap.add_argument("--arm", default="pb_bvw", choices=["pb_bvw", "pgrm_l1", "az_fixed", "gumbel_az", "gumbel_az_l1", "pb_gumbel_l1", "pb_gumbel_hl", "pb_gumbel_dag", "pb_gumbel_wdl"])
    ap.add_argument("--arch", default="auto", choices=["auto", "transformer", "hybrid"])
    ap.add_argument("--value-bins", type=int, default=-1)
    ap.add_argument("--fast-vf", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--pass-token-mode", default="auto", choices=["auto", "legacy", "cls"])
    ap.add_argument("--arm-tag", default="")
    ap.add_argument("--use-dag", action="store_true")
    ap.add_argument("--use-ews", action="store_true")
    ap.add_argument("--rgsc-prob", type=float, default=-1.0)
    ap.add_argument("--c-visit", type=float, default=50.0)
    ap.add_argument("--c-scale", type=float, default=1.0)
    ap.add_argument("--root-buf-cap", type=int, default=0)
    ap.add_argument("--value-loss-weight", type=float, default=1.0)
    ap.add_argument("--p-full-search", type=float, default=0.25)
    ap.add_argument("--field-weight", type=float, default=-1.0)
    ap.add_argument("--ownership-mode", default="stones", choices=["stones", "area"])
    ap.add_argument("--enable-aux-heads", action="store_true")
    ap.add_argument("--score-loss-weight", type=float, default=0.0)
    ap.add_argument("--st-value-weight", type=float, default=0.0)
    ap.add_argument("--opp-policy-weight", type=float, default=0.0)
    ap.add_argument("--policy-surprise-weight", type=float, default=0.0)
    ap.add_argument("--cond-mode", default="none", choices=["none", "manual_8bucket", "sc_ada", "sc_clora"])
    ap.add_argument("--cond-start-layer", type=int, default=0)
    ap.add_argument("--cond-norm", action="store_true")
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--n-buckets", type=int, default=8)
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--muon-lr", type=float, default=0.002)
    ap.add_argument("--muon-wd", type=float, default=0.01)
    ap.add_argument("--intra-tree", action="store_true")
    ap.add_argument("--intra-min-visits", type=int, default=1)
    ap.add_argument("--intra-scale-mode", default="root", choices=["root", "prop"])
    ap.add_argument("--field-reduction", default="mean", choices=["mean", "sum"])
    ap.add_argument("--field-balance-mode", default="fixed", choices=["fixed", "grad_norm", "interface_fixed", "rmsnorm_cos"])
    ap.add_argument("--field-grad-target", type=float, default=0.25)
    ap.add_argument("--field-balance-every", type=int, default=16)
    ap.add_argument("--two-fold-replay", action="store_true")
    ap.add_argument("--tau-schedule-evals", type=int, default=0)
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"])
    ap.add_argument("--lr-min-ratio", type=float, default=0.1)
    ap.add_argument("--lr-warmup-rounds", type=int, default=0)
    ap.add_argument("--swa-scale", type=int, default=0)
    ap.add_argument("--swa-every", type=int, default=1)
    ap.add_argument("--swa-start-round", type=int, default=16)
    ap.add_argument("--use-proof-bounds", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--save-dir", type=Path, default=LAB / "pbbvw_artifacts")
    ap.add_argument("--ref-dir", type=Path, default=LAB / "go9_artifacts")
    ap.add_argument("--records", type=Path, default=LAB / "records")
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--evals-per-round", type=int, default=12000)
    ap.add_argument("--train-steps", type=int, default=64)
    ap.add_argument("--node-batch", type=int, default=256)
    ap.add_argument("--td-batch-size", type=int, default=256)
    ap.add_argument("--td-batch-trajs", type=int, default=12)
    ap.add_argument("--n-parallel-sp", type=int, default=48)
    ap.add_argument("--no-d4", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--max-moves", type=int, default=160)
    ap.add_argument("--milestones", default="")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--openings", type=int, default=40)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--challengers", default="PB-BVW@1M(PB16),PB-BVW@4M(M=1),PB-BVW@4M(PB16),PB-BVW@4M(PB64)")
    ap.add_argument("--opponents", default="katago-ctrl-4.5h-v1,katago-ctrl-4.5h-v16,b6-v1,g6-v1")
    ap.add_argument("--out-file", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cpu-threads", type=int, default=4)
    args = ap.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    if args.device == "auto":
        args.device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        args.device_obj = torch.device(args.device)

    if args.mode == "train":
        run_train_arm(args)
    elif args.mode == "eval_l1":
        run_eval_l1(args)
    elif args.mode == "eval_go9_pytorch":
        run_eval_go9_pytorch(args)
    elif args.mode == "eval_go9_katago":
        run_eval_go9_katago(args)
    else:
        run_write_records(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
