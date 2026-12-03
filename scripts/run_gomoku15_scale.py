"""Gomoku 15x15 Freestyle scaling runner: U_dw_ray (b3c320 / b4c384 / b6c512) + Pure 6B + balanced openings."""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from time import perf_counter

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from minimax_flow.external_binaries import engine_binary
import minimax_flow.games  # noqa: F401
from minimax_flow.eval_antibitter import _make_gomoku_openings, _play_paired_rapfi_openings
from minimax_flow.games import GAMES, Gomoku15Game
from minimax_flow.gomoku_external import RapfiGomocupPlayer
from minimax_flow.idea30_kit import (
    Idea30Arena,
    build_idea30_model,
    calibrate_search_wallclock,
    load_idea30_model_with_sha,
    resolve_milestone_swa_count,
    runtime_hardware_info,
    save_json_atomic,
    symmetric_budget_pair,
    wilson_one_sided_lcb,
)
from minimax_flow.pb_bvw import GumbelSearchAgent, PBBVWConfig, experiment_lock, train_gumbel_az
from minimax_flow.run_idea30 import _run_mechanism_probes


GM15_SPECS: dict[str, dict] = {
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
        "lr_warmup_rounds": 8,
        "default_rounds": 256,
        "default_milestones": (2048000, 4096000, 8192000),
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
        "lr_warmup_rounds": 12,
        "default_rounds": 512,
        "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000),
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
        "lr_warmup_rounds": 16,
        "default_rounds": 512,
        "default_milestones": (2048000, 4096000, 8192000, 12288000, 16384000),
    },
}


def save_tag_for(arm: str, *, seed: int) -> str:
    return f"{arm}_r6b_bal_s{int(seed)}"


def load_balanced_train_restarts(path: Path) -> list[tuple[tuple[int, int], list[int]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: list[tuple[tuple[int, int], list[int]]] = []
    for rec in payload["openings"]:
        out.append(((int(rec["me"]), int(rec["opp"])), [int(m) for m in rec["moves"]]))
    if not out:
        raise ValueError(f"Empty balanced training pool: {path}")
    return out


def load_balanced_eval_openings(path: Path) -> tuple[list[tuple[int, int]], list[list[int]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    states: list[tuple[int, int]] = []
    moves_list: list[list[int]] = []
    for rec in payload["openings"]:
        states.append((int(rec["me"]), int(rec["opp"])))
        moves_list.append([int(m) for m in rec["moves"]])
    if not states:
        raise ValueError(f"Empty balanced eval suite: {path}")
    return states, moves_list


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
    swa_scale: int = 64,
    swa_start_round: int = 32,
    fast_move_temp_early: float = 0.5,
    fast_move_temp_end: float = 0.15,
    fast_move_temp_halflife: float = 0.0,
) -> PBBVWConfig:
    return PBBVWConfig(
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
        root_buf_cap=500000,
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


def run_smoke(device: torch.device) -> int:
    game = GAMES["gomoku15"]
    st = game.initial_state()
    tok = torch.from_numpy(game.encode_tokens(st)).unsqueeze(0).to(device)
    msk = torch.from_numpy(game.legal_mask(st)).unsqueeze(0).to(device)
    for arm, spec in GM15_SPECS.items():
        _ = build_gm15_cfg(spec, lr_total_rounds=512, use_grad_checkpoint=(device.type == "cuda"))
        m = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).to(device).eval()
        with torch.no_grad():
            out = m(tok, msk, tau=1.0)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        m2 = build_idea30_model(game, spec, pass_token_mode="legacy", value_bins=3).to(device)
        m2.load_state_dict(torch.load(buf, map_location=device, weights_only=True), strict=True)
        n_params = sum(p.numel() for p in m.parameters())
        assert tuple(m.pos_emb.e_top.weight.shape) == (9, int(spec["d_model"]))
        print(
            f"[gm15_scale:smoke] {arm:14s}: params={n_params:,} v_shape={tuple(out['v'].shape)} "
            f"log_pi_shape={tuple(out['log_pi'].shape)} e_top={tuple(m.pos_emb.e_top.weight.shape)}",
            flush=True,
        )
    return 0


def run_train(args: argparse.Namespace, device: torch.device) -> int:
    spec = GM15_SPECS[args.arm]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_tag = save_tag_for(args.arm, seed=args.seed)
    meta_fp = save_dir / f"gomoku15_{save_tag}_meta.json"
    ckpt_fp = save_dir / f"gomoku15_{save_tag}.pt"
    swa_fp = save_dir / f"gomoku15_{save_tag}_swa.pt"

    rounds = int(args.rounds) if int(args.rounds) > 0 else int(spec["default_rounds"])
    lr_total_rounds = int(args.lr_total_rounds) if int(args.lr_total_rounds) > 0 else 512
    stop_after_round = int(args.stop_after_round)
    target_rounds = min(rounds, stop_after_round) if stop_after_round > 0 else rounds
    milestones = (
        tuple(int(x.strip()) for x in args.milestones.split(",") if x.strip())
        if args.milestones.strip()
        else tuple(int(x) for x in spec["default_milestones"])
    )

    if ckpt_fp.exists() and meta_fp.exists():
        old_meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        if int(old_meta.get("completed_rounds", 0)) >= target_rounds and (
            int(old_meta.get("swa_count", 0)) <= 0 or swa_fp.exists()
        ):
            if int(old_meta.get("edge_dist_k", 5)) != int(spec["edge_dist_k"]):
                raise ValueError(f"Completed meta edge_dist_k mismatch: {old_meta.get('edge_dist_k')} vs {spec['edge_dist_k']}")
            if str(old_meta.get("arm_short")) != str(args.arm):
                raise ValueError(f"Completed meta arm mismatch: {old_meta.get('arm_short')} vs {args.arm}")
            print(f"[gm15_scale:train] skipping completed {args.arm} ({old_meta.get('cum_nn_evals')} evals)", flush=True)
            return 0

    train_openings = load_balanced_train_restarts(Path(args.train_openings_file))
    use_grad_ckpt = (device.type == "cuda") if args.grad_checkpoint == "auto" else (args.grad_checkpoint == "on")
    compile_eval = args.compile_eval != "off"
    compile_eval_mode = "reduce-overhead" if args.compile_eval == "on" else args.compile_eval
    if compile_eval_mode == "off":
        compile_eval_mode = "default"
    compile_train = args.compile_train != "off"
    compile_train_mode = "default" if args.compile_train == "on" else args.compile_train
    if compile_train_mode == "off":
        compile_train_mode = "default"

    cfg = build_gm15_cfg(
        spec,
        lr_total_rounds=lr_total_rounds,
        n_evals_full=int(args.n_evals_full),
        n_evals_fast=1,
        compile_eval=compile_eval,
        compile_eval_mode=compile_eval_mode,
        compile_train=compile_train,
        compile_train_mode=compile_train_mode,
        use_grad_checkpoint=use_grad_ckpt,
        n_parallel_sp=int(args.n_parallel_sp),
    )

    game = GAMES["gomoku15"]
    dev_name, amp_name = runtime_hardware_info(device)
    print(
        f"=== [gm15_scale|{device}|s{args.seed}] Train {args.arm} (arch={spec['arch']}, "
        f"outer={spec['n_outer_override']}x{spec['d_model']}/{spec['d_inner_override']}, ffn={spec['ffn_hidden_override']}, "
        f"edge_k={spec['edge_dist_k']}, cond={spec['cond_mode']}, lr={spec['lr']}, warmup={spec['lr_warmup_rounds']}/{lr_total_rounds}, "
        f"M_full={cfg.n_evals_full}, ext_openings={len(train_openings)}@{args.external_restart_prob}, "
        f"rounds={rounds}, stop_after={stop_after_round}, milestones={milestones}, "
        f"compile_eval={compile_eval}:{compile_eval_mode}, grad_ckpt={use_grad_ckpt}) ===",
        flush=True,
    )

    with experiment_lock(save_dir, f"gomoku15_{save_tag}"):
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
            actor_arm=args.arm,
            milestone_evals=milestones,
            eval_every=int(args.eval_every),
            checkpoint_every=int(args.checkpoint_every),
            resume=True,
            stop_after_round=stop_after_round,
            external_restart_states=train_openings,
            external_restart_prob=float(args.external_restart_prob),
        )
        meta = {
            "game": "gomoku15",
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
            "lr_schedule": "cosine",
            "lr_min_ratio": 0.1,
            "lr_warmup_rounds": int(spec["lr_warmup_rounds"]),
            "lr_total_rounds": lr_total_rounds,
            "planned_rounds": rounds,
            "stop_after_round": stop_after_round,
            "n_evals_full": int(cfg.n_evals_full),
            "n_evals_fast": int(cfg.n_evals_fast),
            "p_full_mode": str(cfg.p_full_mode),
            "intra_tree_min_visits": int(cfg.intra_tree_min_visits),
            "value_target_mode": str(cfg.value_target_mode),
            "fast_move_temp_early": float(cfg.fast_move_temp_early),
            "fast_move_temp_end": float(cfg.fast_move_temp_end),
            "external_restart_file": str(args.train_openings_file),
            "external_restart_count": len(train_openings),
            "external_restart_prob": float(args.external_restart_prob),
            "compile_eval": bool(res.get("compile_eval_active", False)),
            "compile_eval_mode": str(compile_eval_mode),
            "swa_scale": int(cfg.swa_scale),
            "swa_every": int(cfg.swa_every),
            "swa_start_round": int(cfg.swa_start_round),
            "swa_count": int(res.get("swa_count", 0)),
            "base_lrs": res.get("base_lrs"),
            "seed": int(args.seed),
            "device": str(device),
            "device_name": dev_name,
            "amp_dtype": amp_name,
            "completed_rounds": int(res.get("completed_rounds", target_rounds)),
            "last_tau_play": float(res.get("last_tau_play", 0.0)),
            "evals_per_round": int(args.evals_per_round),
            "train_steps": int(args.train_steps),
            "n_parallel_sp": int(cfg.n_parallel_sp),
            "milestones": list(milestones),
            "param_count": int(res["param_count"]),
            "cum_nn_evals": int(res["cum_nn_evals"]),
            "train_rows": int(res["train_rows"]),
            "train_root_rows": int(res.get("train_root_rows", 0)),
            "train_intra_rows": int(res.get("train_intra_rows", 0)),
            "milestone_records": res.get("milestone_records"),
            "ext_restarts": int(res.get("ext_restarts", 0)),
            "total_petaflops": float(res["total_petaflops"]),
            "wall_seconds": float(res["wall_seconds"]),
            "history": res.get("history"),
        }
        save_json_atomic(meta_fp, meta)
        print(
            f"[gm15_scale:train] DONE {args.arm} r={meta['completed_rounds']}/{rounds} "
            f"evals={meta['cum_nn_evals']} ext_restarts={meta['ext_restarts']} PF={meta['total_petaflops']:.4f}",
            flush=True,
        )
    return 0


def _resolve_cand_paths(save_dir: Path, save_tag: str, milestone: int) -> tuple[Path, Path | None, Path]:
    meta_fp = save_dir / f"gomoku15_{save_tag}_meta.json"
    if not meta_fp.exists():
        raise FileNotFoundError(f"Missing meta JSON: {meta_fp}")
    meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    if milestone > 0 and (save_dir / f"gomoku15_{save_tag}_e{milestone}.pt").exists():
        raw_fp = save_dir / f"gomoku15_{save_tag}_e{milestone}.pt"
        swa_fp = save_dir / f"gomoku15_{save_tag}_e{milestone}_swa.pt"
        swa_cnt = resolve_milestone_swa_count(meta, milestone)
    else:
        raw_fp = save_dir / f"gomoku15_{save_tag}.pt"
        swa_fp = save_dir / f"gomoku15_{save_tag}_swa.pt"
        swa_cnt = int(meta.get("swa_count", 0))
    return raw_fp, (swa_fp if (swa_cnt > 0 and swa_fp.exists()) else None), meta_fp


def run_eval(args: argparse.Namespace, device: torch.device) -> int:
    t0 = perf_counter()
    save_dir = Path(args.save_dir)
    save_tag = save_tag_for(args.arm, seed=args.seed)
    raw_fp, swa_fp, meta_fp = _resolve_cand_paths(save_dir, save_tag, int(args.milestone))
    game = GAMES["gomoku15"]
    dev_name, amp_name = runtime_hardware_info(device)

    eval_models: dict[str, tuple] = {}
    probe_models: dict[str, object] = {}
    ckpts_info: dict[str, dict] = {}

    m_raw, meta_cand, sha_raw = load_idea30_model_with_sha(raw_fp, meta_fp, device)
    eval_models["cand_raw"] = (m_raw, None)
    probe_models["cand_raw"] = m_raw
    ckpts_info["cand_raw"] = {"ckpt": str(raw_fp), "sha256": sha_raw, "cum_nn_evals": meta_cand.get("cum_nn_evals")}

    if swa_fp is not None:
        m_swa, _, sha_swa = load_idea30_model_with_sha(swa_fp, meta_fp, device)
        eval_models["cand_swa"] = (m_swa, None)
        probe_models["cand_swa"] = m_swa
        ckpts_info["cand_swa"] = {"ckpt": str(swa_fp), "sha256": sha_swa, "distinct_from_raw": sha_swa != sha_raw}

    ref_fp = Path(args.ref_ckpt)
    ref_meta_fp = Path(args.ref_meta)
    if ref_fp.exists() and ref_meta_fp.exists():
        m_ref, meta_ref, sha_ref = load_idea30_model_with_sha(ref_fp, ref_meta_fp, device)
        eval_models["ref_udwray_8m"] = (m_ref, None)
        probe_models["ref_udwray_8m"] = m_ref
        ckpts_info["ref_udwray_8m"] = {"ckpt": str(ref_fp), "sha256": sha_ref, "cum_nn_evals": meta_ref.get("cum_nn_evals")}

    probes = _run_mechanism_probes(game, probe_models, device)

    op100_bal, op100_bal_moves = load_balanced_eval_openings(Path(args.eval_openings_file))
    op_m64 = op100_bal[: int(args.h2h_m64_openings)]
    op_m256 = op100_bal[: int(args.h2h_m256_openings)]

    wall_cal = calibrate_search_wallclock(
        game, eval_models, device, op_m64, budget=64, arena_batch_size=int(args.arena_batch_size), max_considered_actions=16,
    )
    arena = Idea30Arena(game, eval_models, device, arena_batch_size=int(args.arena_batch_size), log_prefix=f"[gm15_eval:{args.arm}]")
    h2h_summary: dict[str, dict] = {}
    if "ref_udwray_8m" in eval_models:
        cands = [k for k in ("cand_raw", "cand_swa") if k in eval_models]
        for clbl in cands:
            _, rec64, _ = arena.play_cached(clbl, 64, "ref_udwray_8m", 64, op_m64, opening_seed=9101, max_considered_actions=16)
            mc_w, mr_w, ratio = symmetric_budget_pair(
                float(wall_cal[clbl]["ms_per_state"]),
                float(wall_cal["ref_udwray_8m"]["ms_per_state"]),
                64,
            )
            _, rec_iso, _ = arena.play_cached(clbl, mc_w, "ref_udwray_8m", mr_w, op_m64, opening_seed=9101, max_considered_actions=16)
            _, rec256, _ = arena.play_cached(clbl, 256, "ref_udwray_8m", 256, op_m256, opening_seed=9102, max_considered_actions=16)
            h2h_summary[clbl] = {
                "m64": rec64["score_a"],
                "m64_elo": rec64["elo_diff"],
                "iso64": {"cand_m": mc_w, "ref_m": mr_w, "wall_ratio_cal": ratio, "score": rec_iso["score_a"], "elo": rec_iso["elo_diff"]},
                "m256": rec256["score_a"],
                "m256_elo": rec256["elo_diff"],
            }

    rapfi_rows: list[dict] = []
    if args.rapfi_bin and Path(args.rapfi_bin).exists():
        rapfi_bin = Path(args.rapfi_bin)
        nodes_m64 = [int(x) for x in args.rapfi_nodes_m64.split(",") if x.strip()]
        nodes_m256 = [int(x) for x in args.rapfi_nodes_m256.split(",") if x.strip()]
        n_rapfi_pairs = int(args.rapfi_pairs)
        legacy_ops = _make_gomoku_openings(n_rapfi_pairs, seed=2035, plies=2)
        bal_ops = op100_bal_moves[:n_rapfi_pairs]
        suites = [("legacy_2ply", legacy_ops), ("balanced_4ply", bal_ops)]
        eval_w_lbl = "cand_swa" if ("cand_swa" in eval_models and args.rapfi_weights == "auto") else ("cand_swa" if args.rapfi_weights == "swa" and "cand_swa" in eval_models else "cand_raw")
        eval_m = eval_models[eval_w_lbl][0]

        for suite_name, op_moves in suites:
            for our_m, n_list in ((64, nodes_m64), (256, nodes_m256)):
                for r_nodes in n_list:
                    ag = GumbelSearchAgent(
                        game, eval_m, device, budget_evals=int(our_m), max_considered_actions=16,
                        c_visit=50.0, c_scale=1.0, use_proof_bounds=True,
                    )
                    with RapfiGomocupPlayer(binary_path=rapfi_bin, max_node=r_nodes, threads=1, rule=0) as rp:
                        res = _play_paired_rapfi_openings(ag, rp, op_moves)
                    wins_eq = float(res["wins"]) + 0.5 * float(res["draws"])
                    rec = {
                        "suite": suite_name,
                        "weights": eval_w_lbl,
                        "our_evals": int(our_m),
                        "rapfi_max_node": int(r_nodes),
                        "wilson_lcb95": wilson_one_sided_lcb(wins_eq, int(res["games"])),
                        **res,
                    }
                    rapfi_rows.append(rec)
                    print(
                        f"[gm15_rapfi:{args.arm}|{suite_name}] {eval_w_lbl}@M{our_m} vs Rapfi(n={r_nodes}): "
                        f"{rec['score']*100:5.1f}% (W{rec['wins']}-D{rec['draws']}-L{rec['losses']}, "
                        f"Elo {rec['elo_diff']:+.1f}, Black/1st={rec['score_first']*100:5.1f}%, White/2nd={rec['score_second']*100:5.1f}%)",
                        flush=True,
                    )

    out_path = Path(args.out_file) if args.out_file else (save_dir / f"eval_{save_tag}_m{int(args.milestone)}.json")
    payload = {
        "exp": "gomoku15_scale_eval",
        "arm": args.arm,
        "milestone": int(args.milestone),
        "device": str(device),
        "device_name": dev_name,
        "amp_dtype": amp_name,
        "ckpts": ckpts_info,
        "probes": probes,
        "wall_cal": wall_cal,
        "h2h_summary": h2h_summary,
        "arena": arena.results,
        "rapfi_rows": rapfi_rows,
        "seconds": float(perf_counter() - t0),
    }
    save_json_atomic(out_path, payload)
    print(f"[gm15_scale:eval] SAVED {out_path} seconds={payload['seconds']:.2f}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "train", "eval"], required=True)
    ap.add_argument("--arm", choices=sorted(GM15_SPECS), default="GM15_b3c320")
    ap.add_argument("--save-dir", default="/tmp/gm15_scale")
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
    ap.add_argument("--external-restart-prob", type=float, default=0.75)
    ap.add_argument("--train-openings-file", default=str(REPO / "data" / "gomoku15_freestyle_balanced_train_2048.json"))
    ap.add_argument("--eval-openings-file", default=str(REPO / "data" / "gomoku15_freestyle_balanced_eval_100.json"))
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--compile-eval", choices=["on", "off", "default", "reduce-overhead"], default="reduce-overhead")
    ap.add_argument("--compile-train", choices=["on", "off", "default", "reduce-overhead"], default="off")
    ap.add_argument("--milestone", type=int, default=0)
    ap.add_argument("--ref-ckpt", default=str(REPO / "refs" / "gomoku15_idea30_U_dw_ray_r6b_8m_s17.pt"))
    ap.add_argument("--ref-meta", default=str(REPO / "refs" / "gomoku15_idea30_U_dw_ray_r6b_8m_s17_meta.json"))
    ap.add_argument("--arena-batch-size", type=int, default=64)
    ap.add_argument("--h2h-m64-openings", type=int, default=100)
    ap.add_argument("--h2h-m256-openings", type=int, default=50)
    ap.add_argument("--rapfi-bin", default=str(engine_binary("rapfi")))
    ap.add_argument("--rapfi-nodes-m64", default="64,256,1024")
    ap.add_argument("--rapfi-nodes-m256", default="64,256,1024,4096")
    ap.add_argument("--rapfi-pairs", type=int, default=20)
    ap.add_argument("--rapfi-weights", choices=["auto", "raw", "swa"], default="raw")
    ap.add_argument("--out-file", default="")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.mode == "smoke":
        return run_smoke(dev)
    if args.mode == "train":
        return run_train(args, dev)
    return run_eval(args, dev)


if __name__ == "__main__":
    raise SystemExit(main())
