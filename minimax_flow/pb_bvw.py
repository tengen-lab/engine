"""PB-BVW (Proof-Bounded Bidirectional Value-Wave & Full-Tree Refutation Distillation + MM-CES)
powered by native compiled Rust `pgrm_core.PBSearchForest`.
"""
from __future__ import annotations

from collections import deque
import contextlib
import copy
from dataclasses import dataclass, replace
import inspect
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import tempfile
import threading
import time
from time import perf_counter
from typing import Any, Callable
import zlib

from filelock import FileLock
from minimax_flow.device_check import count_inference, observe
from minimax_flow.shard_records import pack_game, game_fingerprint, trim_recent_games
import numpy as np
import torch
import torch.nn.functional as F

from minimax_flow.actor_weights import build_swa_state_dict
from minimax_flow.conservation import Trajectory, TransitionReplayBuffer, batch_iid_td1_loss
from minimax_flow.games import Game
from minimax_flow.model import BoardTransformer, RMSNorm, hl_gauss_loss, wdl_value_loss
from minimax_flow.muon import build_hybrid_muon_adamw, collect_auto_gate_logit_param_ids, split_muon_adamw_params
from minimax_flow.rust_bridge import HAS_RUST, _serialize_forest_roots, _serialize_roots
from minimax_flow.symmetry import maybe_d4_symmetry

try:
    import pgrm_core  # type: ignore
except ImportError:
    pgrm_core = None


_LOOP_ARCHS: tuple[str, ...] = ("u_loop", "u_split_loop", "u_dw_ray_loop", "u_dw_los_loop")
_LOOP_INTRA_DISPATCH_VERSION: int = 2


def select_amp_dtype(device: torch.device, *, allow_fp16: bool = True) -> tuple[torch.dtype | None, bool]:
    """Select optimal hardware AMP precision: (BF16, no scaler) on SM>=8.0; (FP16, GradScaler) on Turing SM==7."""
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        if major == 7 and allow_fp16:
            return torch.float16, True
    return None, False


def _assert_dag_allowed(game: Game, use_dag: bool) -> None:
    gname = getattr(game, "name", "")
    if bool(use_dag) and gname in ("go9", "xiangqi"):
        raise ValueError(f"use_dag=True is disabled for {gname}: Rust DAG key lacks full repetition/chase history")


def estimate_fwd_flops_per_state(model: BoardTransformer, game: Game, *, n_iters: int | None = None) -> float:
    """Measure exact single-state forward FLOPs via FlopCounterMode (analytical fallback if unavailable)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode

        first_p = next(model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        was_training = model.training
        model.eval()
        tok = torch.zeros((1, game.n_cells), dtype=torch.long, device=dev)
        msk = torch.ones((1, game.n_actions), dtype=torch.bool, device=dev)
        try:
            ctx = (
                torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH])
                if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel")
                else contextlib.nullcontext()
            )
            with torch.no_grad(), ctx:
                with FlopCounterMode(display=False) as fcm:
                    if n_iters is not None:
                        model(tok, msk, tau=1.0, n_iters=int(n_iters))
                    else:
                        model(tok, msk, tau=1.0)
                total = int(fcm.get_total_flops())
            if total > 0:
                return float(total)
        finally:
            model.train(was_training)
    except Exception:
        pass

    seq_len = float(game.n_cells + 1)
    d = float(model.d_model)
    depth = float(model.depth)
    non_emb_params = sum(
        p.numel() for n, p in model.named_parameters()
        if "token_emb" not in n and "rel_bias" not in n
    )
    is_loop = (
        getattr(model, "arch", "") in _LOOP_ARCHS
        and hasattr(model, "outer_blocks")
        and len(model.outer_blocks) >= 3
    )
    if is_loop:
        eff_r = max(1, int(getattr(model, "loop_mid_iters", 1) if n_iters is None else n_iters))
        p_b0 = sum(p.numel() for n, p in model.outer_blocks[0].named_parameters() if "rel_bias" not in n)
        p_b1 = sum(p.numel() for n, p in model.outer_blocks[1].named_parameters() if "rel_bias" not in n)
        p_b2 = sum(p.numel() for n, p in model.outer_blocks[2].named_parameters() if "rel_bias" not in n)
        trunk_params = p_b0 + eff_r * p_b1 + p_b2
        raw_trunk = sum(p.numel() for n, p in model.outer_blocks.named_parameters() if "rel_bias" not in n)
        head_params = max(1, non_emb_params - raw_trunk)
        eff_depth = float(2 + eff_r) * (depth / max(1.0, float(getattr(model, "n_outer", 3))))
    elif getattr(model, "weight_tied", False) and hasattr(model, "shared_block"):
        shared_p = sum(p.numel() for n, p in model.shared_block.named_parameters() if "rel_bias" not in n)
        trunk_params = int(depth) * shared_p
        head_params = max(1, non_emb_params - shared_p)
        eff_depth = depth
    else:
        trunk_params = sum(
            p.numel() for n, p in model.named_parameters()
            if (n.startswith("blocks.") or n.startswith("shared_block.") or n.startswith("outer_blocks.")) and "rel_bias" not in n
        )
        head_params = max(1, non_emb_params - trunk_params)
        eff_depth = depth
    return float(2.0 * trunk_params * seq_len + 2.0 * head_params + 4.0 * eff_depth * d * seq_len * seq_len)


@dataclass
class PBBVWConfig:
    arch: str = "transformer"
    d_model: int = 128
    n_heads: int = 4
    depth: int = 6
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    n_evals_full: int = 16
    p_full_search: float = 0.25
    leaves_per_step: int = 4
    reanalyze_frac: float = 0.25
    tau_model: float = 0.05
    tau_exp: float = 0.25
    tau_play_start: float = 0.55
    tau_play_end: float = 0.12
    tau_mmd: float = 0.10
    mmd_alpha: float = 0.05
    eta_mmd: float = 0.25
    beta_work: float = 0.25
    sigma_floor: float = 0.03
    field_weight: float = 0.05
    huber_delta: float = 0.5
    node_batch_size: int = 256
    td_batch_size: int = 256
    td_batch_trajs: int = 12
    n_parallel_sp: int = 48
    node_buf_maxlen: int = 160000
    trans_buf_maxlen: int = 200000
    traj_buf_maxlen: int = 16000
    use_d4: bool = True
    allow_fp16: bool = True
    use_proof_bounds: bool = False
    value_bins: int = 0
    train_fast_value_field: bool = False
    max_considered_actions: int = 16
    use_dag: bool = False
    use_ews_flow: bool = False
    ews_weight: float = 0.05
    rgsc_prob: float = 0.0
    c_visit: float = 50.0
    c_scale: float = 1.0
    root_buf_cap: int = 0
    auto_scale_evals_full: bool = False
    evals_scale_r0_rows: int = 4_000_000
    evals_scale_gamma: float = 0.20
    evals_scale_max: int = 257
    pass_token_mode: str = "legacy"
    value_loss_weight: float = 1.0
    ownership_mode: str = "stones"
    enable_aux_heads: bool = False
    score_bins: int = 21
    score_loss_weight: float = 0.0
    st_value_weight: float = 0.0
    st_value_horizon: float = 8.0
    opp_policy_weight: float = 0.0
    policy_surprise_weight: float = 0.0
    cond_mode: str = "none"
    cond_start_layer: int = 0
    cond_norm: bool = False
    n_experts: int = 4
    lora_rank: int = 8
    n_buckets: int = 8
    optimizer: str = "adamw"
    muon_lr: float = 0.002
    muon_wd: float = 0.01
    intra_tree_policy: bool = False
    intra_tree_min_visits: int = 1
    intra_scale_mode: str = "root"
    field_reduction: str = "mean"
    field_balance_mode: str = "fixed"
    field_grad_target: float = 0.25
    field_balance_every: int = 16
    field_balance_ema: float = 0.90
    two_fold_replay: bool = False
    tau_schedule_evals: int = 0
    lr_schedule: str = "constant"
    lr_min_ratio: float = 0.1
    lr_warmup_rounds: int = 0
    lr_decay_rounds: int = 128
    lr_power_alpha: float = 0.5
    decouple_wd_groups: bool = False
    adam_beta2: float = 0.999
    replay_window_enabled: bool = False
    replay_window_r0: float = 0.40
    replay_window_c: float = 0.0
    replay_window_beta: float = 0.72
    replay_window_min: int = 8192
    max_replay_per_round: float = 0.0
    target_reuse: float = 0.0
    balanced_opening_prob: float = 0.0
    balanced_opening_candidates: int = 8
    balanced_opening_draw_penalty: float = 0.30
    balanced_opening_temp: float = 0.15
    balanced_opening_eps: float = 0.15
    random_opening_prob: float = 0.0
    random_opening_max_plies: int = 0
    random_opening_box_margin: int = 0
    allow_schedule_migration: bool = False
    allow_buf_resize: bool = False
    swa_scale: int = 0
    swa_every: int = 1
    swa_start_round: int = 16
    publish_swa_actor: bool = False
    pos_mode: str = "edge_dist"
    edge_dist_k: int = 5
    loop_mid_iters: int = 1
    loop_train_iters: tuple[int, ...] = ()
    loop_train_schedule: tuple[tuple[int, tuple[int, ...]], ...] = ()
    adaptive_loop_root_iters: int | None = None
    adaptive_loop_leaf_iters: int | None = None
    d_inner_override: int | None = None
    n_outer_override: int | None = None
    ffn_hidden_override: int | None = None
    use_grad_checkpoint: bool = False
    lr_total_rounds: int = 0
    stem_mode: str = "none"
    compile_eval: bool = False
    compile_eval_mode: str = "default"
    gate_lr_mult: float = 10.0
    gate_weight_decay: float = 0.0
    gate_min_floor: float = 0.0
    compile_train: bool = False
    compile_train_mode: str = "default"
    promote_voluntary_end_fast: bool = False
    n_evals_fast: int = 1
    fast_search_add_gumbel: bool = False
    fast_move_temp_early: float = 0.0
    fast_move_temp_end: float = 0.0
    fast_move_temp_halflife: float = 0.0
    p_full_mode: str = "uniform"
    unc_p_min: float = 0.05
    unc_p_max: float = 0.85
    unc_beta: float = 1.5
    unc_w_entropy: float = 1.0
    unc_w_v_var: float = 1.0
    unc_w_td_jump: float = 1.5
    value_target_mode: str = "mix50"
    value_td_lambda: float = 0.8


def continual_milestones_crossed(
    prev_evals: int,
    cur_evals: int,
    *,
    base: int = 1_024_000,
) -> list[int]:
    """Return continual self-play milestones crossed in ``(prev_evals, cur_evals]``."""
    b = int(base)
    if b <= 0:
        raise ValueError(f"base must be positive, got {base}")
    lo = max(0, int(prev_evals))
    hi = int(cur_evals)
    if hi <= lo:
        return []
    crossed: list[int] = []
    m = b
    while m <= hi:
        if m > lo:
            crossed.append(m)
        m *= 2
    m100 = 100 * b
    if lo < m100 <= hi and m100 not in crossed:
        crossed.append(m100)
    crossed.sort()
    return crossed


CONTINUAL_MILESTONES: tuple[int, ...] = tuple(
    continual_milestones_crossed(0, 33_554_432_000)
)
CONTINUAL_DEFAULT_ROUNDS = 1_000_000

_CONTINUAL_OPENING_PRESETS: dict[str, dict[str, Any]] = {
    "xiangqi": {
        "balanced_opening_prob": 0.35,
        "random_opening_prob": 0.15,
        "random_opening_max_plies": 2,
        "random_opening_box_margin": 0,
        "rgsc_prob": 0.15,
        "default_buf_cap": 0,
    },
    "gomoku15_multirule": {
        "balanced_opening_prob": 0.60,
        "random_opening_prob": 0.0,
        "random_opening_max_plies": 4,
        "random_opening_box_margin": 3,
        "rgsc_prob": 0.15,
        "default_buf_cap": 0,
    },
}


def apply_continual_selfplay_preset(
    cfg: PBBVWConfig,
    game_name: str,
    *,
    lr_decay_rounds: int = 256,
    root_buf_cap: int = 0,
    allow_schedule_migration: bool = False,
    auto_scale_evals_full: bool = False,
    swa_scale: int | None = None,
    publish_swa_actor: bool = False,
) -> PBBVWConfig:
    """Configure `cfg` for open-ended continual self-play without fixed round horizons."""
    op = _CONTINUAL_OPENING_PRESETS.get(
        str(game_name),
        {
            "balanced_opening_prob": 0.35,
            "random_opening_prob": 0.15,
            "random_opening_max_plies": 2,
            "random_opening_box_margin": 0,
            "rgsc_prob": 0.15,
            "default_buf_cap": 0,
        },
    )
    cfg.lr_schedule = "inv_sqrt"
    cfg.lr_power_alpha = 0.30
    cfg.lr_decay_rounds = int(lr_decay_rounds)
    cfg.lr_min_ratio = 0.20
    cfg.weight_decay = 0.01
    cfg.decouple_wd_groups = True
    cfg.adam_beta2 = 0.99
    cfg.swa_scale = 128 if swa_scale is None else int(swa_scale)
    cfg.publish_swa_actor = bool(publish_swa_actor)
    cfg.replay_window_enabled = True
    cfg.replay_window_r0 = 0.40
    cfg.replay_window_c = 0.0
    cfg.replay_window_beta = 0.72
    cfg.replay_window_min = 8192
    cfg.max_replay_per_round = 8.0
    cfg.policy_surprise_weight = 0.0
    cfg.root_buf_cap = int(root_buf_cap) if int(root_buf_cap) > 0 else int(op["default_buf_cap"])
    cfg.allow_buf_resize = True
    cfg.allow_schedule_migration = bool(allow_schedule_migration)
    cfg.auto_scale_evals_full = bool(auto_scale_evals_full)
    cfg.tau_play_start = 0.25
    cfg.tau_play_end = 0.25
    cfg.tau_schedule_evals = 0
    cfg.fast_move_temp_early = 0.0
    cfg.fast_move_temp_end = 0.0
    cfg.fast_move_temp_halflife = 0.0
    cfg.balanced_opening_prob = float(op["balanced_opening_prob"])
    cfg.balanced_opening_candidates = 8
    cfg.balanced_opening_draw_penalty = 0.30
    cfg.balanced_opening_temp = 0.15
    cfg.balanced_opening_eps = 0.15
    cfg.random_opening_prob = float(op["random_opening_prob"])
    cfg.random_opening_max_plies = int(op["random_opening_max_plies"])
    cfg.random_opening_box_margin = int(op["random_opening_box_margin"])
    cfg.rgsc_prob = float(op["rgsc_prob"])
    return cfg


_GUMBEL_SH_GRID_K16: tuple[int, ...] = (17, 32, 49, 65, 97, 129, 193, 257)


def compute_continual_evals_full(cfg: PBBVWConfig, total_rows: int) -> int:
    """Return configured `n_evals_full`, or snap opt-in continual scaling onto the exact SH grid."""
    base = max(1, int(cfg.n_evals_full))
    if not cfg.auto_scale_evals_full:
        return base
    cap = max(base, int(cfg.evals_scale_max))
    r0 = max(1, int(cfg.evals_scale_r0_rows))
    raw = float(base) * ((1.0 + max(0, int(total_rows)) / float(r0)) ** float(cfg.evals_scale_gamma))
    target = min(float(cap), raw)
    if int(cfg.max_considered_actions) == 16 and 16 <= base <= _GUMBEL_SH_GRID_K16[-1]:
        candidates = sorted(g for g in _GUMBEL_SH_GRID_K16 if g <= cap)
        grid_le = [g for g in candidates if g <= target + 1e-9]
        return max(grid_le) if grid_le else base
    step = 8 if base >= 16 else 1
    scaled = int(step * math.floor(target / step))
    return min(cap, max(base, scaled))


class NodeReplayBuffer:
    """Compact fixed-capacity prioritized replay buffer for harvested PB search nodes."""

    def __init__(self, maxlen: int, n_cells: int, n_actions: int) -> None:
        self.maxlen = int(maxlen)
        self.tokens = np.empty((maxlen, n_cells), dtype=np.uint8)
        self.masks = np.empty((maxlen, n_actions), dtype=bool)
        self.v_tgt = np.empty((maxlen,), dtype=np.float32)
        self.pi_tgt = np.empty((maxlen, n_actions), dtype=np.float32)
        self.surprise = np.empty((maxlen,), dtype=np.float32)
        self.work_tgt = np.empty((maxlen,), dtype=np.float32)
        self.priority = np.empty((maxlen,), dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def add_harvested(
        self,
        k: int,
        tok_bytes: bytes,
        msk_bytes: bytes,
        v_bytes: bytes,
        pi_bytes: bytes,
        surp_bytes: bytes,
        wrk_bytes: bytes,
        prio_bytes: bytes,
        _is_root_bytes: bytes | None = None,
    ) -> None:
        if k <= 0:
            return
        n_cells = self.tokens.shape[1]
        n_acts = self.masks.shape[1]
        tok = np.frombuffer(tok_bytes, dtype=np.uint8).reshape(k, n_cells)
        msk = np.frombuffer(msk_bytes, dtype=np.uint8).reshape(k, n_acts).astype(bool)
        vt = np.frombuffer(v_bytes, dtype=np.float32)
        pit = np.frombuffer(pi_bytes, dtype=np.float32).reshape(k, n_acts)
        sp = np.frombuffer(surp_bytes, dtype=np.float32)
        wt = np.frombuffer(wrk_bytes, dtype=np.float32)
        pr = np.frombuffer(prio_bytes, dtype=np.float32)

        if k >= self.maxlen:
            sl = slice(k - self.maxlen, k)
            self.tokens[:] = tok[sl]
            self.masks[:] = msk[sl]
            self.v_tgt[:] = vt[sl]
            self.pi_tgt[:] = pit[sl]
            self.surprise[:] = sp[sl]
            self.work_tgt[:] = wt[sl]
            self.priority[:] = pr[sl]
            self.size = self.maxlen
            self.cursor = 0
            return

        first = min(k, self.maxlen - self.cursor)
        end1 = self.cursor + first
        self.tokens[self.cursor:end1] = tok[:first]
        self.masks[self.cursor:end1] = msk[:first]
        self.v_tgt[self.cursor:end1] = vt[:first]
        self.pi_tgt[self.cursor:end1] = pit[:first]
        self.surprise[self.cursor:end1] = sp[:first]
        self.work_tgt[self.cursor:end1] = wt[:first]
        self.priority[self.cursor:end1] = pr[:first]

        rem = k - first
        if rem > 0:
            self.tokens[:rem] = tok[first:]
            self.masks[:rem] = msk[first:]
            self.v_tgt[:rem] = vt[first:]
            self.pi_tgt[:rem] = pit[first:]
            self.surprise[:rem] = sp[first:]
            self.work_tgt[:rem] = wt[first:]
            self.priority[:rem] = pr[first:]
        self.cursor = (self.cursor + k) % self.maxlen
        self.size = min(self.maxlen, self.size + k)

    def sample(self, batch_size: int, rng: np.random.Generator, d4=None) -> dict[str, np.ndarray]:
        n = min(batch_size, self.size)
        # Tempered prioritization: 70% priority-weighted + 30% uniform diversity
        p_raw = np.maximum(self.priority[:self.size].astype(np.float64), 1e-8)
        p_sum = float(np.sum(p_raw))
        p_prob = (p_raw / p_sum) if p_sum > 0.0 else None
        n_prio = int(round(0.70 * n)) if p_prob is not None else 0
        n_unif = n - n_prio
        idx_p = rng.choice(self.size, size=n_prio, p=p_prob) if n_prio > 0 else np.empty(0, dtype=np.int64)
        idx_u = rng.integers(0, self.size, size=n_unif) if n_unif > 0 else np.empty(0, dtype=np.int64)
        idxs = np.concatenate([idx_p, idx_u]) if n_unif > 0 else idx_p
        tok = self.tokens[idxs].astype(np.int64)
        msk = self.masks[idxs]
        pit = self.pi_tgt[idxs]
        if d4 is not None:
            tr = d4.transform_batch(rng, tokens=tok, masks=msk, pi=pit)
            tok = tr["tokens"]
            msk = tr["masks"]
            pit = tr["pi"]
        return {
            "tokens": tok,
            "masks": msk,
            "v_tgt": self.v_tgt[idxs],
            "pi_tgt": pit,
            "surprise": self.surprise[idxs],
            "work_tgt": self.work_tgt[idxs],
        }


def _safe_unit_dir(x: torch.Tensor) -> torch.Tensor:
    """Return FP32 L2 unit vector with zero denominator epsilon; zeros when norm == 0."""
    xf = x.detach().float()
    norm = torch.linalg.vector_norm(xf)
    nonzero = norm > 0.0
    safe_norm = torch.where(nonzero, norm, norm.new_ones(()))
    return torch.where(nonzero, xf / safe_norm, torch.zeros_like(xf))


def _unilateral_proj_upper_bound(
    p_cells: torch.Tensor,
    f_cells: torch.Tensor,
    r_full: torch.Tensor,
    rho: float | torch.Tensor,
    *,
    r_norm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-eps unilateral projection of cell aux grad onto main cell grad scaled to <= rho * ||r_full||_2."""
    if r_norm is None:
        r_norm = torch.linalg.vector_norm(r_full.detach().float())
    s = _safe_unit_dir(p_cells)
    u = _safe_unit_dir(f_cells)
    cos_pf = (s * u).sum()
    proj = u - torch.clamp(cos_pf, max=0.0) * s
    rho_t = (
        rho
        if isinstance(rho, torch.Tensor)
        else torch.full((), float(rho), device=r_norm.device, dtype=torch.float32)
    )
    e_cells = (rho_t * r_norm) * proj
    e_norm = torch.linalg.vector_norm(e_cells)
    nonzero_r = r_norm > 0.0
    safe_r = torch.where(nonzero_r, r_norm, r_norm.new_ones(()))
    ratio = torch.where(nonzero_r, e_norm / safe_r, r_norm.new_zeros(()))
    return e_cells, cos_pf, ratio


@torch.no_grad()
def _compute_field_cells_grad(
    field_logits: torch.Tensor,
    fld_targets: torch.Tensor,
    field_weight: torch.Tensor,
) -> torch.Tensor:
    """Analytical FP32 gradient d(mean_CE)/d(H_cells) from linear field_head residual."""
    b, c, n_cls = field_logits.shape
    probs = torch.softmax(field_logits.detach().float(), dim=-1)
    target_oh = F.one_hot(fld_targets.long(), num_classes=n_cls).float()
    dlogits = (probs - target_oh) / float(max(1, b * c))
    w = field_weight.detach().float()
    return torch.matmul(dlogits, w)


def _private_field_forward_and_grad(
    h_cells: torch.Tensor,
    fld_targets: torch.Tensor,
    field_head: torch.nn.Linear,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run private detached field_head CE and analytical d(mean_CE)/d(H_cells) in strict FP32 outside autocast."""
    h_cells_det = h_cells.detach().float()
    with torch.amp.autocast(device_type=h_cells_det.device.type, enabled=False):
        fh_w = field_head.weight.float()
        fh_b = field_head.bias.float() if field_head.bias is not None else None
        fld_logits_priv = F.linear(h_cells_det, fh_w, fh_b)
        ce_f_priv = F.cross_entropy(
            fld_logits_priv.reshape(-1, 3), fld_targets.reshape(-1), reduction="none",
        ).reshape(h_cells_det.shape[0], -1)
        fld_loss_priv = ce_f_priv.mean()
        f_cells = _compute_field_cells_grad(fld_logits_priv, fld_targets, fh_w)
    return fld_loss_priv, f_cells


def _build_sub_half_weights_np(sub_half_arr: np.ndarray, fold_split: int) -> np.ndarray | None:
    """Precompute FP32 half-difference weights (+1/n_a, -1/n_b per fold) on CPU, or None when degenerate."""
    bsz = int(sub_half_arr.shape[0])
    if not (0 < fold_split < bsz):
        return None
    sh = np.asarray(sub_half_arr, dtype=bool)
    m1a = sh[:fold_split]
    m2a = sh[fold_split:]
    n1a = int(np.count_nonzero(m1a))
    n1b = fold_split - n1a
    n2a = int(np.count_nonzero(m2a))
    n2b = (bsz - fold_split) - n2a
    if n1a <= 0 or n1b <= 0 or n2a <= 0 or n2b <= 0:
        return None
    w = np.empty((bsz,), dtype=np.float32)
    w[:fold_split] = np.where(m1a, np.float32(1.0 / n1a), np.float32(-1.0 / n1b))
    w[fold_split:] = np.where(m2a, np.float32(1.0 / n2a), np.float32(-1.0 / n2b))
    return w


def _unpack_interface_hook_state(
    vals: list[float],
    *,
    balance_mode: str,
    metrics_out: dict[str, float],
    pending_ema_out: dict[str, float] | None,
    pending_fold_dirs_out: dict[str, torch.Tensor] | None,
    cand_u_a1: torch.Tensor | None,
    cand_u_a2: torch.Tensor | None,
) -> None:
    """Populate interface hook metrics, pending EMA values, and pending fold directions from a packed float list."""
    (
        finite_v,
        cc_valid_v,
        rho_v,
        cc_v,
        rn_v,
        nc_v,
        rn_valid_v,
        hd_v,
        nc_hd_v,
        hd_valid_v,
        cos_pf_v,
        ratio_v,
    ) = vals
    if finite_v <= 0.5:
        metrics_out["finite"] = 0.0
        metrics_out["cross_cos_valid"] = 0.0
        metrics_out["rho_null_valid"] = 0.0
        metrics_out["rho_null_halfdiff_valid"] = 0.0
        return
    metrics_out["finite"] = 1.0
    metrics_out["cross_cos_valid"] = 1.0 if cc_valid_v > 0.5 else 0.0
    metrics_out["rho"] = float(rho_v)
    metrics_out["cross_cos"] = float(cc_v)
    metrics_out["rho_null"] = float(rn_v)
    metrics_out["null_cos"] = float(nc_v)
    metrics_out["rho_null_valid"] = 1.0 if rn_valid_v > 0.5 else 0.0
    metrics_out["rho_null_halfdiff"] = float(hd_v)
    metrics_out["null_cos_halfdiff"] = float(nc_hd_v)
    metrics_out["rho_null_halfdiff_valid"] = 1.0 if hd_valid_v > 0.5 else 0.0
    metrics_out["cos_pf"] = float(cos_pf_v)
    metrics_out["ratio"] = float(ratio_v)
    if pending_fold_dirs_out is not None and cc_valid_v > 0.5 and cand_u_a1 is not None and cand_u_a2 is not None:
        pending_fold_dirs_out["u_a1"] = cand_u_a1.clone()
        pending_fold_dirs_out["u_a2"] = cand_u_a2.clone()
    if pending_ema_out is not None and balance_mode == "rmsnorm_cos_ema":
        if cc_valid_v > 0.5:
            pending_ema_out["cos"] = float(cc_v)
        if rn_valid_v > 0.5:
            pending_ema_out["null_cos"] = float(nc_v)
        if hd_valid_v > 0.5:
            pending_ema_out["null_cos_hd"] = float(nc_hd_v)


def _make_interface_grad_hook(
    *,
    f_cells: torch.Tensor,
    h_z_det: torch.Tensor | None,
    fold_split: int,
    folds_disjoint: bool,
    balance_mode: str,
    fixed_rho: float,
    metrics_out: dict[str, float],
    sub_half: np.ndarray | torch.Tensor | None = None,
    sub_half_w: torch.Tensor | None = None,
    ema_state: dict[str, float] | None = None,
    ema_beta: float = 0.90,
    persistent_ok: bool = False,
    pending_ema_out: dict[str, float] | None = None,
    prev_fold_dirs: dict[str, torch.Tensor] | None = None,
    pending_fold_dirs_out: dict[str, torch.Tensor] | None = None,
    deferred_out: dict[str, Any] | None = None,
    prev_fold_dirs_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ema_state_bufs: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    fold_mask_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """Build backward hook on H performing symmetric 2-fold RMSNorm gain cosine gating, cross-batch null calibration, and unilateral cell projection."""
    eff_sub_half_w = sub_half_w
    eff_sub_half_valid_t: torch.Tensor | None = None
    if fold_mask_bufs is None and eff_sub_half_w is None and sub_half is not None:
        if isinstance(sub_half, np.ndarray):
            w_np = _build_sub_half_weights_np(sub_half, fold_split)
            if w_np is not None:
                eff_sub_half_w = torch.from_numpy(w_np).to(device=f_cells.device)
        elif isinstance(sub_half, torch.Tensor):
            if sub_half.device.type == "cpu":
                w_np = _build_sub_half_weights_np(sub_half.detach().numpy(), fold_split)
                if w_np is not None:
                    eff_sub_half_w = torch.from_numpy(w_np).to(device=f_cells.device)
            elif 0 < fold_split < int(sub_half.shape[0]):
                sh_b = sub_half.to(device=f_cells.device, dtype=torch.bool)
                m1a = sh_b[:fold_split]
                m2a = sh_b[fold_split:]
                n1a = m1a.sum().to(torch.float32)
                n1b = (~m1a).sum().to(torch.float32)
                n2a = m2a.sum().to(torch.float32)
                n2b = (~m2a).sum().to(torch.float32)
                eff_sub_half_valid_t = (n1a > 0) & (n1b > 0) & (n2a > 0) & (n2b > 0)
                w1 = torch.where(m1a, 1.0 / n1a.clamp(min=1.0), -1.0 / n1b.clamp(min=1.0))
                w2 = torch.where(m2a, 1.0 / n2a.clamp(min=1.0), -1.0 / n2b.clamp(min=1.0))
                eff_sub_half_w = torch.cat((w1, w2), dim=0)

    def _iface_hook(r_grad: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            r_fp32 = r_grad.detach().float()
            dev = r_fp32.device
            zero = r_fp32.new_zeros(())
            r_norm = torch.linalg.vector_norm(r_fp32)
            r_finite = torch.isfinite(r_norm)

            bsz_h = int(r_fp32.shape[0])
            cross_cos_t = zero
            cross_cos_valid_t = r_fp32.new_zeros((), dtype=torch.bool)
            null_cos_t = zero
            rho_null_t = zero
            rho_null_valid_t = r_fp32.new_zeros((), dtype=torch.bool)
            null_cos_hd_t = zero
            rho_null_hd_t = zero
            rho_null_hd_valid_t = r_fp32.new_zeros((), dtype=torch.bool)
            cand_u_a1: torch.Tensor | None = None
            cand_u_a2: torch.Tensor | None = None

            if fold_mask_bufs is not None and h_z_det is not None:
                m1_buf, folds_ok_t, shw_ok_t = fold_mask_bufs
                g_per = (h_z_det * r_fp32).sum(dim=1)
                a_per = (h_z_det[:, 1:, :] * f_cells).sum(dim=1)
                g1 = torch.where(m1_buf, g_per, zero).sum(dim=0)
                g2 = torch.where(m1_buf, zero, g_per).sum(dim=0)
                a1 = torch.where(m1_buf, a_per, zero).sum(dim=0)
                a2 = torch.where(m1_buf, zero, a_per).sum(dim=0)
                u_g1 = _safe_unit_dir(g1)
                u_g2 = _safe_unit_dir(g2)
                u_a1 = _safe_unit_dir(a1)
                u_a2 = _safe_unit_dir(a2)
                c12 = (u_g1 * u_a2).sum()
                c21 = (u_g2 * u_a1).sum()
                cross_cos_cand = 0.5 * (c12 + c21)
                cross_cos_valid_t = folds_ok_t & r_finite & torch.isfinite(cross_cos_cand)
                cross_cos_t = torch.where(cross_cos_valid_t, cross_cos_cand, zero)
                cand_u_a1 = u_a1.detach()
                cand_u_a2 = u_a2.detach()

                if prev_fold_dirs_bufs is not None:
                    pa1, pa2, has_prev_t = prev_fold_dirs_bufs
                    cb12 = (u_g1 * pa2).sum()
                    cb21 = (u_g2 * pa1).sum()
                    cb_cand = 0.5 * (cb12 + cb21)
                    rho_null_valid_t = cross_cos_valid_t & has_prev_t & torch.isfinite(cb_cand)
                    null_cos_t = torch.where(rho_null_valid_t, cb_cand, zero)
                    rho_null_t = torch.where(rho_null_valid_t, torch.clamp(cb_cand, min=0.0), zero)

                if eff_sub_half_w is not None and int(eff_sub_half_w.shape[0]) == bsz_h:
                    w_sh = eff_sub_half_w.to(device=dev, dtype=torch.float32)[:, None]
                    wg_per = w_sh * g_per
                    wa_per = w_sh * a_per
                    dg1 = torch.where(m1_buf, wg_per, zero).sum(dim=0)
                    dg2 = torch.where(m1_buf, zero, wg_per).sum(dim=0)
                    da1 = torch.where(m1_buf, wa_per, zero).sum(dim=0)
                    da2 = torch.where(m1_buf, zero, wa_per).sum(dim=0)
                    nc12 = (_safe_unit_dir(dg1) * _safe_unit_dir(da2)).sum()
                    nc21 = (_safe_unit_dir(dg2) * _safe_unit_dir(da1)).sum()
                    nc_cand = 0.5 * (nc12 + nc21)
                    rho_null_hd_valid_t = folds_ok_t & shw_ok_t & r_finite & torch.isfinite(nc_cand)
                    null_cos_hd_t = torch.where(rho_null_hd_valid_t, nc_cand, zero)
                    rho_null_hd_t = torch.where(rho_null_hd_valid_t, torch.clamp(nc_cand, min=0.0), zero)
            elif folds_disjoint and h_z_det is not None and 0 < fold_split < bsz_h:
                g_per = (h_z_det * r_fp32).sum(dim=1)
                a_per = (h_z_det[:, 1:, :] * f_cells).sum(dim=1)
                g1 = g_per[:fold_split].sum(dim=0)
                g2 = g_per[fold_split:].sum(dim=0)
                a1 = a_per[:fold_split].sum(dim=0)
                a2 = a_per[fold_split:].sum(dim=0)
                u_g1 = _safe_unit_dir(g1)
                u_g2 = _safe_unit_dir(g2)
                u_a1 = _safe_unit_dir(a1)
                u_a2 = _safe_unit_dir(a2)
                c12 = (u_g1 * u_a2).sum()
                c21 = (u_g2 * u_a1).sum()
                cross_cos_cand = 0.5 * (c12 + c21)
                cross_cos_valid_t = r_finite & torch.isfinite(cross_cos_cand)
                cross_cos_t = torch.where(cross_cos_valid_t, cross_cos_cand, zero)
                cand_u_a1 = u_a1.detach()
                cand_u_a2 = u_a2.detach()

                if prev_fold_dirs_bufs is not None:
                    pa1, pa2, has_prev_t = prev_fold_dirs_bufs
                    cb12 = (u_g1 * pa2).sum()
                    cb21 = (u_g2 * pa1).sum()
                    cb_cand = 0.5 * (cb12 + cb21)
                    rho_null_valid_t = cross_cos_valid_t & has_prev_t & torch.isfinite(cb_cand)
                    null_cos_t = torch.where(rho_null_valid_t, cb_cand, zero)
                    rho_null_t = torch.where(rho_null_valid_t, torch.clamp(cb_cand, min=0.0), zero)
                elif prev_fold_dirs is not None and "u_a1" in prev_fold_dirs and "u_a2" in prev_fold_dirs:
                    pa1 = prev_fold_dirs["u_a1"].to(device=dev, dtype=torch.float32)
                    pa2 = prev_fold_dirs["u_a2"].to(device=dev, dtype=torch.float32)
                    cb12 = (u_g1 * pa2).sum()
                    cb21 = (u_g2 * pa1).sum()
                    cb_cand = 0.5 * (cb12 + cb21)
                    rho_null_valid_t = cross_cos_valid_t & torch.isfinite(cb_cand)
                    null_cos_t = torch.where(rho_null_valid_t, cb_cand, zero)
                    rho_null_t = torch.where(rho_null_valid_t, torch.clamp(cb_cand, min=0.0), zero)

                if eff_sub_half_w is not None and int(eff_sub_half_w.shape[0]) == bsz_h:
                    w_sh = eff_sub_half_w.to(device=dev, dtype=torch.float32)
                    w1 = w_sh[:fold_split, None]
                    w2 = w_sh[fold_split:, None]
                    dg1 = (w1 * g_per[:fold_split]).sum(dim=0)
                    dg2 = (w2 * g_per[fold_split:]).sum(dim=0)
                    da1 = (w1 * a_per[:fold_split]).sum(dim=0)
                    da2 = (w2 * a_per[fold_split:]).sum(dim=0)
                    nc12 = (_safe_unit_dir(dg1) * _safe_unit_dir(da2)).sum()
                    nc21 = (_safe_unit_dir(dg2) * _safe_unit_dir(da1)).sum()
                    nc_cand = 0.5 * (nc12 + nc21)
                    hd_ok = r_finite & torch.isfinite(nc_cand)
                    if eff_sub_half_valid_t is not None:
                        hd_ok = hd_ok & eff_sub_half_valid_t.to(device=dev)
                    rho_null_hd_valid_t = hd_ok
                    null_cos_hd_t = torch.where(rho_null_hd_valid_t, nc_cand, zero)
                    rho_null_hd_t = torch.where(rho_null_hd_valid_t, torch.clamp(nc_cand, min=0.0), zero)

            if balance_mode == "rmsnorm_cos":
                rho_t = torch.where(cross_cos_valid_t, torch.clamp(cross_cos_t, min=0.0), zero)
            elif balance_mode == "rmsnorm_cos_ema":
                beta = min(0.999, max(0.0, float(ema_beta)))

                def _ema_step(key: str, cur_t: torch.Tensor, valid_t: torch.Tensor) -> torch.Tensor:
                    if ema_state_bufs is not None:
                        prev_t, has_prev_t = ema_state_bufs[key]
                        fallback_t = torch.where(has_prev_t, prev_t, zero)
                    elif ema_state is not None and key in ema_state:
                        prev_t = torch.full((), float(ema_state[key]), device=dev, dtype=torch.float32)
                        fallback_t = prev_t
                    else:
                        prev_t = zero
                        fallback_t = zero
                    return torch.where(valid_t, beta * prev_t + (1.0 - beta) * cur_t, fallback_t)

                cross_cos_t = _ema_step("cos", cross_cos_t, cross_cos_valid_t)
                rho_t = torch.clamp(cross_cos_t, min=0.0)
                null_cos_t = _ema_step("null_cos", null_cos_t, rho_null_valid_t)
                rho_null_t = torch.clamp(null_cos_t, min=0.0)
                null_cos_hd_t = _ema_step("null_cos_hd", null_cos_hd_t, rho_null_hd_valid_t)
                rho_null_hd_t = torch.clamp(null_cos_hd_t, min=0.0)
            else:
                rho_t = torch.full((), max(0.0, float(fixed_rho)), device=dev, dtype=torch.float32)

            e_cells, cos_pf_t, ratio_t = _unilateral_proj_upper_bound(
                r_fp32[:, 1:, :], f_cells, r_fp32, rho_t, r_norm=r_norm,
            )
            step_finite_t = (
                r_finite
                & torch.isfinite(rho_t)
                & torch.isfinite(cos_pf_t)
                & torch.isfinite(ratio_t)
                & torch.isfinite(e_cells).all()
            )
            e_padded = F.pad(
                torch.where(step_finite_t, e_cells, torch.zeros_like(e_cells)).to(r_grad.dtype),
                (0, 0, 1, 0),
            )
            out_grad = torch.where(step_finite_t, r_grad + e_padded, r_grad)

            packed_hook = torch.stack((
                step_finite_t.to(torch.float32),
                (step_finite_t & cross_cos_valid_t).to(torch.float32),
                torch.where(step_finite_t, rho_t, zero),
                torch.where(step_finite_t, cross_cos_t, zero),
                torch.where(step_finite_t, rho_null_t, zero),
                torch.where(step_finite_t, null_cos_t, zero),
                (step_finite_t & rho_null_valid_t).to(torch.float32),
                torch.where(step_finite_t, rho_null_hd_t, zero),
                torch.where(step_finite_t, null_cos_hd_t, zero),
                (step_finite_t & rho_null_hd_valid_t).to(torch.float32),
                torch.where(step_finite_t, cos_pf_t, zero),
                torch.where(step_finite_t, ratio_t, zero),
            ))
            if deferred_out is not None:
                deferred_out["packed_hook"] = packed_hook
                deferred_out["cand_u_a1"] = cand_u_a1
                deferred_out["cand_u_a2"] = cand_u_a2
            else:
                _unpack_interface_hook_state(
                    packed_hook.cpu().tolist(),
                    balance_mode=balance_mode,
                    metrics_out=metrics_out,
                    pending_ema_out=pending_ema_out,
                    pending_fold_dirs_out=pending_fold_dirs_out,
                    cand_u_a1=cand_u_a1,
                    cand_u_a2=cand_u_a2,
                )
            return out_grad

    return _iface_hook


_DEFAULT_MAKE_INTERFACE_GRAD_HOOK = _make_interface_grad_hook


def _forward_model(
    model: BoardTransformer,
    tok: torch.Tensor,
    msk: torch.Tensor,
    *,
    tau: float,
    amp_dtype: torch.dtype | None,
    return_interface: bool = False,
    n_iters: int | None = None,
) -> dict[str, torch.Tensor]:
    count_inference(tok.shape[0])
    kw: dict = {"tau": tau}
    if return_interface:
        kw["return_interface"] = True
    if n_iters is not None:
        kw["n_iters"] = int(n_iters)
    if amp_dtype in (torch.float16, torch.bfloat16):
        with torch.amp.autocast(device_type=tok.device.type, dtype=amp_dtype):
            return model(tok, msk, **kw)
    return model(tok, msk, **kw)


def rescale_policy_outputs_for_tau(
    out: dict[str, torch.Tensor],
    legal_mask: torch.Tensor,
    tau: float,
) -> dict[str, torch.Tensor]:
    """Recompute temperature-dependent policy outputs from compiled `tau=1.0` `u` logits."""
    tau_f = float(tau)
    if tau_f == 1.0:
        return out
    u_masked = out["u"]
    lse = tau_f * torch.logsumexp(u_masked / tau_f, dim=-1)
    adv = (u_masked - lse.unsqueeze(-1)).masked_fill(~legal_mask, -1e9)
    q_vals = (out["v"].unsqueeze(-1) + adv).masked_fill(~legal_mask, -1e9)
    log_pi = (adv / tau_f).masked_fill(~legal_mask, -1e9)
    pi = torch.softmax(u_masked / tau_f, dim=-1)
    return {**out, "A": adv, "Q": q_vals, "log_pi": log_pi, "pi": pi}


def _bump_dynamo_recompile_limit(min_limit: int = 128) -> None:
    """Raise `torch._dynamo.config.recompile_limit` & `accumulated_recompile_limit` when compiling eval buckets."""
    try:
        dyn = getattr(torch, "_dynamo", None)
        cfg_d = getattr(dyn, "config", None) if dyn is not None else None
        if cfg_d is not None:
            for choices, limit in ((("recompile_limit","cache_size_limit"),min_limit),
                                   (("accumulated_recompile_limit","accumulated_cache_size_limit"),max(512,min_limit*4))):
                for key in choices:
                    if hasattr(cfg_d,key):
                        if getattr(cfg_d,key) < limit:
                            setattr(cfg_d,key,limit)
                        break
    except Exception:
        pass


def _sync_adamw_fused_after_load(optimizer: torch.optim.Optimizer) -> None:
    """Re-align AdamW `fused` flag, GradScaler support, and `step` tensor device after `load_state_dict`."""
    if not isinstance(optimizer, torch.optim.AdamW):
        return
    all_params = [p for pg in optimizer.param_groups for p in pg.get("params", ())]
    can_fuse = bool(
        all_params
        and all(
            p.is_cuda and p.is_floating_point() and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
            for p in all_params
        )
        and not (
            hasattr(torch.utils, "_python_dispatch")
            and torch.utils._python_dispatch._len_torch_dispatch_stack() > 0
        )
    )
    raw_default = optimizer.defaults.get("fused")
    target_fused = bool(raw_default) and can_fuse
    eff_fused: bool | None = True if target_fused else (False if raw_default is False else None)
    optimizer.defaults["fused"] = eff_fused
    optimizer._step_supports_amp_scaling = target_fused
    for pg in optimizer.param_groups:
        pg["fused"] = eff_fused
        step_on_dev = target_fused or bool(pg.get("capturable", False))
        for p in pg.get("params", ()):
            st = optimizer.state.get(p)
            if isinstance(st, dict) and "step" in st:
                step_v = st["step"]
                step_dev = p.device if step_on_dev else torch.device("cpu")
                st["step"] = (
                    step_v.to(device=step_dev, dtype=torch.float32)
                    if isinstance(step_v, torch.Tensor)
                    else torch.tensor(float(step_v), dtype=torch.float32, device=step_dev)
                )


def _build_adamw_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    gate_lr_mult: float = 10.0,
    gate_weight_decay: float = 0.0,
    decouple_wd_groups: bool = False,
    adam_beta2: float = 0.999,
) -> torch.optim.AdamW:
    """Build AdamW optimizer, optionally decoupling trunk 2D weight decay from norms/heads/embeddings and auto-gates."""
    if float(gate_weight_decay) < 0.0:
        raise ValueError(f"gate_weight_decay must be >= 0.0, got {gate_weight_decay!r}")
    beta2 = float(adam_beta2)
    if not math.isfinite(beta2) or beta2 <= 0.0 or beta2 >= 1.0:
        raise ValueError(f"adam_beta2 must be finite in (0.0, 1.0), got {adam_beta2!r}")
    betas = (0.9, beta2)
    def _fused_adamw_kwargs(params: list[torch.nn.Parameter]) -> dict[str, bool]:
        if (
            params
            and all(
                p.is_cuda and p.is_floating_point() and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
                for p in params
            )
            and not (hasattr(torch.utils, "_python_dispatch") and torch.utils._python_dispatch._len_torch_dispatch_stack() > 0)
        ):
            return {"fused": True}
        return {}

    gate_ids = collect_auto_gate_logit_param_ids(model)
    if not decouple_wd_groups:
        if not gate_ids:
            trainable = [p for p in model.parameters() if p.requires_grad]
            return torch.optim.AdamW(
                trainable, lr=float(lr), weight_decay=float(weight_decay), betas=betas, **_fused_adamw_kwargs(trainable)
            )
        normal_params: list[torch.nn.Parameter] = []
        gate_params: list[torch.nn.Parameter] = []
        seen: set[int] = set()
        for p in model.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if pid in gate_ids:
                gate_params.append(p)
            else:
                normal_params.append(p)
        groups: list[dict] = []
        if normal_params:
            groups.append({
                "params": normal_params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "group_name": "adamw",
            })
        if gate_params:
            groups.append({
                "params": gate_params,
                "lr": float(lr) * float(gate_lr_mult),
                "weight_decay": float(gate_weight_decay),
                "group_name": "auto_gate_logits",
            })
        return torch.optim.AdamW(
            groups,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
            **_fused_adamw_kwargs([*normal_params, *gate_params]),
        )

    trunk_cand, other_cand, _, _ = split_muon_adamw_params(model)
    trunk_decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    gate_params = []
    for p in trunk_cand:
        if id(p) in gate_ids:
            gate_params.append(p)
        else:
            trunk_decay_params.append(p)
    for p in other_cand:
        if id(p) in gate_ids:
            gate_params.append(p)
        else:
            no_decay_params.append(p)
    groups = []
    if trunk_decay_params:
        groups.append({
            "params": trunk_decay_params,
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "group_name": "trunk_decay",
        })
    if no_decay_params:
        groups.append({
            "params": no_decay_params,
            "lr": float(lr),
            "weight_decay": 0.0,
            "group_name": "no_decay",
        })
    if gate_params:
        groups.append({
            "params": gate_params,
            "lr": float(lr) * float(gate_lr_mult),
            "weight_decay": float(gate_weight_decay),
            "group_name": "auto_gate_logits",
        })
    return torch.optim.AdamW(
        groups,
        lr=float(lr),
        weight_decay=0.0,
        betas=betas,
        **_fused_adamw_kwargs([*trunk_decay_params, *no_decay_params, *gate_params]),
    )


class CompiledEvalWrapper:
    """Compiled self-play inference wrapper sharing live parameter tensors of `raw_model`."""

    _BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

    def __init__(self, raw_model: BoardTransformer, *, mode: str = "default") -> None:
        if mode not in ("default", "reduce-overhead", "max-autotune"):
            raise ValueError(f"Unsupported compile_eval_mode={mode!r}")
        _bump_dynamo_recompile_limit(128)
        self._raw = raw_model
        self.mode = str(mode)
        self._use_buckets = self.mode in ("reduce-overhead", "max-autotune")
        self._compiled_map: dict[int | None, object] = {}
        self._raw_fns: list[Any] = []
        self.bucket_calls: dict[tuple[int | None, int], int] = {}
        self.eager_fallback_calls: int = 0
        self._compiled = self._get_compiled(None)

    def close(self) -> None:
        """Drop compiled callables and reset their Dynamo code entries."""
        reset_code = getattr(getattr(torch, "_dynamo", None), "reset_code", None)
        if callable(reset_code):
            for fn in self._raw_fns:
                reset_code(fn.__code__)
        self._raw_fns.clear()
        self._compiled_map.clear()
        self._compiled = None

    def telemetry_summary(self) -> dict:
        return {
            "mode": self.mode,
            "compiled_depths": [k for k in self._compiled_map.keys()],
            "bucket_calls": {f"{d}:{b}": int(c) for (d, b), c in self.bucket_calls.items()},
            "eager_fallback_calls": int(self.eager_fallback_calls),
        }

    def _get_compiled(self, n_iters: int | None):
        key = None if n_iters is None else int(n_iters)
        cached = self._compiled_map.get(key)
        if cached is not None:
            return cached

        def _eval_fwd(tok: torch.Tensor, msk: torch.Tensor) -> dict[str, torch.Tensor]:
            if key is None:
                return self._raw(tok, msk, tau=1.0)
            return self._raw(tok, msk, tau=1.0, n_iters=key)

        compiled = torch.compile(
            _eval_fwd,
            mode=self.mode,
            dynamic=(self.mode == "default"),
        )
        self._raw_fns.append(_eval_fwd)
        self._compiled_map[key] = compiled
        return compiled

    @property
    def training(self) -> bool:
        return bool(self._raw.training)

    def eval(self) -> CompiledEvalWrapper:
        self._raw.eval()
        return self

    def train(self, mode: bool = True) -> CompiledEvalWrapper:
        self._raw.train(mode)
        return self

    def __getattr__(self, name: str):
        return getattr(self._raw, name)

    def __call__(
        self,
        tok: torch.Tensor,
        msk: torch.Tensor,
        *,
        tau: float = 0.05,
        return_interface: bool = False,
        n_iters: int | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        if return_interface or return_aux or self._raw.training or int(tok.shape[0]) == 0:
            self.eager_fallback_calls += 1
            kw: dict = {"tau": tau}
            if return_interface:
                kw["return_interface"] = True
            if return_aux:
                kw["return_aux"] = True
            if n_iters is not None:
                kw["n_iters"] = int(n_iters)
            return self._raw(tok, msk, **kw)

        bsz = int(tok.shape[0])
        tau_f = float(tau)
        key_d = None if n_iters is None else int(n_iters)
        comp_fn = self._get_compiled(n_iters)
        if self._use_buckets:
            b_pad = next((b for b in self._BUCKETS if b >= bsz), None)
            if b_pad is None:
                self.eager_fallback_calls += 1
                kw_f: dict = {"tau": tau_f}
                if n_iters is not None:
                    kw_f["n_iters"] = int(n_iters)
                return self._raw(tok, msk, **kw_f)
            if b_pad > bsz:
                pad_n = b_pad - bsz
                tok_in = torch.cat([tok, tok[:1].expand(pad_n, -1)], dim=0)
                msk_in = torch.cat([msk, msk[:1].expand(pad_n, -1)], dim=0)
            else:
                tok_in, msk_in = tok, msk
            self.bucket_calls[(key_d, int(b_pad))] = self.bucket_calls.get((key_d, int(b_pad)), 0) + 1
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            out_raw = comp_fn(tok_in, msk_in)
            out = {
                k: (
                    v[:bsz].clone()
                    if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == b_pad
                    else v
                )
                for k, v in out_raw.items()
            }
        else:
            self.bucket_calls[(key_d, int(bsz))] = self.bucket_calls.get((key_d, int(bsz)), 0) + 1
            out = comp_fn(tok, msk)
        return rescale_policy_outputs_for_tau(out, msk, tau_f)


@torch.no_grad()
def pb_search_batch(
    game: Game,
    roots: list,
    model: BoardTransformer,
    device: torch.device,
    *,
    n_evals_per_root: int = 16,
    leaves_per_step: int = 4,
    tau_model: float = 0.05,
    tau_exp: float = 0.25,
    tau_out: float = 0.05,
    sigma_floor: float = 0.03,
    beta_work: float = 0.25,
    tau_mmd: float = 0.10,
    mmd_alpha: float = 0.05,
    eta_mmd: float = 0.25,
    harvest: bool = True,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[int], list[np.ndarray], list[float], list[int], tuple | None, int]:
    """Run Rust `PBSearchForest` over a batch of non-terminal root states."""
    if not HAS_RUST or pgrm_core is None:
        raise RuntimeError("PBSearchForest requires compiled pgrm_core Rust extension")
    if not roots:
        return [], [], [], [], None, 0
    if amp_dtype is None:
        amp_dtype, _ = select_amp_dtype(device)

    was_training = model.training
    model.eval()
    try:
        n_trees = len(roots)
        n_cells = game.n_cells
        n_acts = game.n_actions
        max_moves = int(getattr(game, "max_moves", n_cells))
        komi = float(getattr(game, "komi", 7.0))

        tok_t = torch.from_numpy(np.stack([game.encode_tokens(s) for s in roots], axis=0)).to(device)
        msk_t = torch.from_numpy(np.stack([game.legal_mask(s) for s in roots], axis=0)).to(device)
        out = _forward_model(model, tok_t, msk_t, tau=tau_model, amp_dtype=amp_dtype)

        q_key = "Q_hard" if "Q_hard" in out else "Q"
        q_b = np.ascontiguousarray(out[q_key].float().cpu().numpy(), dtype=np.float32).tobytes()
        v_b = np.ascontiguousarray(out["v"].float().cpu().numpy(), dtype=np.float32).tobytes()
        s_b = np.ascontiguousarray(out["sigma"].float().cpu().numpy(), dtype=np.float32).tobytes()
        if "log_work" in out:
            w_arr = out["log_work"].float().cpu().numpy()
        else:
            w_arr = np.full(n_trees, 0.5, dtype=np.float32)
        w_b = np.ascontiguousarray(w_arr, dtype=np.float32).tobytes()

        go9_roots, g15_boards, o8_pairs, xq_roots = _serialize_forest_roots(game, roots)
        forest = pgrm_core.PBSearchForest(
            game.name, go9_roots, g15_boards, o8_pairs,
            q_b, v_b, s_b, w_b,
            max_moves=max_moves, komi=komi,
            n_evals_per_root=n_evals_per_root, leaves_per_step=leaves_per_step,
            tau_model=tau_model, tau_exp=tau_exp, sigma_floor=sigma_floor, beta_work=beta_work,
            xiangqi_states=xq_roots,
        )

        while True:
            nxt = forest.next_pending_batch()
            if nxt is None:
                break
            n_p, p_tok_b, p_msk_b = nxt
            p_tok = torch.from_numpy(np.frombuffer(p_tok_b, dtype=np.uint8).reshape(n_p, n_cells).astype(np.int64)).to(device)
            p_msk = torch.from_numpy(np.frombuffer(p_msk_b, dtype=np.uint8).reshape(n_p, n_acts).astype(bool)).to(device)
            p_out = _forward_model(model, p_tok, p_msk, tau=tau_model, amp_dtype=amp_dtype)
            pq_b = np.ascontiguousarray(p_out[q_key].float().cpu().numpy(), dtype=np.float32).tobytes()
            pv_b = np.ascontiguousarray(p_out["v"].float().cpu().numpy(), dtype=np.float32).tobytes()
            ps_b = np.ascontiguousarray(p_out["sigma"].float().cpu().numpy(), dtype=np.float32).tobytes()
            if "log_work" in p_out:
                pw_arr = p_out["log_work"].float().cpu().numpy()
            else:
                pw_arr = np.full(n_p, 0.5, dtype=np.float32)
            pw_b = np.ascontiguousarray(pw_arr, dtype=np.float32).tobytes()
            forest.apply_evals(pq_b, pv_b, ps_b, pw_b)

        best_acts, pi_bytes, fs, proven, total_evals = forest.finish(tau_out=tau_out)
        pi_arr = np.frombuffer(pi_bytes, dtype=np.float64).reshape(n_trees, n_acts).copy()
        harvested = forest.harvest_training_targets(tau_mmd=tau_mmd, mmd_alpha=mmd_alpha, eta_mmd=eta_mmd) if harvest else None
        return list(best_acts), [pi_arr[i] for i in range(n_trees)], list(fs), list(proven), harvested, int(total_evals)
    finally:
        model.train(was_training)


class PBSearchAgent:
    """Drop-in arena agent using exact Score-Bounded Rust `PBSearchForest`."""

    def __init__(
        self,
        game: Game,
        model: BoardTransformer,
        device: torch.device,
        *,
        budget_evals: int = 16,
        leaves_per_step: int = 4,
        tau: float = 0.025,
        beta_work: float = 0.25,
    ) -> None:
        self.game = game
        self.model = model
        self.device = device
        self.budget_evals = int(budget_evals)
        self.leaves_per_step = int(leaves_per_step)
        self.tau = float(tau)
        self.beta_work = float(beta_work)
        self.amp_dtype, _ = select_amp_dtype(device)
        self._cache: dict = {}

    @torch.no_grad()
    def select_action(self, state) -> int:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        acts = self.game.legal_actions(state)
        if len(acts) == 1:
            act = int(acts[0])
            self._cache[state] = act
            return act
        was_training = self.model.training
        self.model.eval()
        try:
            if self.budget_evals <= 1:
                tok = torch.from_numpy(self.game.encode_tokens(state)).unsqueeze(0).to(self.device)
                msk = torch.from_numpy(self.game.legal_mask(state)).unsqueeze(0).to(self.device)
                out = _forward_model(self.model, tok, msk, tau=self.tau, amp_dtype=self.amp_dtype)
                q_key = "Q_hard" if "Q_hard" in out else "Q"
                act = int(out[q_key].argmax(dim=-1).item())
            else:
                best_acts, _, _, _, _, _ = pb_search_batch(
                    self.game, [state], self.model, self.device,
                    n_evals_per_root=self.budget_evals, leaves_per_step=self.leaves_per_step,
                    tau_model=self.tau, tau_out=self.tau, beta_work=self.beta_work,
                    harvest=False, amp_dtype=self.amp_dtype,
                )
                act = int(best_acts[0])
        finally:
            self.model.train(was_training)
        self._cache[state] = act
        return act


def _sample_prob(probs: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    legal = np.flatnonzero(probs > 0)
    if len(legal) == 0:
        raise ValueError("no positive legal action probabilities")
    if len(legal) == 1 or temp <= 1e-4:
        return int(legal[np.argmax(probs[legal])])
    p = np.power(probs[legal], 1.0 / temp)
    p = p / np.sum(p)
    return int(rng.choice(legal, p=p))


def _sample_backward_wave_roots(
    game: Game,
    traj_buf: deque[Trajectory],
    n_roots: int,
    wave_frac: float,
    rng: np.random.Generator,
) -> list:
    """Sample non-terminal states from recent trajectories biased toward the backward wave horizon."""
    roots = []
    if len(traj_buf) == 0:
        return roots
    # Pick ~4 states per sampled trajectory so replay overhead is tiny
    n_trajs_needed = max(1, (n_roots + 3) // 4)
    lo_pool = max(0, len(traj_buf) - 2000)
    for _ in range(n_trajs_needed):
        if len(roots) >= n_roots:
            break
        idx = int(rng.integers(lo_pool, len(traj_buf)))
        tr = traj_buf[idx]
        length = len(tr.actions)
        if length <= 1:
            continue
        win_len = max(1, int(math.ceil(wave_frac * length)))
        t_min = max(0, length - win_len)
        take = min(4, length - t_min, n_roots - len(roots))
        ts = sorted(set(rng.integers(t_min, length, size=take).tolist()))
        max_t = ts[-1]
        s = game.initial_state()
        for t in range(max_t + 1):
            if t in ts and game.terminal_value(s) is None:
                roots.append(s)
            s = game.step(s, int(tr.actions[t]))
    return roots[:n_roots]


def _compute_lr_multiplier(
    round_idx: int,
    total_rounds: int,
    *,
    schedule: str = "constant",
    min_ratio: float = 0.1,
    warmup_rounds: int = 0,
    decay_rounds: int = 128,
    power_alpha: float = 0.5,
) -> float:
    """Compute per-round LR multiplier for constant, cosine, or horizon-free inv_sqrt power-law decay."""
    if schedule not in ("constant", "cosine", "inv_sqrt"):
        raise ValueError(f"Unsupported lr_schedule: {schedule!r}")
    mr = float(min_ratio)
    if not math.isfinite(mr) or mr < 0.0 or mr > 1.0:
        raise ValueError(f"lr_min_ratio must be finite in [0.0, 1.0], got {min_ratio!r}")
    wu = int(warmup_rounds)
    if wu < 0:
        raise ValueError(f"lr_warmup_rounds must be >= 0, got {warmup_rounds!r}")
    if schedule == "inv_sqrt":
        dr = int(decay_rounds)
        if dr < 1:
            raise ValueError(f"lr_decay_rounds must be >= 1 for inv_sqrt, got {decay_rounds!r}")
        alpha = float(power_alpha)
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
            raise ValueError(f"lr_power_alpha must be finite in (0.0, 1.0], got {power_alpha!r}")
        r = max(0, int(round_idx))
        if wu > 0 and r < wu:
            return float(r + 1) / float(wu + 1)
        prog = float(r - wu) / float(dr)
        raw = (1.0 + prog) ** (-alpha)
        return float(max(mr, raw))
    if schedule == "constant" or int(total_rounds) <= 1:
        return 1.0
    tot = int(total_rounds)
    r = max(0, min(int(round_idx), tot - 1))
    eff_warmup = min(wu, tot - 1)
    if eff_warmup > 0 and r < eff_warmup:
        return float(r + 1) / float(eff_warmup + 1)
    decay_total = max(1, (tot - 1) - eff_warmup)
    prog = min(1.0, max(0.0, float(r - eff_warmup) / float(decay_total)))
    return float(mr + 0.5 * (1.0 - mr) * (1.0 + math.cos(math.pi * prog)))


def experiment_lock(save_dir: Path, prefix: str) -> FileLock:
    family = re.sub(r"(?:_(?:e[0-9]+|swa|resume))+$", "", prefix)
    return FileLock(save_dir / f".{family}.lock.tmp", timeout=0)


def _check_artifact_names(save_dir: Path, prefix: str) -> None:
    parent = re.sub(r"_(?:e[0-9]+(?:_swa)?|swa|resume)$", "", prefix)
    if parent != prefix:
        parent_exists = any((save_dir / f"{parent}{suffix}").exists()
                            for suffix in (".pt", "_meta.json", "_resume.pt", ".arm"))
        owner_known = any((save_dir / f"{prefix}{suffix}").exists()
                          for suffix in (".arm", "_meta.json", "_resume.pt"))
        if parent_exists or ((save_dir / f"{prefix}.pt").exists() and not owner_known):
            raise ValueError(f"Artifact name conflict between {prefix!r} and {parent!r}; use a separate output directory")
    sibling = re.compile(rf"{re.escape(prefix)}_(?:e[0-9]+(?:_swa)?|swa|resume)(?:_meta[.]json|_resume[.]pt|[.]arm)")
    for path in save_dir.glob(f"{prefix}_*"):
        if sibling.fullmatch(path.name):
            raise ValueError(f"Artifact name conflict with existing experiment {path.name}; use a separate output directory")


def begin_artifact_update(save_dir: Path, prefix: str) -> None:
    _check_artifact_names(save_dir, prefix)
    save_dir.mkdir(parents=True, exist_ok=True)
    # A tag like _e1200 also names a snapshot. Its ownership must survive an
    # interruption between writing the weights and publishing completion metadata.
    if re.search(r"_(?:e[0-9]+|swa|resume)$", prefix):
        (save_dir / f"{prefix}.arm").touch()
    (save_dir / f"{prefix}_meta.json").unlink(missing_ok=True)


def _atomic_torch_save(path: Path, obj) -> None:
    """Atomically write a PyTorch artifact via a unique same-dir .pt.tmp staging file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".pt.tmp",
    )
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _save_state_dict(path: Path, state_dict: dict) -> None:
    """Atomically write a PyTorch state_dict via a unique .pt.tmp staging file."""
    _atomic_torch_save(path, state_dict)


def _save_ckpt(path: Path, model: BoardTransformer) -> None:
    _save_state_dict(path, model.state_dict())


def should_reset_swa_on_scale_change(old_scale: int, new_scale: int, swa_count: int) -> bool:
    """Return True when changing SWA window requires discarding the accumulated buffer.

    Shrinking `swa_scale` below the buffer's effective averaging window `min(swa_count, old_scale)`
    would otherwise carry long-window lag for ~3*new_scale rounds (e.g., 72 rounds for 128 -> 24).
    When `swa_count <= new_scale`, the buffer is already an exact equal-weight average since warmup
    and needs no redundant reset. Disabling SWA (`new_scale <= 0`) always clears the buffer.
    """
    new_s = int(new_scale)
    if new_s <= 0:
        return True
    old_s = int(old_scale)
    cnt = max(0, int(swa_count))
    return old_s > 0 and min(cnt, old_s) > new_s


def _build_swa_state_dict(model: BoardTransformer, swa_params: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Build CPU state_dict with FP32 SWA weights while preserving non-parameter buffers."""
    return build_swa_state_dict(model, swa_params)


def _save_resume_ckpt(path: Path, payload: dict) -> None:
    """Atomically write full resumable training state via a unique .pt.tmp staging file."""
    _atomic_torch_save(path, payload)


def train_pbbvw(
    game: Game,
    cfg: PBBVWConfig,
    *,
    seed: int,
    rounds: int,
    evals_per_round: int,
    train_steps_per_round: int,
    device: torch.device,
    save_dir: Path | None = None,
    arm_name: str = "pb_bvw",
    milestone_evals: tuple[int, ...] = (),
    eval_every: int = 4,
) -> dict:
    """Train PB-BVW (Rust Score-Bounded Minimax + Full-Tree Distillation + Backward-Wave Reanalyze + L1 Field)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    amp_dtype, use_scaler = select_amp_dtype(device, allow_fp16=cfg.allow_fp16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    d4 = maybe_d4_symmetry(game) if cfg.use_d4 else None

    bt_kwargs: dict = dict(
        d_model=cfg.d_model, n_heads=cfg.n_heads, depth=cfg.depth,
        enable_work_head=True, arch=cfg.arch,
        cond_mode=cfg.cond_mode, n_experts=cfg.n_experts, lora_rank=cfg.lora_rank, n_buckets=cfg.n_buckets,
        rule_cond_modes=int(getattr(game, "rule_cond_modes", 0)),
    )
    if str(cfg.arch).startswith(("u_", "h_")):
        bt_kwargs["pos_mode"] = cfg.pos_mode
        bt_kwargs["edge_dist_k"] = int(cfg.edge_dist_k)
        bt_kwargs["loop_mid_iters"] = cfg.loop_mid_iters
    model = BoardTransformer(game, **bt_kwargs).to(device)
    target_model = copy.deepcopy(model).to(device)
    target_model.eval()
    target_model.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    node_buf = NodeReplayBuffer(cfg.node_buf_maxlen, game.n_cells, game.n_actions)
    trans_buf = TransitionReplayBuffer(cfg.trans_buf_maxlen, game.n_cells, game.n_actions)
    traj_buf: deque[Trajectory] = deque(maxlen=cfg.traj_buf_maxlen)

    sp_slots = [
        {"state": game.initial_state(), "tokens": [], "masks": [], "actions": []}
        for _ in range(cfg.n_parallel_sp)
    ]

    fwd_flops = estimate_fwd_flops_per_state(model, game, n_iters=cfg.loop_mid_iters if cfg.arch in _LOOP_ARCHS else None)
    cum_evals = 0
    online_train_rows = 0
    target_fwd_rows = 0
    wall_start = perf_counter()
    history: list[dict] = []
    saved_milestones: set[int] = set()
    latest_loss = 0.0
    latest_proven_frac = 0.0

    if save_dir is not None:
        begin_artifact_update(save_dir, f"{game.name}_{arm_name}")

    for r in range(rounds):
        frac = r / max(1, rounds - 1)
        if math.isclose(float(cfg.tau_play_start), float(cfg.tau_play_end), rel_tol=1e-9, abs_tol=1e-12):
            tau_play = float(cfg.tau_play_start)
        else:
            tau_play = cfg.tau_play_start * ((cfg.tau_play_end / cfg.tau_play_start) ** frac)
        wave_frac = min(1.0, 0.18 + 0.82 * (r / max(1, int(0.60 * rounds))))

        # 1. Allocate exact round budget between mixed self-play and backward-wave Reanalyze
        re_budget = int(round(evals_per_round * cfg.reanalyze_frac)) if len(traj_buf) >= 8 else 0
        sp_budget = evals_per_round - re_budget

        round_evals = 0
        proven_roots = 0
        total_full_roots = 0

        # 2. Mixed Playout-Cap Self-Play (all full-search internal nodes harvested into node_buf)
        model.eval()
        while round_evals < sp_budget:
            rem = sp_budget - round_evals
            batch_slots = sp_slots[:min(len(sp_slots), rem)]
            cur_states = [sl["state"] for sl in batch_slots]
            full_flags = rng.random(len(batch_slots)) < (cfg.p_full_search if rem >= cfg.n_evals_full else 0.0)
            full_idxs = [i for i, fl in enumerate(full_flags) if fl]
            fast_idxs = [i for i, fl in enumerate(full_flags) if not fl]

            chosen_acts = [0] * len(batch_slots)
            tok_map: dict[int, np.ndarray] = {}
            msk_map: dict[int, np.ndarray] = {}

            if full_idxs and (round_evals + len(full_idxs) * cfg.n_evals_full <= sp_budget + cfg.n_evals_full * 2):
                f_states = [cur_states[i] for i in full_idxs]
                _, f_pis, _, f_proven, harvested, ev_used = pb_search_batch(
                    game, f_states, model, device,
                    n_evals_per_root=cfg.n_evals_full, leaves_per_step=cfg.leaves_per_step,
                    tau_model=cfg.tau_model, tau_exp=cfg.tau_exp, tau_out=tau_play,
                    sigma_floor=cfg.sigma_floor, beta_work=cfg.beta_work,
                    tau_mmd=cfg.tau_mmd, mmd_alpha=cfg.mmd_alpha, eta_mmd=cfg.eta_mmd,
                    harvest=True, amp_dtype=amp_dtype,
                )
                round_evals += ev_used
                proven_roots += sum(int(x) for x in f_proven)
                total_full_roots += len(f_proven)
                if harvested is not None and harvested[0] > 0:
                    node_buf.add_harvested(*harvested)
                for row_k, i in enumerate(full_idxs):
                    # Sample once (tau_out=tau_play already scaled f_pis; avoid double temperature)
                    chosen_acts[i] = _sample_prob(f_pis[row_k], 1.0, rng)
                    tok_map[i] = game.encode_tokens(cur_states[i])
                    msk_map[i] = game.legal_mask(cur_states[i])
            else:
                fast_idxs = list(range(len(batch_slots)))

            if fast_idxs:
                f_toks = np.stack([game.encode_tokens(cur_states[i]) for i in fast_idxs], axis=0)
                f_msks = np.stack([game.legal_mask(cur_states[i]) for i in fast_idxs], axis=0)
                fast_net_tau = 1.0 if float(tau_play) <= 1e-4 else float(tau_play)
                msk_dev = torch.from_numpy(f_msks).to(device)
                with torch.no_grad():
                    out_fast = _forward_model(
                        model, torch.from_numpy(f_toks).to(device), msk_dev,
                        tau=fast_net_tau, amp_dtype=amp_dtype,
                    )
                    sampled, _, _ = _sample_fast_moves_from_out(
                        out_fast,
                        msk_dev,
                        [batch_slots[i] for i in fast_idxs],
                        game,
                        use_fast_temp=False,
                        temp_early=0.0,
                        temp_end=0.0,
                        temp_halflife=1.0,
                        track_draw_raw=False,
                        states=[cur_states[i] for i in fast_idxs],
                        legal_masks_np=f_msks,
                        tau_play=tau_play,
                        use_proof_bounds=bool(cfg.use_proof_bounds),
                    )
                round_evals += len(fast_idxs)
                for row_k, i in enumerate(fast_idxs):
                    chosen_acts[i] = int(sampled[row_k])
                    tok_map[i] = f_toks[row_k]
                    msk_map[i] = f_msks[row_k]

            for i, sl in enumerate(batch_slots):
                act = chosen_acts[i]
                sl["tokens"].append(tok_map[i])
                sl["masks"].append(msk_map[i])
                sl["actions"].append(act)
                nxt = game.step(cur_states[i], act)
                term = game.terminal_value(nxt)
                if term is not None:
                    term_tok = game.terminal_field_tokens(nxt)
                    tr = Trajectory(
                        tokens=np.stack(sl["tokens"], axis=0),
                        legal_masks=np.stack(sl["masks"], axis=0),
                        actions=np.array(sl["actions"], dtype=np.int64),
                        terminal_val=float(term),
                        terminal_tokens_even=term_tok,
                        terminal_tokens_odd=game.flip_tokens(term_tok),
                    )
                    traj_buf.append(tr)
                    trans_buf.add_trajectory(tr)
                    sp_slots[i] = {"state": game.initial_state(), "tokens": [], "masks": [], "actions": []}
                else:
                    sl["state"] = nxt

        # 3. Chunked Backward-Wave Reanalyze Pass (bounded VRAM & 100% counted into cum_nn_evals)
        re_evals = 0
        if re_budget >= cfg.n_evals_full and len(traj_buf) >= 8:
            n_re_roots = max(4, re_budget // cfg.n_evals_full)
            re_roots = _sample_backward_wave_roots(game, traj_buf, n_re_roots, wave_frac, rng)
            chunk_sz = 128
            for c_start in range(0, len(re_roots), chunk_sz):
                chunk = re_roots[c_start:c_start + chunk_sz]
                _, _, _, re_proven, re_harvested, ch_evals = pb_search_batch(
                    game, chunk, model, device,
                    n_evals_per_root=cfg.n_evals_full, leaves_per_step=cfg.leaves_per_step,
                    tau_model=cfg.tau_model, tau_exp=cfg.tau_exp, tau_out=cfg.tau_mmd,
                    sigma_floor=cfg.sigma_floor, beta_work=cfg.beta_work,
                    tau_mmd=cfg.tau_mmd, mmd_alpha=cfg.mmd_alpha, eta_mmd=cfg.eta_mmd,
                    harvest=True, amp_dtype=amp_dtype,
                )
                re_evals += ch_evals
                proven_roots += sum(int(x) for x in re_proven)
                total_full_roots += len(re_proven)
                if re_harvested is not None and re_harvested[0] > 0:
                    node_buf.add_harvested(*re_harvested)

        cum_evals += round_evals + re_evals
        if total_full_roots > 0:
            latest_proven_frac = float(proven_roots / total_full_roots)

        # 4. Joint Gradient Updates (Priority Harvested PB Nodes + Cross-Game IID TD1 & L1 Field with D4)
        model.train()
        losses = []
        for _ in range(train_steps_per_round):
            if node_buf.size < 16 and trans_buf.size < 16:
                continue
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)

            if node_buf.size >= 16:
                nb = node_buf.sample(cfg.node_batch_size, rng, d4=d4)
                tok_n = torch.from_numpy(nb["tokens"]).to(device)
                msk_n = torch.from_numpy(nb["masks"]).to(device)
                v_tgt = torch.from_numpy(nb["v_tgt"]).to(device)
                pi_tgt = torch.from_numpy(nb["pi_tgt"]).to(device)
                surp_tgt = torch.from_numpy(nb["surprise"]).to(device)
                wrk_tgt = torch.from_numpy(nb["work_tgt"]).to(device)

                out_n = _forward_model(model, tok_n, msk_n, tau=cfg.tau_model, amp_dtype=amp_dtype)
                v_loss = F.huber_loss(out_n["v"], v_tgt, delta=cfg.huber_delta)
                pi_loss = -(pi_tgt * out_n["log_pi"].masked_fill(~msk_n, 0.0)).sum(dim=-1).mean()
                sig_loss = F.smooth_l1_loss(out_n["sigma"], surp_tgt.clamp(max=2.0), beta=0.1)
                node_loss = v_loss + 0.35 * pi_loss + 0.15 * sig_loss
                if "log_work" in out_n:
                    lw_pred = out_n["log_work"]
                    proven_w = wrk_tgt >= 0.0
                    censored_w = wrk_tgt < 0.0
                    wrk_terms = []
                    if bool(proven_w.any().item()):
                        wrk_terms.append(F.smooth_l1_loss(lw_pred[proven_w], wrk_tgt[proven_w], beta=0.2))
                    if bool(censored_w.any().item()):
                        lb = -wrk_tgt[censored_w]
                        shortfall = F.relu(lb - lw_pred[censored_w])
                        wrk_terms.append(F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), beta=0.2))
                    if wrk_terms:
                        node_loss = node_loss + 0.10 * (sum(wrk_terms) / len(wrk_terms))
                total_loss = total_loss + node_loss
                online_train_rows += int(tok_n.shape[0])

            if trans_buf.size >= 16:
                tb = trans_buf.sample(cfg.td_batch_size, rng, d4=d4)
                if amp_dtype is not None and device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        td_res = batch_iid_td1_loss(
                            model, target_model, tb, cfg.tau_model, device,
                            huber_delta=cfg.huber_delta, field_weight=cfg.field_weight, q_key="Q_hard",
                        )
                else:
                    td_res = batch_iid_td1_loss(
                        model, target_model, tb, cfg.tau_model, device,
                        huber_delta=cfg.huber_delta, field_weight=cfg.field_weight, q_key="Q_hard",
                    )
                total_loss = total_loss + 0.50 * td_res["loss"]
                online_train_rows += int(tb["tokens"].shape[0])
                target_fwd_rows += int(td_res.get("target_fwd_rows", 0))

            if not total_loss.requires_grad:
                continue
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for p_t, p_s in zip(target_model.parameters(), model.parameters()):
                    p_t.lerp_(p_s, 0.05)
            losses.append(float(total_loss.item()))

        if losses:
            latest_loss = float(np.mean(losses))

        # Checkpoints at milestones
        if save_dir is not None:
            for ms in milestone_evals:
                if ms not in saved_milestones and cum_evals >= ms:
                    _save_ckpt(save_dir / f"{game.name}_{arm_name}_e{ms}.pt", model)
                    saved_milestones.add(ms)

        if (r + 1) % eval_every == 0 or r == rounds - 1:
            elapsed = perf_counter() - wall_start
            petaflops = (fwd_flops * (cum_evals + target_fwd_rows) + 3.0 * fwd_flops * online_train_rows) / 1e15
            entry = {
                "round": r + 1,
                "cum_nn_evals": int(cum_evals),
                "train_rows": int(online_train_rows),
                "online_train_rows": int(online_train_rows),
                "target_fwd_rows": int(target_fwd_rows),
                "total_petaflops": float(petaflops),
                "estimated_petaflops": float(petaflops),
                "wall_seconds": float(elapsed),
                "wave_frac": float(wave_frac),
                "proven_frac": float(latest_proven_frac),
                "node_buf_size": int(node_buf.size),
                "n_trajs": int(len(traj_buf)),
                "train_loss": float(latest_loss),
            }
            history.append(entry)
            print(
                f"  [{game.name}|pb_bvw|s{seed}] r={r+1}/{rounds} evals={cum_evals} "
                f"rows={online_train_rows} PF={petaflops:.4f} wave={wave_frac:.2f} proven={latest_proven_frac:.2f} "
                f"nodes={node_buf.size} trajs={len(traj_buf)} loss={latest_loss:.4f} t={elapsed:.1f}s",
                flush=True,
            )

    est_pf = float((fwd_flops * (cum_evals + target_fwd_rows) + 3.0 * fwd_flops * online_train_rows) / 1e15)
    if save_dir is not None:
        _save_ckpt(save_dir / f"{game.name}_{arm_name}.pt", model)
    return {
        "arm": arm_name,
        "seed": seed,
        "param_count": sum(p.numel() for p in model.parameters()),
        "cum_nn_evals": cum_evals,
        "train_rows": online_train_rows,
        "online_train_rows": online_train_rows,
        "target_fwd_rows": target_fwd_rows,
        "total_petaflops": est_pf,
        "estimated_petaflops": est_pf,
        "wall_seconds": float(perf_counter() - wall_start),
        "history": history,
        "model": model,
    }


@torch.no_grad()
def gumbel_search_batch(
    game: Game,
    roots: list,
    model: BoardTransformer,
    device: torch.device,
    *,
    n_evals_per_root: int = 16,
    max_considered_actions: int = 16,
    tau_model: float = 1.0,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    add_gumbel: bool = True,
    use_proof_bounds: bool = False,
    use_dag: bool = False,
    return_stats: bool = False,
    seed: int = 17,
    amp_dtype: torch.dtype | None = None,
    out_kl_surprise: list[float] | None = None,
    out_intra: dict | None = None,
    intra_min_visits: int = 1,
    intra_scale_mode: str = "root",
    intra_seed: int | None = None,
    out_trees: list | None = None,
    out_stats: dict | None = None,
    out_draw_probs: list[float] | None = None,
    precomputed_root_out: dict[str, torch.Tensor] | None = None,
):
    """Run native Rust `GumbelSearchForest` (Gumbel AlphaZero Sequential Halving + Completed Q + optional DAG/EWS)."""
    _assert_dag_allowed(game, use_dag)
    if getattr(game, "name", "") not in ("go9", "gomoku15", "gomoku15_multirule", "othello8", "xiangqi"):
        from small_exact.py_gumbel import python_gumbel_search_batch

        return python_gumbel_search_batch(
            game,
            roots,
            model,
            device,
            forward_fn=_forward_model,
            n_evals_per_root=n_evals_per_root,
            max_considered_actions=max_considered_actions,
            tau_model=tau_model,
            c_visit=c_visit,
            c_scale=c_scale,
            add_gumbel=add_gumbel,
            use_proof_bounds=use_proof_bounds,
            use_dag=use_dag,
            return_stats=return_stats,
            seed=seed,
            amp_dtype=amp_dtype,
            out_kl_surprise=out_kl_surprise,
            out_intra=out_intra,
            intra_min_visits=intra_min_visits,
            intra_scale_mode=intra_scale_mode,
            intra_seed=intra_seed, out_trees=out_trees,
            out_stats=out_stats,
            out_draw_probs=out_draw_probs,
            precomputed_root_out=precomputed_root_out,
        )
    if not HAS_RUST or pgrm_core is None:
        raise RuntimeError("GumbelSearchForest requires compiled pgrm_core Rust extension")
    if not roots:
        return ([], [], [], [], [], 0, 0) if return_stats else ([], [], [], 0)
    if amp_dtype is None:
        amp_dtype, _ = select_amp_dtype(device)

    was_training = model.training
    model.eval()
    try:
        n_trees = len(roots)
        n_cells = game.n_cells
        n_acts = game.n_actions
        max_moves = int(getattr(game, "max_moves", n_cells))
        komi = float(getattr(game, "komi", 7.0))

        root_n_iters = getattr(model, "adaptive_loop_root_iters", None)
        leaf_n_iters = getattr(model, "adaptive_loop_leaf_iters", None)
        if precomputed_root_out is not None:
            out = precomputed_root_out
        else:
            tok_t = torch.from_numpy(np.stack([game.encode_tokens(s) for s in roots], axis=0)).to(device)
            msk_t = torch.from_numpy(np.stack([game.legal_mask(s) for s in roots], axis=0)).to(device)
            out = _forward_model(model, tok_t, msk_t, tau=tau_model, amp_dtype=amp_dtype, n_iters=root_n_iters)
        observe(game, roots, out, tau_model, amp_dtype)
        root_nn_rows = int(n_trees)
        leaf_nn_rows = 0
        nn_rows = int(n_trees)

        prior_log_pi_np = out["log_pi"].float().cpu().numpy()
        v_root_cpu = out["v"].float().cpu()
        if out_draw_probs is not None:
            if "v_logits" in out and int(out["v_logits"].shape[-1]) >= 2:
                out_draw_probs.extend(torch.softmax(out["v_logits"].float(), dim=-1)[:, 1].cpu().tolist())
            else:
                out_draw_probs.extend([0.0] * n_trees)
        logits_b = np.ascontiguousarray(prior_log_pi_np, dtype=np.float32).tobytes()
        v_b = np.ascontiguousarray(v_root_cpu.numpy(), dtype=np.float32).tobytes()

        go9_roots, g15_boards, o8_pairs, xq_roots = _serialize_forest_roots(game, roots)
        forest = pgrm_core.GumbelSearchForest(
            game.name, go9_roots, g15_boards, o8_pairs,
            logits_b, v_b,
            max_moves=max_moves, komi=komi,
            n_evals_per_root=n_evals_per_root,
            max_considered_actions=max_considered_actions,
            c_visit=c_visit, c_scale=c_scale,
            add_gumbel=add_gumbel,
            use_proof_bounds=use_proof_bounds,
            seed=int(seed),
            use_dag=use_dag,
            xiangqi_states=xq_roots,
        )

        while True:
            nxt = forest.next_pending_batch()
            if nxt is None:
                break
            n_p, p_tok_b, p_msk_b = nxt
            leaf_nn_rows += int(n_p)
            nn_rows += int(n_p)
            p_tok = torch.from_numpy(np.frombuffer(p_tok_b, dtype=np.uint8).reshape(n_p, n_cells).astype(np.int64)).to(device)
            p_msk = torch.from_numpy(np.frombuffer(p_msk_b, dtype=np.uint8).reshape(n_p, n_acts).astype(bool)).to(device)
            p_out = _forward_model(model, p_tok, p_msk, tau=tau_model, amp_dtype=amp_dtype, n_iters=leaf_n_iters)
            pl_b = np.ascontiguousarray(p_out["log_pi"].float().cpu().numpy(), dtype=np.float32).tobytes()
            pv_b = np.ascontiguousarray(p_out["v"].float().cpu().numpy(), dtype=np.float32).tobytes()
            forest.apply_evals(pl_b, pv_b)

        def _record_kl(pi_mat: np.ndarray) -> None:
            if out_kl_surprise is None:
                return
            p = np.clip(pi_mat, 0.0, 1.0)
            pos = p > 1e-8
            safe_p = np.where(pos, p, 1.0)
            safe_lp = np.where(np.isfinite(prior_log_pi_np), prior_log_pi_np, -30.0)
            kl = np.sum(np.where(pos, p * (np.log(safe_p) - safe_lp), 0.0), axis=-1)
            kl = np.clip(np.where(np.isfinite(kl), kl, 0.0), 0.0, 5.0)
            out_kl_surprise.extend(float(x) for x in kl)

        if out_trees is not None:
            out_trees.extend(forest.tree_edges())
        if return_stats:
            if out_intra is not None:
                itok_b, imsk_b, ipi_b, iw_b, ivis, ielig, inode = forest.extract_intra_tree_samples(
                    min_visits=max(1, int(intra_min_visits)),
                    seed=int(intra_seed) if intra_seed is not None else (int(seed) ^ 0x9E3779B9),
                    scale_mode=str(intra_scale_mode),
                )
                out_intra["tokens"] = np.frombuffer(itok_b, dtype=np.uint8).reshape(n_trees, n_cells).copy()
                out_intra["masks"] = np.frombuffer(imsk_b, dtype=np.uint8).reshape(n_trees, n_acts).astype(bool, copy=True)
                out_intra["pis"] = np.frombuffer(ipi_b, dtype=np.float32).reshape(n_trees, n_acts).copy()
                out_intra["weights"] = np.frombuffer(iw_b, dtype=np.float32).reshape(n_trees).copy()
                out_intra["visits"] = np.asarray(ivis, dtype=np.int32)
                out_intra["node"] = inode
                out_intra["eligible"] = np.asarray(ielig, dtype=np.int32)
            best_acts, pi_bytes, vm_bytes, lw_bytes, total_evals, dag_hits = forest.finish_with_stats()
            if out_stats is not None:
                out_stats["nn_rows"] = int(out_stats.get("nn_rows", 0)) + int(nn_rows)
                out_stats["root_nn_rows"] = int(out_stats.get("root_nn_rows", 0)) + int(root_nn_rows)
                out_stats["leaf_nn_rows"] = int(out_stats.get("leaf_nn_rows", 0)) + int(leaf_nn_rows)
                out_stats["total_evals"] = int(out_stats.get("total_evals", 0)) + int(total_evals)
            pi_arr = np.frombuffer(pi_bytes, dtype=np.float32).reshape(n_trees, n_acts).astype(np.float64, copy=True)
            _record_kl(pi_arr)
            v_mix = np.frombuffer(vm_bytes, dtype=np.float32).astype(np.float64, copy=False).tolist()
            log_works = np.frombuffer(lw_bytes, dtype=np.float32).astype(np.float64, copy=False).tolist()
            v_raw = [float(x) for x in v_root_cpu.tolist()]
            return list(best_acts), [pi_arr[i] for i in range(n_trees)], v_mix, v_raw, log_works, int(total_evals), int(dag_hits)

        best_acts, pi_bytes, v_mix, total_evals = forest.finish()
        if out_stats is not None:
            out_stats["nn_rows"] = int(out_stats.get("nn_rows", 0)) + int(nn_rows)
            out_stats["root_nn_rows"] = int(out_stats.get("root_nn_rows", 0)) + int(root_nn_rows)
            out_stats["leaf_nn_rows"] = int(out_stats.get("leaf_nn_rows", 0)) + int(leaf_nn_rows)
            out_stats["total_evals"] = int(out_stats.get("total_evals", 0)) + int(total_evals)
        pi_arr = np.frombuffer(pi_bytes, dtype=np.float64).reshape(n_trees, n_acts).copy()
        _record_kl(pi_arr)
        return list(best_acts), [pi_arr[i] for i in range(n_trees)], list(v_mix), int(total_evals)
    finally:
        model.train(was_training)


class GumbelSearchAgent:
    """Drop-in arena agent using deterministic Gumbel AlphaZero Sequential Halving in Rust."""

    def __init__(
        self,
        game: Game,
        model: BoardTransformer,
        device: torch.device,
        *,
        budget_evals: int = 16,
        max_considered_actions: int = 16,
        tau: float = 1.0,
        c_visit: float = 50.0,
        c_scale: float = 1.0,
        use_proof_bounds: bool = False,
        use_dag: bool = False,
    ) -> None:
        self.game = game
        self.model = model
        self.device = device
        self.budget_evals = int(budget_evals)
        self.max_considered_actions = int(max_considered_actions)
        self.tau = float(tau)
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)
        self.use_proof_bounds = bool(use_proof_bounds)
        _assert_dag_allowed(game, use_dag)
        self.use_dag = bool(use_dag)
        self.amp_dtype, _ = select_amp_dtype(device)
        self._cache: dict = {}
        self.stats_wall_s: float = 0.0
        self.stats_nn_rows: int = 0
        self.stats_decisions: int = 0
        self.stats_searched_decisions: int = 0
        self.stats_cache_hits: int = 0
        self.stats_forced_moves: int = 0
        self.stats_total_call_wall_s: float = 0.0

    def reset_stats(self) -> None:
        self.stats_wall_s = 0.0
        self.stats_nn_rows = 0
        self.stats_decisions = 0
        self.stats_searched_decisions = 0
        self.stats_cache_hits = 0
        self.stats_forced_moves = 0
        self.stats_total_call_wall_s = 0.0

    @torch.no_grad()
    def select_action(self, state) -> int:
        t_call0 = perf_counter()
        self.stats_decisions += 1
        try:
            cached = self._cache.get(state)
            if cached is not None:
                self.stats_cache_hits += 1
                return cached
            acts = self.game.legal_actions(state)
            if len(acts) == 1:
                act = int(acts[0])
                self._cache[state] = act
                self.stats_forced_moves += 1
                return act
            self.stats_searched_decisions += 1
            was_training = self.model.training
            self.model.eval()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = perf_counter()
            nn_rows_call = 0
            try:
                if self.budget_evals <= 1:
                    tok = torch.from_numpy(self.game.encode_tokens(state)).unsqueeze(0).to(self.device)
                    msk_np = self.game.legal_mask(state)
                    msk = torch.from_numpy(msk_np).unsqueeze(0).to(self.device)
                    r_it = getattr(self.model, "adaptive_loop_root_iters", None)
                    out = _forward_model(self.model, tok, msk, tau=self.tau, amp_dtype=self.amp_dtype, n_iters=r_it)
                    observe(self.game, [state], out, self.tau, self.amp_dtype)
                    if self.use_proof_bounds:
                        d_msk = torch.from_numpy(
                            self.game.admissible_fast_masks([state], msk_np[None, :])
                        ).to(self.device)
                        act = int(out["log_pi"].float().masked_fill(~d_msk, -float("inf")).argmax(dim=-1).item())
                    else:
                        act = int(out["log_pi"].argmax(dim=-1).item())
                    nn_rows_call = 1
                else:
                    out_s: dict = {}
                    best_acts, _, _, _ = gumbel_search_batch(
                        self.game, [state], self.model, self.device,
                        n_evals_per_root=self.budget_evals,
                        max_considered_actions=self.max_considered_actions,
                        tau_model=self.tau,
                        c_visit=self.c_visit, c_scale=self.c_scale,
                        add_gumbel=False,
                        use_proof_bounds=self.use_proof_bounds, use_dag=self.use_dag,
                        amp_dtype=self.amp_dtype,
                        out_stats=out_s,
                    )
                    act = int(best_acts[0])
                    nn_rows_call = int(out_s.get("nn_rows", 0))
            finally:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self.stats_wall_s += float(perf_counter() - t0)
                self.stats_nn_rows += nn_rows_call
                self.model.train(was_training)
            self._cache[state] = act
            return act
        finally:
            self.stats_total_call_wall_s += float(perf_counter() - t_call0)

    @torch.no_grad()
    def select_actions_batch(
        self, states: list, *, max_batch: int = 128, synchronize: bool = True,
    ) -> list[int]:
        """Select deterministic actions for a batch of non-terminal states.

        Note: `max_batch=1` matches `select_action` bit-for-bit; `max_batch > 1`
        batches neural forward passes for throughput and is deterministic at a
        fixed `max_batch`, differing from `batch=1` only when IEEE-754 GEMM
        reduction rounding flips near-tied policy logits or composite search scores.
        Callers can skip device-wide timing barriers when readback already waits
        for every forward on the current stream.
        """
        if not states:
            return []
        t_call0 = perf_counter()
        self.stats_decisions += len(states)
        try:
            results: list[int | None] = [None] * len(states)
            uncached_order: list = []
            uncached_seen: set = set()
            for i, state in enumerate(states):
                cached = self._cache.get(state)
                if cached is not None:
                    results[i] = cached
                    self.stats_cache_hits += 1
                    continue
                if state in uncached_seen:
                    self.stats_cache_hits += 1
                    continue
                acts = self.game.legal_actions(state)
                if len(acts) == 1:
                    act = int(acts[0])
                    self._cache[state] = act
                    results[i] = act
                    self.stats_forced_moves += 1
                    continue
                uncached_seen.add(state)
                uncached_order.append(state)

            if uncached_order:
                self.stats_searched_decisions += len(uncached_order)
                step = max(1, int(max_batch))
                was_training = self.model.training
                self.model.eval()
                if self.device.type == "cuda" and synchronize:
                    torch.cuda.synchronize(self.device)
                t0 = perf_counter()
                nn_rows_call = 0
                try:
                    for start in range(0, len(uncached_order), step):
                        chunk = uncached_order[start : start + step]
                        if self.budget_evals <= 1:
                            tok = torch.from_numpy(np.stack([self.game.encode_tokens(s) for s in chunk], axis=0)).to(self.device)
                            msk_np = np.stack([self.game.legal_mask(s) for s in chunk], axis=0)
                            msk = torch.from_numpy(msk_np).to(self.device)
                            r_it = getattr(self.model, "adaptive_loop_root_iters", None)
                            out = _forward_model(self.model, tok, msk, tau=self.tau, amp_dtype=self.amp_dtype, n_iters=r_it)
                            observe(self.game, chunk, out, self.tau, self.amp_dtype)
                            if self.use_proof_bounds:
                                d_msk = torch.from_numpy(
                                    self.game.admissible_fast_masks(chunk, msk_np)
                                ).to(self.device)
                                best_acts = (
                                    out["log_pi"].float().masked_fill(~d_msk, -float("inf")).argmax(dim=-1).tolist()
                                )
                            else:
                                best_acts = out["log_pi"].argmax(dim=-1).tolist()
                            nn_rows_call += len(chunk)
                        else:
                            out_s: dict = {}
                            best_acts, _, _, _ = gumbel_search_batch(
                                self.game,
                                chunk,
                                self.model,
                                self.device,
                                n_evals_per_root=self.budget_evals,
                                max_considered_actions=self.max_considered_actions,
                                tau_model=self.tau,
                                c_visit=self.c_visit,
                                c_scale=self.c_scale,
                                add_gumbel=False,
                                use_proof_bounds=self.use_proof_bounds,
                                use_dag=self.use_dag,
                                amp_dtype=self.amp_dtype,
                                out_stats=out_s,
                            )
                            nn_rows_call += int(out_s.get("nn_rows", 0))
                        for st, act in zip(chunk, best_acts):
                            self._cache[st] = int(act)
                finally:
                    if self.device.type == "cuda" and synchronize:
                        torch.cuda.synchronize(self.device)
                    self.stats_wall_s += float(perf_counter() - t0)
                    self.stats_nn_rows += nn_rows_call
                    self.model.train(was_training)

            return [self._cache[s] if r is None else r for s, r in zip(states, results)]
        finally:
            self.stats_total_call_wall_s += float(perf_counter() - t_call0)


class RegretStatePool:
    """Bounded priority pool of high-regret non-terminal midgame states with age-bounded eviction."""

    def __init__(self, max_size: int = 4096, *, max_age_adds: int = 32768) -> None:
        self.max_size = int(max_size)
        self.max_age_adds = int(max_age_adds)
        self._entries: list[tuple[object, int, float, int]] = []
        self._cursor = 0
        self._seq = 0

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, state, ply: int, regret: float) -> None:
        r = float(regret)
        if not math.isfinite(r) or r <= 0.0:
            return
        self._seq += 1
        if len(self._entries) < self.max_size:
            self._entries.append((state, int(ply), r, int(self._seq)))
            return
        # O(1) rotating window-of-8 min replacement evicting expired entries first, else lowest regret
        win = min(8, self.max_size)
        base = self._cursor % self.max_size
        min_idx = min(
            ((base + j) % self.max_size for j in range(win)),
            key=lambda idx: (-1.0 if (self._seq - self._entries[idx][3] > self.max_age_adds) else self._entries[idx][2]),
        )
        self._cursor = (base + win) % self.max_size
        expired = (self._seq - self._entries[min_idx][3]) > self.max_age_adds
        if expired or r > self._entries[min_idx][2]:
            self._entries[min_idx] = (state, int(ply), r, int(self._seq))

    def valid_count(self) -> int:
        return sum(1 for e in self._entries if (self._seq - int(e[3])) <= self.max_age_adds)

    def sample(self, rng: np.random.Generator) -> tuple[object, int]:
        if not self._entries:
            raise ValueError("Cannot sample from empty RegretStatePool")
        valid_idxs = [
            i for i, e in enumerate(self._entries)
            if (self._seq - int(e[3])) <= self.max_age_adds
        ]
        if not valid_idxs:
            raise ValueError("Cannot sample from RegretStatePool with no unexpired entries")
        weights = np.array([max(1e-6, float(self._entries[i][2])) for i in valid_idxs], dtype=np.float64)
        probs = weights / weights.sum()
        idx = int(valid_idxs[int(rng.choice(len(valid_idxs), p=probs))])
        st, ply, w, seq = self._entries[idx]
        self._entries[idx] = (st, ply, w * 0.5, seq)
        return st, ply

    def state_dict(self) -> dict:
        return {
            "max_size": int(self.max_size),
            "max_age_adds": int(self.max_age_adds),
            "entries": list(self._entries),
            "cursor": int(self._cursor),
            "seq": int(self._seq),
        }

    def load_state_dict(self, sd: dict) -> None:
        raw_entries = list(sd.get("entries", []))[:self.max_size]
        norm_entries: list[tuple[object, int, float, int]] = []
        for e in raw_entries:
            if len(e) >= 4:
                norm_entries.append((e[0], int(e[1]), float(e[2]), int(e[3])))
            else:
                norm_entries.append((e[0], int(e[1]), float(e[2]), 0))
        self._entries = norm_entries
        self._cursor = int(sd.get("cursor", 0)) % max(1, self.max_size)
        self._seq = int(sd.get("seq", max((e[3] for e in norm_entries), default=0)))


def _pack_replay_array(arr: np.ndarray | "_PackedBoolMatrix" | "_SparsePolicyMatrix") -> dict[str, Any]:
    """Losslessly pack replay buffer arrays (packbits masks, CSR sparse policies, zlib raw)."""
    if isinstance(arr, (_PackedBoolMatrix, _SparsePolicyMatrix)):
        return arr.to_packed_dict(arr.shape[0])
    c_arr = np.ascontiguousarray(arr)
    if c_arr.size == 0:
        return {
            "__enc__": "raw_zlib_v1",
            "shape": tuple(int(x) for x in c_arr.shape),
            "dtype": c_arr.dtype.str,
            "data": b"",
        }
    if c_arr.dtype == np.bool_ and c_arr.ndim == 2:
        packed = np.packbits(c_arr, axis=-1)
        return {
            "__enc__": "packbits_zlib_v1",
            "shape": (int(c_arr.shape[0]), int(c_arr.shape[1])),
            "data": zlib.compress(packed.tobytes(), level=1),
        }
    if c_arr.dtype == np.float32 and c_arr.ndim == 2:
        nz_r, nz_c = np.nonzero(c_arr.view(np.uint32))  # Preserve the sign bit of negative zero.
        idx_u16 = c_arr.shape[1] <= 65535
        bytes_per_nz = 6 if idx_u16 else 8
        if nz_r.size * bytes_per_nz < c_arr.nbytes // 2:
            idx_dt = np.uint16 if idx_u16 else np.uint32
            counts = np.bincount(nz_r, minlength=c_arr.shape[0]).astype(idx_dt)
            cols = nz_c.astype(idx_dt)
            vals = np.ascontiguousarray(c_arr[nz_r, nz_c], dtype=np.float32)
            return {
                "__enc__": "csr_zlib_v1",
                "shape": (int(c_arr.shape[0]), int(c_arr.shape[1])),
                "idx_dtype": ("u2" if idx_u16 else "u4"),
                "counts": zlib.compress(counts.tobytes(), level=1),
                "cols": zlib.compress(cols.tobytes(), level=1),
                "vals": zlib.compress(vals.tobytes(), level=1),
            }
    return {
        "__enc__": "raw_zlib_v1",
        "shape": tuple(int(x) for x in c_arr.shape),
        "dtype": c_arr.dtype.str,
        "data": zlib.compress(c_arr.tobytes(), level=1),
    }


def _replay_bytes(payload: bytes, length: int) -> bytes:
    if not isinstance(payload, bytes):
        raise ValueError("Expected compressed replay bytes")
    if not payload and length == 0:
        return b""
    stream = zlib.decompressobj()
    try:
        data = stream.decompress(payload, length + 1)
    except zlib.error as error:
        raise ValueError("Invalid replay compression") from error
    if len(data) != length or not stream.eof or stream.unused_data:
        raise ValueError("Compressed replay length or stream end differs from its layout")
    return data


def _unpack_replay_array(val: Any, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if isinstance(val, np.ndarray):
        if val.shape != shape or val.dtype != dtype:
            raise ValueError("Dense replay shape or dtype differs from its layout")
        return val
    if not isinstance(val, dict) or tuple(val.get("shape", ())) != shape:
        raise ValueError("Packed replay shape differs from its layout")
    enc = val.get("__enc__")
    if enc == "raw_zlib_v1" and val["dtype"] == dtype.str:
        data = _replay_bytes(val["data"], math.prod(shape) * dtype.itemsize)
        return np.frombuffer(data, dtype=dtype).reshape(shape)
    if enc == "packbits_zlib_v1" and dtype == np.bool_ and len(shape) == 2:
        rows, cols = shape
        packed_cols = (cols + 7) // 8
        data = _replay_bytes(val["data"], rows * packed_cols)
        packed = np.frombuffer(data, dtype=np.uint8).reshape(rows, packed_cols)
        return np.unpackbits(packed, axis=1, count=cols).view(np.bool_)
    if enc == "csr_zlib_v1" and dtype == np.float32 and len(shape) == 2:
        rows, cols = shape
        index_dtype = np.dtype("u2" if cols <= 65535 else "u4")
        if val["idx_dtype"] != index_dtype.str[1:]:
            raise ValueError("Invalid sparse replay index dtype")
        counts = np.frombuffer(_replay_bytes(val["counts"], rows * index_dtype.itemsize), dtype=index_dtype)
        if np.any(counts > cols):
            raise ValueError("Sparse replay row exceeds the action count")
        nnz = int(counts.sum(dtype=np.uint64))
        indices = np.frombuffer(_replay_bytes(val["cols"], nnz * index_dtype.itemsize), dtype=index_dtype)
        values = np.frombuffer(_replay_bytes(val["vals"], nnz * dtype.itemsize), dtype=dtype)
        if np.any(indices >= cols):
            raise ValueError("Sparse replay index outside the action space")
        out = np.zeros(shape, dtype=dtype)
        out[np.repeat(np.arange(rows), counts), indices] = values
        return out
    raise ValueError(f"Replay encoding {enc!r} does not match expected dtype {dtype}")


def _slice_to_index_array(row_sel: Any, limit: int) -> tuple[np.ndarray, bool]:
    if isinstance(row_sel, (int, np.integer)):
        r = int(row_sel)
        if r < 0:
            r += limit
        if r < 0 or r >= limit:
            raise IndexError(f"Row index {row_sel} out of bounds for axis 0 with size {limit}")
        return np.asarray([r], dtype=np.int64), True
    if isinstance(row_sel, slice):
        start, stop, step = row_sel.indices(limit)
        return np.arange(start, stop, step, dtype=np.int64), False
    arr = np.asarray(row_sel)
    if arr.size == 0:
        if arr.dtype == np.bool_ and arr.shape == (limit,):
            return np.empty(0, dtype=np.int64), False
        return np.empty(arr.shape, dtype=np.int64), False
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or arr.shape[0] != limit:
            raise IndexError("Boolean row index shape mismatch")
        return np.flatnonzero(arr).astype(np.int64, copy=False), False
    idx = arr.astype(np.int64, copy=False)
    if np.any(idx < 0):
        idx = np.where(idx < 0, idx + limit, idx)
    if np.any((idx < 0) | (idx >= limit)):
        raise IndexError("Row index out of bounds")
    return idx, False


def _dedup_last_rows(r_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Return deduplicated 1D row indices preserving the last write per row."""
    if len(r_1d) <= 1:
        return r_1d, None
    rev_uniq, rev_pos = np.unique(r_1d[::-1], return_index=True)
    if len(rev_uniq) == len(r_1d):
        return r_1d, None
    keep_pos = (len(r_1d) - 1) - rev_pos
    order = np.argsort(keep_pos)
    keep_pos = keep_pos[order]
    return r_1d[keep_pos], keep_pos


class _PackedBoolMatrix:
    """Bit-packed 2D boolean matrix storing 8 columns per uint8 byte."""

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.packed_cols = (self.cols + 7) // 8
        self.packed = np.zeros((self.rows, self.packed_cols), dtype=np.uint8)
        self.dtype = np.dtype(bool)
        self.ndim = 2

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def nbytes(self) -> int:
        return int(self.packed.nbytes)

    def __len__(self) -> int:
        return self.rows

    def _unpack_rows(self, packed_slice: np.ndarray) -> np.ndarray:
        if packed_slice.shape[0] == 0:
            return np.empty((0, self.cols), dtype=np.bool_)
        return np.unpackbits(packed_slice, axis=-1, count=self.cols).view(np.bool_)

    def _gather_rows_d4(
        self,
        row_indices: np.ndarray,
        gs: np.ndarray,
        act_gather: np.ndarray,
    ) -> np.ndarray:
        unpacked = self._unpack_rows(self.packed[row_indices])
        if len(unpacked) == 0:
            return unpacked
        for g in range(1, int(act_gather.shape[0])):
            mask_g = gs == g
            if bool(mask_g.any()):
                unpacked[mask_g] = unpacked[mask_g][:, act_gather[g]]
        return unpacked

    def copy(self) -> "_PackedBoolMatrix":
        out = _PackedBoolMatrix(self.rows, self.cols)
        out.packed[...] = self.packed
        return out

    def resize_rows(self, new_rows: int, keep_indices: np.ndarray | None = None) -> "_PackedBoolMatrix":
        out = _PackedBoolMatrix(new_rows, self.cols)
        if keep_indices is not None and len(keep_indices) > 0:
            out.packed[: len(keep_indices)] = self.packed[keep_indices]
        return out

    def __getitem__(self, idx: Any) -> np.ndarray:
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise IndexError("Too many indices for 2D matrix")
            row_sel, col_sel = idx
            if isinstance(row_sel, (int, np.integer)):
                return self[row_sel][col_sel]
            if isinstance(row_sel, slice) or isinstance(col_sel, (slice, int, np.integer)):
                sub = self[row_sel]
                return sub[:, col_sel] if isinstance(row_sel, slice) else sub[..., col_sel]
            r_idx, _ = _slice_to_index_array(row_sel, self.rows)
            c_arr = np.asarray(col_sel)
            c_idx = np.flatnonzero(c_arr).astype(np.int64, copy=False) if c_arr.dtype == np.bool_ else c_arr.astype(np.int64, copy=False)
            r_b, c_b = np.broadcast_arrays(r_idx, c_idx)
            uniq_r, inv_r = np.unique(r_b.ravel(), return_inverse=True)
            dense_u = self._unpack_rows(self.packed[uniq_r])
            return dense_u[inv_r, c_b.ravel()].reshape(r_b.shape)

        r_idx, is_scalar = _slice_to_index_array(idx, self.rows)
        if is_scalar:
            r = int(r_idx[0])
            return self._unpack_rows(self.packed[r : r + 1])[0]
        if r_idx.ndim == 1:
            return self._unpack_rows(self.packed[r_idx])
        uniq_r, inv_r = np.unique(r_idx.ravel(), return_inverse=True)
        return self._unpack_rows(self.packed[uniq_r])[inv_r].reshape(*r_idx.shape, self.cols)

    def __setitem__(self, idx: Any, val: Any) -> None:
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise IndexError("Too many indices for 2D matrix")
            row_sel, col_sel = idx
            if isinstance(row_sel, (int, np.integer)):
                r_arr, _ = _slice_to_index_array(row_sel, self.rows)
                row = self._unpack_rows(self.packed[int(r_arr[0]) : int(r_arr[0]) + 1])[0].copy()
                row[col_sel] = val
                self.packed[int(r_arr[0])] = np.packbits(row)
                return
            r_idx, _ = _slice_to_index_array(row_sel, self.rows)
            if isinstance(row_sel, slice) or isinstance(col_sel, (slice, int, np.integer)):
                r_1d = r_idx.ravel()
                if r_1d.size == 0:
                    return
                rows = self._unpack_rows(self.packed[r_1d]).copy().reshape(*r_idx.shape, self.cols)
                rows[..., col_sel] = val
                rows_flat = rows.reshape(len(r_1d), self.cols)
                r_keep, keep_pos = _dedup_last_rows(r_1d)
                if keep_pos is not None:
                    rows_flat = rows_flat[keep_pos]
                self.packed[r_keep] = np.packbits(rows_flat, axis=1)
                return
            c_arr = np.asarray(col_sel)
            c_idx = np.flatnonzero(c_arr).astype(np.int64, copy=False) if c_arr.dtype == np.bool_ else c_arr.astype(np.int64, copy=False)
            r_b, c_b = np.broadcast_arrays(r_idx, c_idx)
            uniq_r, inv_r = np.unique(r_b.ravel(), return_inverse=True)
            if uniq_r.size == 0:
                return
            dense_u = self._unpack_rows(self.packed[uniq_r]).copy()
            dense_u[inv_r, c_b.ravel()] = np.broadcast_to(np.asarray(val, dtype=bool), r_b.shape).ravel()
            self.packed[uniq_r] = np.packbits(dense_u, axis=1)
            return

        r_idx, is_scalar = _slice_to_index_array(idx, self.rows)
        if np.isscalar(val):
            bval = bool(val)
            if isinstance(idx, slice) and idx.step in (None, 1):
                dst = self.packed[idx]
            else:
                dst = None
            if not bval:
                if dst is not None:
                    dst[:] = 0
                else:
                    self.packed[r_idx] = 0
            else:
                full_row = np.packbits(np.ones((self.cols,), dtype=np.bool_))
                if dst is not None:
                    dst[:] = full_row
                else:
                    self.packed[r_idx] = full_row
            return
        b = np.asarray(val, dtype=np.bool_)
        if is_scalar:
            if b.shape != (self.cols,):
                b = np.broadcast_to(b, (self.cols,))
            self.packed[int(r_idx[0])] = np.packbits(b)
            return
        if b.shape != (*r_idx.shape, self.cols):
            b = np.broadcast_to(b, (*r_idx.shape, self.cols))
        r_1d = r_idx.ravel()
        b_flat = b.reshape(len(r_1d), self.cols)
        r_keep, keep_pos = _dedup_last_rows(r_1d)
        if keep_pos is not None:
            b_flat = b_flat[keep_pos]
        self.packed[r_keep] = np.packbits(b_flat, axis=-1)

    def to_packed_dict(self, n: int) -> dict[str, Any]:
        n = int(n)
        if n == 0 or self.cols == 0:
            return {
                "__enc__": "raw_zlib_v1",
                "shape": (n, self.cols),
                "dtype": self.dtype.str,
                "data": b"",
            }
        return {
            "__enc__": "packbits_zlib_v1",
            "shape": (n, self.cols),
            "data": zlib.compress(np.ascontiguousarray(self.packed[:n]).tobytes(), level=1),
        }

    def load_packed_dict(
        self, val: Any, n_raw: int, keep: np.ndarray | None = None, *, start: int = 0,
    ) -> None:
        n_raw = int(n_raw)
        if n_raw == 0:
            _unpack_replay_array(val, (0, self.cols), self.dtype)
            return
        if isinstance(val, dict) and val.get("__enc__") == "packbits_zlib_v1":
            if tuple(val.get("shape", ())) != (n_raw, self.cols):
                raise ValueError("Packed replay shape differs from its layout")
            data = _replay_bytes(val["data"], n_raw * self.packed_cols)
            src = np.frombuffer(data, dtype=np.uint8).reshape(n_raw, self.packed_cols)
            if keep is not None:
                self.packed[start:start + len(keep)] = src[keep]
            else:
                self.packed[start:start + n_raw] = src
            return
        dense = _unpack_replay_array(val, (n_raw, self.cols), self.dtype)
        sel = dense[keep] if keep is not None else dense[:n_raw]
        self[start:start + len(sel)] = sel


class _SparsePolicyMatrix:
    """Inline+overflow sparse 2D float32 matrix preserving IEEE-754 negative zero and CSR wire compatibility."""

    def __init__(self, rows: int, cols: int, inline_k: int = 48) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.inline_k = min(self.cols, int(inline_k))
        self.idx_u16 = self.cols <= 65535
        self.idx_dtype = np.dtype(np.uint16 if self.idx_u16 else np.uint32)
        self.counts = np.zeros((self.rows,), dtype=self.idx_dtype)
        self.inline_idx = np.zeros((self.rows, self.inline_k), dtype=self.idx_dtype)
        self.inline_val = np.zeros((self.rows, self.inline_k), dtype=np.float32)
        self.overflow: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.dtype = np.dtype(np.float32)
        self.ndim = 2

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def nbytes(self) -> int:
        ov_bytes = sum(int(c.nbytes) + int(v.nbytes) for c, v in self.overflow.values())
        return int(self.counts.nbytes + self.inline_idx.nbytes + self.inline_val.nbytes + ov_bytes)

    def __len__(self) -> int:
        return self.rows

    def copy(self) -> "_SparsePolicyMatrix":
        out = _SparsePolicyMatrix(self.rows, self.cols, inline_k=self.inline_k)
        out.counts[...] = self.counts
        out.inline_idx[...] = self.inline_idx
        out.inline_val[...] = self.inline_val
        out.overflow = {k: (c.copy(), v.copy()) for k, v in self.overflow.items()}
        return out

    def resize_rows(self, new_rows: int, keep_indices: np.ndarray | None = None) -> "_SparsePolicyMatrix":
        out = _SparsePolicyMatrix(new_rows, self.cols, inline_k=self.inline_k)
        if keep_indices is not None and len(keep_indices) > 0:
            n_keep = len(keep_indices)
            out.counts[:n_keep] = self.counts[keep_indices]
            if self.inline_k > 0:
                out.inline_idx[:n_keep] = self.inline_idx[keep_indices]
                out.inline_val[:n_keep] = self.inline_val[keep_indices]
            if self.overflow:
                for new_i, old_i in enumerate(keep_indices.tolist()):
                    ov = self.overflow.get(old_i)
                    if ov is not None:
                        out.overflow[new_i] = (ov[0].copy(), ov[1].copy())
        return out

    def _gather_rows(self, row_indices: np.ndarray) -> np.ndarray:
        m = int(len(row_indices))
        out = np.zeros((m, self.cols), dtype=np.float32)
        if m == 0:
            return out
        if self.inline_k > 0:
            cnt = self.counts[row_indices]
            max_c = min(self.inline_k, int(cnt.max()))
            if max_c > 0:
                slot_mask = np.arange(max_c, dtype=np.int64)[None, :] < np.minimum(cnt, max_c)[:, None]
                nz_r, slot = np.nonzero(slot_mask)
                phys_r = row_indices[nz_r]
                out[nz_r, self.inline_idx[phys_r, slot]] = self.inline_val[phys_r, slot]
        if self.overflow:
            for local_r, phys_r in enumerate(row_indices.tolist()):
                ov = self.overflow.get(phys_r)
                if ov is not None:
                    out[local_r, ov[0]] = ov[1]
        return out

    def _gather_rows_d4(
        self,
        row_indices: np.ndarray,
        gs: np.ndarray,
        act_forward: np.ndarray,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        m = int(len(row_indices))
        if out is None:
            out = np.zeros((m, self.cols), dtype=np.float32)
        else:
            out.fill(0.0)
        if m == 0:
            return out
        if self.inline_k > 0:
            cnt = self.counts[row_indices]
            max_c = min(self.inline_k, int(cnt.max()))
            if max_c > 0:
                slot_mask = np.arange(max_c, dtype=np.int64)[None, :] < np.minimum(cnt, max_c)[:, None]
                nz_r, slot = np.nonzero(slot_mask)
                phys_r = row_indices[nz_r]
                cols_dst = act_forward[gs[nz_r], self.inline_idx[phys_r, slot]]
                out[nz_r, cols_dst] = self.inline_val[phys_r, slot]
        if self.overflow:
            for local_r, phys_r in enumerate(row_indices.tolist()):
                ov = self.overflow.get(phys_r)
                if ov is not None:
                    out[local_r, act_forward[int(gs[local_r]), ov[0]]] = ov[1]
        return out

    def _scatter_rows(self, row_indices: np.ndarray, val: Any) -> None:
        m = int(len(row_indices))
        if m == 0:
            return
        if np.isscalar(val):
            row_indices = np.unique(row_indices)
            if self.overflow:
                for r in row_indices.tolist():
                    self.overflow.pop(r, None)
            fv = float(val)
            if fv == 0.0 and math.copysign(1.0, fv) > 0.0:
                self.counts[row_indices] = 0
                if self.inline_k > 0:
                    self.inline_idx[row_indices] = 0
                    self.inline_val[row_indices] = 0.0
                return
            arr = np.broadcast_to(np.asarray(val, dtype=np.float32), (len(row_indices), self.cols))
        else:
            arr = np.asarray(val, dtype=np.float32)
            if arr.shape != (m, self.cols):
                arr = np.broadcast_to(arr, (m, self.cols))
            row_indices, keep_pos = _dedup_last_rows(row_indices)
            if keep_pos is not None:
                arr = arr[keep_pos]
            if self.overflow:
                for r in row_indices.tolist():
                    self.overflow.pop(r, None)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        nz_mask = arr.view(np.uint32) != 0
        row_nnz = nz_mask.sum(axis=1)
        self.counts[row_indices] = row_nnz.astype(self.idx_dtype, copy=False)
        if self.inline_k > 0:
            self.inline_idx[row_indices] = 0
            self.inline_val[row_indices] = 0.0
            nz_r, nz_c = np.nonzero(nz_mask)
            if nz_r.size > 0:
                csum = np.cumsum(row_nnz, dtype=np.int64)
                pos = np.arange(nz_r.size, dtype=np.int64) - np.repeat(csum - row_nnz, row_nnz)
                in_inline = pos < self.inline_k
                if bool(np.any(in_inline)):
                    ir = row_indices[nz_r[in_inline]]
                    ip = pos[in_inline]
                    self.inline_idx[ir, ip] = nz_c[in_inline].astype(self.idx_dtype, copy=False)
                    self.inline_val[ir, ip] = arr[nz_r[in_inline], nz_c[in_inline]]
        ov_local = np.flatnonzero(row_nnz > self.inline_k)
        for lr in ov_local.tolist():
            c_all = np.flatnonzero(nz_mask[lr]).astype(self.idx_dtype, copy=False)
            extra_c = c_all[self.inline_k :].astype(self.idx_dtype, copy=True)
            extra_v = arr[lr, extra_c].astype(np.float32, copy=True)
            self.overflow[int(row_indices[lr])] = (extra_c, extra_v)

    def __getitem__(self, idx: Any) -> np.ndarray:
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise IndexError("Too many indices for 2D matrix")
            row_sel, col_sel = idx
            if isinstance(row_sel, (int, np.integer)):
                return self[row_sel][col_sel]
            if isinstance(row_sel, slice) or isinstance(col_sel, (slice, int, np.integer)):
                sub = self[row_sel]
                return sub[:, col_sel] if isinstance(row_sel, slice) else sub[..., col_sel]
            r_idx, _ = _slice_to_index_array(row_sel, self.rows)
            c_arr = np.asarray(col_sel)
            c_idx = np.flatnonzero(c_arr).astype(np.int64, copy=False) if c_arr.dtype == np.bool_ else c_arr.astype(np.int64, copy=False)
            r_b, c_b = np.broadcast_arrays(r_idx, c_idx)
            uniq_r, inv_r = np.unique(r_b.ravel(), return_inverse=True)
            dense_u = self._gather_rows(uniq_r)
            return dense_u[inv_r, c_b.ravel()].reshape(r_b.shape)

        r_idx, is_scalar = _slice_to_index_array(idx, self.rows)
        if is_scalar:
            return self._gather_rows(r_idx)[0]
        if r_idx.ndim == 1:
            return self._gather_rows(r_idx)
        uniq_r, inv_r = np.unique(r_idx.ravel(), return_inverse=True)
        return self._gather_rows(uniq_r)[inv_r].reshape(*r_idx.shape, self.cols)

    def __setitem__(self, idx: Any, val: Any) -> None:
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise IndexError("Too many indices for 2D matrix")
            row_sel, col_sel = idx
            if isinstance(row_sel, (int, np.integer)):
                r_arr, _ = _slice_to_index_array(row_sel, self.rows)
                row = self._gather_rows(r_arr)
                row[0, col_sel] = val
                self._scatter_rows(r_arr, row)
                return
            r_idx, _ = _slice_to_index_array(row_sel, self.rows)
            if isinstance(row_sel, slice) or isinstance(col_sel, (slice, int, np.integer)):
                r_1d = r_idx.ravel()
                if r_1d.size == 0:
                    return
                rows = self._gather_rows(r_1d).reshape(*r_idx.shape, self.cols)
                rows[..., col_sel] = val
                self._scatter_rows(r_1d, rows.reshape(len(r_1d), self.cols))
                return
            c_arr = np.asarray(col_sel)
            c_idx = np.flatnonzero(c_arr).astype(np.int64, copy=False) if c_arr.dtype == np.bool_ else c_arr.astype(np.int64, copy=False)
            r_b, c_b = np.broadcast_arrays(r_idx, c_idx)
            uniq_r, inv_r = np.unique(r_b.ravel(), return_inverse=True)
            if uniq_r.size == 0:
                return
            dense_u = self._gather_rows(uniq_r)
            dense_u[inv_r, c_b.ravel()] = np.broadcast_to(np.asarray(val, dtype=np.float32), r_b.shape).ravel()
            self._scatter_rows(uniq_r, dense_u)
            return

        r_idx, is_scalar = _slice_to_index_array(idx, self.rows)
        if is_scalar:
            v_arr = np.broadcast_to(np.asarray(val, dtype=np.float32), (self.cols,)).reshape(1, self.cols)
            self._scatter_rows(r_idx, v_arr)
            return
        if r_idx.ndim == 1:
            self._scatter_rows(r_idx, val)
            return
        flat_r = r_idx.ravel()
        v_arr = np.broadcast_to(np.asarray(val, dtype=np.float32), (*r_idx.shape, self.cols)).reshape(len(flat_r), self.cols)
        self._scatter_rows(flat_r, v_arr)

    def to_packed_dict(self, n: int) -> dict[str, Any]:
        n = int(n)
        if n == 0 or self.cols == 0:
            return {
                "__enc__": "raw_zlib_v1",
                "shape": (n, self.cols),
                "dtype": self.dtype.str,
                "data": b"",
            }
        counts_n = self.counts[:n]
        nnz_total = int(counts_n.sum(dtype=np.uint64))
        bytes_per_nz = 6 if self.idx_u16 else 8
        if nnz_total * bytes_per_nz < (n * self.cols * 4) // 2:
            cols_stream = zlib.compressobj(level=1)
            vals_stream = zlib.compressobj(level=1)
            cols_chunks: list[bytes] = []
            vals_chunks: list[bytes] = []
            ov_keys = {r for r in self.overflow if r < n} if self.overflow else set()
            for s in range(0, n, 65536):
                e = min(n, s + 65536)
                c_chunk = counts_n[s:e]
                c_nnz = int(c_chunk.sum(dtype=np.uint64))
                if c_nnz == 0:
                    continue
                if not ov_keys or not any(s <= r < e for r in ov_keys):
                    sm = np.arange(self.inline_k, dtype=self.idx_dtype)[None, :] < c_chunk[:, None]
                    c_out = np.ascontiguousarray(self.inline_idx[s:e][sm], dtype=self.idx_dtype)
                    v_out = np.ascontiguousarray(self.inline_val[s:e][sm], dtype=np.float32)
                else:
                    offsets = np.zeros((e - s) + 1, dtype=np.int64)
                    np.cumsum(c_chunk, out=offsets[1:])
                    c_out = np.empty((c_nnz,), dtype=self.idx_dtype)
                    v_out = np.empty((c_nnz,), dtype=np.float32)
                    ic = np.minimum(c_chunk, self.inline_k)
                    max_i = int(ic.max())
                    if max_i > 0:
                        slots = np.arange(max_i, dtype=np.int64)[None, :]
                        sm = slots < ic[:, None]
                        flat_dst = (offsets[:-1][:, None] + slots)[sm]
                        inl_r, inl_s = np.nonzero(sm)
                        c_out[flat_dst] = self.inline_idx[s + inl_r, inl_s]
                        v_out[flat_dst] = self.inline_val[s + inl_r, inl_s]
                    for r in ov_keys:
                        if s <= r < e:
                            ov_c, ov_v = self.overflow[r]
                            st = int(offsets[r - s]) + self.inline_k
                            c_out[st : st + len(ov_c)] = ov_c
                            v_out[st : st + len(ov_v)] = ov_v
                cols_chunks.append(cols_stream.compress(c_out.tobytes()))
                vals_chunks.append(vals_stream.compress(v_out.tobytes()))
            cols_chunks.append(cols_stream.flush())
            vals_chunks.append(vals_stream.flush())
            return {
                "__enc__": "csr_zlib_v1",
                "shape": (n, self.cols),
                "idx_dtype": ("u2" if self.idx_u16 else "u4"),
                "counts": zlib.compress(np.ascontiguousarray(counts_n, dtype=self.idx_dtype).tobytes(), level=1),
                "cols": b"".join(cols_chunks),
                "vals": b"".join(vals_chunks),
            }
        raw_stream = zlib.compressobj(level=1)
        raw_chunks: list[bytes] = []
        for s in range(0, n, 16384):
            e = min(n, s + 16384)
            raw_chunks.append(raw_stream.compress(np.ascontiguousarray(self[s:e], dtype=np.float32).tobytes()))
        raw_chunks.append(raw_stream.flush())
        return {
            "__enc__": "raw_zlib_v1",
            "shape": (n, self.cols),
            "dtype": self.dtype.str,
            "data": b"".join(raw_chunks),
        }

    def load_packed_dict(
        self, val: Any, n_raw: int, keep: np.ndarray | None = None, *, start: int = 0,
    ) -> None:
        n_raw = int(n_raw)
        if n_raw == 0:
            _unpack_replay_array(val, (0, self.cols), self.dtype)
            return
        n_keep = len(keep) if keep is not None else n_raw
        dest = slice(start, start + n_keep)
        self.counts[dest] = 0
        if self.inline_k > 0:
            self.inline_idx[dest] = 0
            self.inline_val[dest] = 0.0
        if self.overflow:
            for k_row in [r for r in self.overflow if start <= r < start + n_keep]:
                self.overflow.pop(k_row, None)
        if n_keep == 0:
            if not isinstance(val, np.ndarray):
                _unpack_replay_array(val, (n_raw, self.cols), self.dtype)
            return
        if isinstance(val, dict) and val.get("__enc__") == "csr_zlib_v1":
            if tuple(val.get("shape", ())) != (n_raw, self.cols):
                raise ValueError("Packed replay shape differs from its layout")
            if val.get("idx_dtype") != self.idx_dtype.str[1:]:
                raise ValueError("Invalid sparse replay index dtype")
            counts = np.frombuffer(
                _replay_bytes(val["counts"], n_raw * self.idx_dtype.itemsize),
                dtype=self.idx_dtype,
            )
            if np.any(counts > self.cols):
                raise ValueError("Sparse replay row exceeds the action count")
            nnz = int(counts.sum(dtype=np.uint64))
            indices = np.frombuffer(_replay_bytes(val["cols"], nnz * self.idx_dtype.itemsize), dtype=self.idx_dtype)
            values = np.frombuffer(_replay_bytes(val["vals"], nnz * self.dtype.itemsize), dtype=self.dtype)
            if np.any(indices >= self.cols):
                raise ValueError("Sparse replay index outside the action space")
            offsets = np.zeros((n_raw + 1,), dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            src_rows = np.arange(n_raw, dtype=np.int64) if keep is None else np.asarray(keep, dtype=np.int64)
            sel_counts = counts[src_rows]
            self.counts[dest] = sel_counts
            for d0 in range(0, n_keep, 65536):
                d1 = min(n_keep, d0 + 65536)
                srows = src_rows[d0:d1]
                scounts = sel_counts[d0:d1]
                icounts = np.minimum(scounts, self.inline_k)
                max_c = int(icounts.max()) if len(icounts) else 0
                if max_c > 0 and self.inline_k > 0:
                    slots = np.arange(max_c, dtype=np.int64)[None, :]
                    valid = slots < icounts[:, None]
                    flat_src = (offsets[srows][:, None] + slots)[valid]
                    dst_mask = np.zeros((len(srows), self.inline_k), dtype=np.bool_)
                    dst_mask[:, :max_c] = valid
                    self.inline_idx[start + d0:start + d1][dst_mask] = indices[flat_src]
                    self.inline_val[start + d0:start + d1][dst_mask] = values[flat_src]
                ov_pos = np.flatnonzero(scounts > self.inline_k)
                for p in ov_pos.tolist():
                    sr = int(srows[p])
                    st = int(offsets[sr]) + self.inline_k
                    en = int(offsets[sr + 1])
                    self.overflow[start + d0 + p] = (
                        indices[st:en].astype(self.idx_dtype, copy=True),
                        values[st:en].astype(np.float32, copy=True),
                    )
            return
        dense = _unpack_replay_array(val, (n_raw, self.cols), self.dtype)
        sel = dense[keep] if keep is not None else dense[:n_raw]
        for s in range(0, len(sel), 65536):
            e = min(len(sel), s + 65536)
            self[start + s:start + e] = sel[s:e]


_REPLAY_ARRAY_NAMES = (
    "tokens", "masks", "pi_tgt", "v_tgt", "field_tgt", "has_pi",
    "log_work_tgt", "draw_prob", "score_tgt", "st_v_tgt", "has_opp_pi",
    "surprise_w", "traj_id", "opp_pi_tgt", "intra_tokens", "intra_masks", "intra_pi_tgt", "intra_w",
)
DEFAULT_REPLAY_CHUNK_MAX_ROWS = 262_144


import hashlib
import shutil


def _sha256_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_replay_chunk_file(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


class RootReplayBuffer:
    """Replay buffer for KataGo/Gumbel-AZ root, fast value/field, UOS aux & EWS work targets."""

    def __init__(
        self,
        maxlen: int,
        n_cells: int,
        n_actions: int,
        *,
        store_opp_pi: bool = False,
        store_intra: bool = False,
        window_enabled: bool = False,
        window_r0: float = 0.40,
        window_c: float = 0.0,
        window_beta: float = 0.72,
        window_min: int = 8192,
    ) -> None:
        raw_maxlen = int(maxlen)
        self.n_cells = int(n_cells)
        self.n_actions = int(n_actions)
        self.store_opp_pi = bool(store_opp_pi)
        self.window_enabled = bool(window_enabled)
        self.window_r0 = float(window_r0)
        self.window_c = float(window_c)
        self.window_beta = float(window_beta)
        self.window_min = int(window_min)
        if not math.isfinite(self.window_r0) or self.window_r0 < 0.0:
            raise ValueError(f"window_r0 must be finite and >= 0.0, got {window_r0!r}")
        if self.window_enabled and (not math.isfinite(self.window_beta) or self.window_beta <= 0.0):
            raise ValueError(f"window_beta must be finite and > 0.0 when replay window is enabled, got {window_beta!r}")
        if not self.window_enabled and self.window_c > 0.0 and (not math.isfinite(self.window_beta) or self.window_beta < 0.0):
            raise ValueError(f"window_beta must be finite and >= 0.0 when window_c > 0, got {window_beta!r}")
        self.unbounded = raw_maxlen <= 0
        phys = max(65536, self.window_min) if self.unbounded else raw_maxlen
        self.maxlen = phys
        self.tokens = np.empty((phys, n_cells), dtype=np.uint8)
        self.masks = _PackedBoolMatrix(phys, n_actions)
        self.pi_tgt = _SparsePolicyMatrix(phys, n_actions)
        self.v_tgt = np.empty((phys,), dtype=np.float32)
        self.field_tgt = np.empty((phys, n_cells), dtype=np.uint8)
        self.has_pi = np.ones((phys,), dtype=bool)
        self.log_work_tgt = np.zeros((phys,), dtype=np.float32)
        self.draw_prob = np.zeros((phys,), dtype=np.float32)
        self.score_tgt = np.zeros((phys,), dtype=np.float32)
        self.st_v_tgt = np.zeros((phys,), dtype=np.float32)
        self.surprise_w = np.ones((phys,), dtype=np.float32)
        self.traj_id = np.zeros((phys,), dtype=np.int64)
        self.has_opp_pi = np.zeros((phys,), dtype=bool)
        self.opp_pi_tgt = _SparsePolicyMatrix(phys, n_actions) if store_opp_pi else None
        self.store_intra = bool(store_intra)
        self.intra_tokens = np.zeros((phys, n_cells), dtype=np.uint8) if store_intra else None
        self.intra_masks = _PackedBoolMatrix(phys, n_actions) if store_intra else None
        self.intra_pi_tgt = _SparsePolicyMatrix(phys, n_actions) if store_intra else None
        self.intra_w = np.zeros((phys,), dtype=np.float32) if store_intra else None
        self.size = 0
        self.cursor = 0
        self.total_rows_added = 0
        self._sealed_chunks: list[dict[str, Any]] = []
        self._version: int = 0
        self._frozen_depth: int = 0
        self._sampling_cdf_cache: tuple[int, int, int, int, np.ndarray] | None = None

    @contextlib.contextmanager
    def frozen_sampling_window(self):
        """Cache normalized surprise CDF across repeated draws while buffer contents stay unchanged."""
        self._frozen_depth += 1
        try:
            yield self
        finally:
            self._frozen_depth -= 1
            if self._frozen_depth == 0:
                self._sampling_cdf_cache = None

    def _build_window_cdf(self, start: int, n_pool: int) -> np.ndarray:
        cdf = np.empty(n_pool, dtype=np.float64)
        if start + n_pool <= self.maxlen:
            cdf[:] = self.surprise_w[start : start + n_pool]
        else:
            first = self.maxlen - start
            cdf[:first] = self.surprise_w[start:]
            cdf[first:] = self.surprise_w[: n_pool - first]
        np.clip(cdf, 0.05, 5.0, out=cdf)
        np.cumsum(cdf, out=cdf)
        total = float(cdf[-1])
        if total > 0.0:
            cdf /= total
            cdf[-1] = 1.0
        return cdf

    def _get_window_cdf(self, start: int, n_pool: int) -> np.ndarray:
        if self._frozen_depth > 0:
            sw_id = id(self.surprise_w)
            cache = self._sampling_cdf_cache
            if (
                cache is not None
                and cache[0] == self._version
                and cache[1] == sw_id
                and cache[2] == start
                and cache[3] == n_pool
            ):
                return cache[4]
            cdf = self._build_window_cdf(start, n_pool)
            self._sampling_cdf_cache = (self._version, sw_id, start, n_pool, cdf)
            return cdf
        return self._build_window_cdf(start, n_pool)

    def _raw_window_size(self, n_tot: int) -> int:
        if not self.window_enabled and self.window_c <= 0.0:
            return max(0, int(n_tot))
        w_min = max(1, int(self.window_min))
        if self.window_enabled:
            if n_tot <= w_min:
                return max(0, int(n_tot))
            dyn = int(
                float(w_min)
                + float(self.window_r0)
                * ((float(n_tot) ** self.window_beta) - (float(w_min) ** self.window_beta))
                / (float(self.window_beta) * (float(w_min) ** (self.window_beta - 1.0)))
            )
            return max(w_min, dyn)
        dyn = int(self.window_c * (float(n_tot) ** self.window_beta))
        return max(w_min, dyn)

    def active_window_size(self) -> int:
        """Return effective newest-row sampling window size (`self.size` when power-law window is disabled)."""
        if self.size <= 0:
            return 0
        if not self.window_enabled and self.window_c <= 0.0:
            return int(self.size)
        n_tot = max(int(self.size), int(self.total_rows_added))
        w_min = max(1, int(self.window_min))
        floor = min(int(self.size), w_min)
        return min(int(self.size), max(floor, self._raw_window_size(n_tot)))

    def _resize_physical(self, new_maxlen: int) -> None:
        new_maxlen = max(1, int(new_maxlen))
        if new_maxlen == self.maxlen:
            return
        n = int(self.size)
        if n > 0:
            chrono = (
                np.arange(n, dtype=np.int64)
                if n < self.maxlen
                else (int(self.cursor) + np.arange(n, dtype=np.int64)) % self.maxlen
            )
            n_keep = min(n, new_maxlen)
            keep = chrono[-n_keep:]
        else:
            n_keep = 0
            keep = None
        for name in (
            "tokens",
            "v_tgt",
            "field_tgt",
            "has_pi",
            "log_work_tgt",
            "draw_prob",
            "score_tgt",
            "st_v_tgt",
            "surprise_w",
            "traj_id",
            "has_opp_pi",
            "intra_tokens",
            "intra_w",
        ):
            arr = getattr(self, name, None)
            if arr is None:
                continue
            new_arr = (
                np.ones((new_maxlen, *arr.shape[1:]), dtype=arr.dtype)
                if name in ("has_pi", "surprise_w")
                else np.zeros((new_maxlen, *arr.shape[1:]), dtype=arr.dtype)
            )
            if keep is not None:
                new_arr[:n_keep] = arr[keep]
            setattr(self, name, new_arr)
        for name in ("masks", "pi_tgt", "opp_pi_tgt", "intra_masks", "intra_pi_tgt"):
            mat = getattr(self, name, None)
            if mat is not None:
                setattr(self, name, mat.resize_rows(new_maxlen, keep))
        self.maxlen = new_maxlen
        self.size = int(n_keep)
        self.cursor = int(n_keep % new_maxlen)
        self._version += 1
        self._sampling_cdf_cache = None

    def _ensure_unbounded_capacity(self, n_tot_after: int, incoming_k: int) -> None:
        if not self.unbounded:
            return
        w_need = self._raw_window_size(n_tot_after)
        needed = min(int(n_tot_after), max(int(self.window_min), int(w_need)) + int(incoming_k))
        if needed > self.maxlen:
            self._resize_physical(max(needed, int(self.maxlen * 1.5), 65536))

    def configure_capacity(self, root_buf_cap: int) -> None:
        """Apply runtime capacity changes (`<= 0` selects unbounded dynamic sizing)."""
        cap = int(root_buf_cap)
        if 0 < cap < 16:
            raise ValueError("root_buf_cap must be 0 (auto) or >= 16")
        if cap <= 0:
            self.unbounded = True
            self._ensure_unbounded_capacity(max(int(self.size), int(self.total_rows_added)), 0)
            return
        self.unbounded = False
        if cap != self.maxlen:
            self._resize_physical(cap)

    def add_batch(
        self,
        tokens: np.ndarray,
        masks: np.ndarray,
        pis: np.ndarray,
        vs: np.ndarray,
        fields: np.ndarray,
        has_pi: np.ndarray | None = None,
        log_works: np.ndarray | None = None,
        draw_probs: np.ndarray | None = None,
        scores: np.ndarray | None = None,
        st_vs: np.ndarray | None = None,
        opp_pis: np.ndarray | None = None,
        has_opp_pi: np.ndarray | None = None,
        surprise_ws: np.ndarray | None = None,
        intra_tokens: np.ndarray | None = None,
        intra_masks: np.ndarray | None = None,
        intra_pis: np.ndarray | None = None,
        intra_ws: np.ndarray | None = None,
        traj_id: int | np.ndarray = 0,
    ) -> None:
        k = int(tokens.shape[0])
        if k <= 0:
            return
        self._ensure_unbounded_capacity(int(self.total_rows_added) + k, k)
        self.total_rows_added += k
        hp = np.ones((k,), dtype=bool) if has_pi is None else has_pi.astype(bool, copy=False)
        lw = np.zeros((k,), dtype=np.float32) if log_works is None else log_works.astype(np.float32, copy=False)
        dp = np.zeros((k,), dtype=np.float32) if draw_probs is None else draw_probs.astype(np.float32, copy=False)
        sc = np.zeros((k,), dtype=np.float32) if scores is None else scores.astype(np.float32, copy=False)
        sv = np.zeros((k,), dtype=np.float32) if st_vs is None else st_vs.astype(np.float32, copy=False)
        hop = np.zeros((k,), dtype=bool) if has_opp_pi is None else has_opp_pi.astype(bool, copy=False)
        sw = np.ones((k,), dtype=np.float32) if surprise_ws is None else surprise_ws.astype(np.float32, copy=False)
        iws = np.zeros((k,), dtype=np.float32) if intra_ws is None else intra_ws.astype(np.float32, copy=False)
        tid = np.full((k,), int(traj_id), dtype=np.int64) if np.ndim(traj_id) == 0 else np.asarray(traj_id, dtype=np.int64)

        def _assign(dst_slice: slice, src_slice: slice) -> None:
            self.tokens[dst_slice] = tokens[src_slice]
            self.masks[dst_slice] = masks[src_slice]
            self.pi_tgt[dst_slice] = pis[src_slice]
            self.v_tgt[dst_slice] = vs[src_slice]
            self.field_tgt[dst_slice] = fields[src_slice]
            self.has_pi[dst_slice] = hp[src_slice]
            self.log_work_tgt[dst_slice] = lw[src_slice]
            self.draw_prob[dst_slice] = dp[src_slice]
            self.score_tgt[dst_slice] = sc[src_slice]
            self.st_v_tgt[dst_slice] = sv[src_slice]
            self.has_opp_pi[dst_slice] = hop[src_slice]
            self.surprise_w[dst_slice] = sw[src_slice]
            self.traj_id[dst_slice] = tid[src_slice]
            if self.opp_pi_tgt is not None:
                if opp_pis is not None:
                    self.opp_pi_tgt[dst_slice] = opp_pis[src_slice]
                else:
                    self.opp_pi_tgt[dst_slice] = 0.0
            if self.intra_tokens is not None and self.intra_masks is not None and self.intra_pi_tgt is not None and self.intra_w is not None:
                self.intra_w[dst_slice] = iws[src_slice]
                if intra_tokens is not None and intra_masks is not None and intra_pis is not None:
                    self.intra_tokens[dst_slice] = intra_tokens[src_slice]
                    self.intra_masks[dst_slice] = intra_masks[src_slice]
                    self.intra_pi_tgt[dst_slice] = intra_pis[src_slice]
                else:
                    self.intra_tokens[dst_slice] = 0
                    self.intra_masks[dst_slice] = False
                    self.intra_pi_tgt[dst_slice] = 0.0

        if k >= self.maxlen:
            _assign(slice(None), slice(k - self.maxlen, k))
            self.size = self.maxlen
            self.cursor = 0
            self._version += 1
            self._sampling_cdf_cache = None
            return
        first = min(k, self.maxlen - self.cursor)
        _assign(slice(self.cursor, self.cursor + first), slice(0, first))
        rem = k - first
        if rem > 0:
            _assign(slice(0, rem), slice(first, k))
        self.cursor = (self.cursor + k) % self.maxlen
        self.size = min(self.maxlen, self.size + k)
        self._version += 1
        self._sampling_cdf_cache = None

    def _draw_from_indices(
        self,
        rng: np.random.Generator,
        k_draw: int,
        surprise_frac: float,
        pool: np.ndarray | None = None,
    ) -> np.ndarray:
        if k_draw <= 0 or self.size <= 0:
            return np.empty(0, dtype=np.int64)
        if pool is None:
            use_window = bool(self.window_enabled or self.window_c > 0.0)
            n_pool = self.active_window_size() if use_window else self.size
            if n_pool <= 0:
                return np.empty(0, dtype=np.int64)
            start = (self.cursor - n_pool) % self.maxlen if use_window else 0
            if surprise_frac > 0.0:
                frac = min(1.0, max(0.0, float(surprise_frac)))
                n_surp = int(round(frac * k_draw))
                n_unif = k_draw - n_surp
                if n_surp > 0:
                    cdf = self._get_window_cdf(start, n_pool)
                    rel_s = np.clip(
                        np.searchsorted(cdf, rng.random(n_surp), side="right"),
                        0,
                        n_pool - 1,
                    ).astype(np.int64, copy=False)
                    idx_s = (start + rel_s) % self.maxlen if use_window else rel_s
                else:
                    idx_s = np.empty(0, dtype=np.int64)
                if n_unif > 0:
                    rel_u = rng.integers(0, n_pool, size=n_unif, dtype=np.int64)
                    idx_u = (start + rel_u) % self.maxlen if use_window else rel_u
                else:
                    idx_u = np.empty(0, dtype=np.int64)
                if len(idx_s) > 0 and len(idx_u) > 0:
                    return np.concatenate([idx_s, idx_u])
                return idx_s if len(idx_s) > 0 else idx_u
            rel = rng.integers(0, n_pool, size=k_draw, dtype=np.int64)
            return (start + rel) % self.maxlen if use_window else rel

        n_pool = len(pool)
        if n_pool <= 0:
            return np.empty(0, dtype=np.int64)
        if surprise_frac > 0.0:
            frac = min(1.0, max(0.0, float(surprise_frac)))
            n_surp = int(round(frac * k_draw))
            n_unif = k_draw - n_surp
            if n_surp > 0:
                w = np.clip(self.surprise_w[pool].astype(np.float64), 0.05, 5.0)
                cdf = np.cumsum(w)
                total = float(cdf[-1])
                if total > 0.0:
                    cdf /= total
                    cdf[-1] = 1.0
                    rel_s = np.clip(
                        np.searchsorted(cdf, rng.random(n_surp), side="right"),
                        0,
                        n_pool - 1,
                    ).astype(np.int64, copy=False)
                    idx_s = pool[rel_s]
                else:
                    idx_s = np.empty(0, dtype=np.int64)
            else:
                idx_s = np.empty(0, dtype=np.int64)
            if n_unif > 0:
                rel_u = rng.integers(0, n_pool, size=n_unif, dtype=np.int64)
                idx_u = pool[rel_u]
            else:
                idx_u = np.empty(0, dtype=np.int64)
            if len(idx_s) > 0 and len(idx_u) > 0:
                return np.concatenate([idx_s, idx_u])
            return idx_s if len(idx_s) > 0 else idx_u
        rel = rng.integers(0, n_pool, size=k_draw, dtype=np.int64)
        return pool[rel]

    @staticmethod
    def _split_tids_random(tids: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
        if len(tids) < 2:
            return None
        key0 = int(rng.integers(1, 2**62, dtype=np.int64)) * 2 + 1
        key1 = int(rng.integers(0, 2**63, dtype=np.int64))
        with np.errstate(over="ignore"):
            x = (tids.astype(np.uint64) * np.uint64(key0)) ^ np.uint64(key1)
            x ^= x >> np.uint64(30)
            x *= np.uint64(0xBF58476D1CE4E5B9)
            x ^= x >> np.uint64(27)
            x *= np.uint64(0x94D049BB133111EB)
            x ^= x >> np.uint64(31)
            in_a = (x & np.uint64(1)) == np.uint64(0)
        if bool(in_a.any()) and bool((~in_a).any()):
            return in_a
        uniq_b = np.unique(tids)
        if len(uniq_b) >= 2:
            perm_u = rng.permutation(uniq_b)
            half_u = max(1, len(perm_u) // 2)
            return np.isin(tids, perm_u[:half_u])
        return None

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        d4=None,
        surprise_frac: float = 0.0,
        two_fold_disjoint: bool = False,
        persistent_fold_parity: bool = False,
        exact_size: bool = False,
        _valid_intra_only: bool = False,
    ) -> dict[str, np.ndarray | int | bool]:
        w_eff = self.active_window_size()
        n = batch_size if exact_size else min(batch_size, w_eff)
        idxs = self._draw_from_indices(rng, n, surprise_frac)
        m = int(len(idxs))
        fold_split = n // 2
        folds_disjoint = False
        persistent_ok = False
        sub_half = np.zeros(n, dtype=bool)
        if two_fold_disjoint and n >= 2 and self.size >= 2:
            # Partition drawn batch by traj_id without altering marginal sampling probabilities or surprise mix
            tids_b = self.traj_id[idxs]
            in_f1 = None
            if persistent_fold_parity:
                cand = (tids_b & np.int64(1)) == 0
                if bool(cand.any()) and bool((~cand).any()):
                    in_f1 = cand
                    persistent_ok = True
            if in_f1 is None:
                in_f1 = self._split_tids_random(tids_b, rng)
            if in_f1 is not None:
                idxs = np.concatenate([idxs[in_f1], idxs[~in_f1]])
                fold_split = int(in_f1.sum())
                folds_disjoint = True
                tids_re = self.traj_id[idxs]
                if persistent_fold_parity:
                    s1 = (tids_re[:fold_split] & np.int64(2)) == 0
                    s2 = (tids_re[fold_split:] & np.int64(2)) == 0
                    if bool(s1.any()) and bool((~s1).any()) and bool(s2.any()) and bool((~s2).any()):
                        sub_half[:fold_split] = s1
                        sub_half[fold_split:] = s2
                else:
                    s1 = self._split_tids_random(tids_re[:fold_split], rng)
                    s2 = self._split_tids_random(tids_re[fold_split:], rng)
                    if s1 is not None and s2 is not None:
                        sub_half[:fold_split] = s1
                        sub_half[fold_split:] = s2
            else:
                fold_split = 0
        if d4 is not None:
            gs = rng.integers(0, d4.n_elems, size=m, dtype=np.int64)
            tok_u8 = self.tokens[idxs]
            fld_u8 = self.field_tgt[idxs]
            if m > 0:
                for g in range(1, d4.n_elems):
                    mask_g = gs == g
                    if bool(mask_g.any()):
                        cg = d4.cell_gather[g]
                        tok_u8[mask_g] = tok_u8[mask_g][:, cg]
                        fld_u8[mask_g] = fld_u8[mask_g][:, cg]
            tok = tok_u8.astype(np.int64)
            fld = fld_u8.astype(np.int64)
            msk = self.masks._gather_rows_d4(idxs, gs, d4.act_gather)
            pit = self.pi_tgt._gather_rows_d4(idxs, gs, d4.act_forward)
            opit = (
                self.opp_pi_tgt._gather_rows_d4(idxs, gs, d4.act_forward)
                if self.opp_pi_tgt is not None
                else None
            )
        else:
            tok = self.tokens[idxs].astype(np.int64)
            msk = self.masks[idxs]
            pit = self.pi_tgt[idxs]
            fld = self.field_tgt[idxs].astype(np.int64)
            opit = self.opp_pi_tgt[idxs] if self.opp_pi_tgt is not None else None
        out_b: dict[str, np.ndarray | int | bool] = {
            "tokens": tok,
            "masks": msk,
            "pi_tgt": pit,
            "v_tgt": self.v_tgt[idxs],
            "field_tgt": fld,
            "has_pi": self.has_pi[idxs],
            "log_work_tgt": self.log_work_tgt[idxs],
            "draw_prob": self.draw_prob[idxs],
            "score_tgt": self.score_tgt[idxs],
            "st_v_tgt": self.st_v_tgt[idxs],
            "has_opp_pi": self.has_opp_pi[idxs],
            "traj_ids": self.traj_id[idxs],
            "fold_split": int(fold_split),
            "folds_disjoint": bool(folds_disjoint),
            "persistent_ok": bool(persistent_ok),
            "sub_half": sub_half,
        }
        if opit is not None:
            out_b["opp_pi_tgt"] = opit
        if self.intra_tokens is not None and self.intra_masks is not None and self.intra_pi_tgt is not None and self.intra_w is not None:
            iw = self.intra_w[idxs]
            gs_i = rng.integers(0, d4.n_elems, size=m, dtype=np.int64) if d4 is not None else None
            if _valid_intra_only:
                valid_intra_idx = np.flatnonzero(iw > 0.0)
                out_b["valid_intra_idx"] = valid_intra_idx
                if len(valid_intra_idx) > 0:
                    sub_idxs = idxs[valid_intra_idx]
                    itok_u8 = self.intra_tokens[sub_idxs]
                    if d4 is not None:
                        assert gs_i is not None
                        gs_sub = gs_i[valid_intra_idx]
                        for g in range(1, d4.n_elems):
                            mask_g = gs_sub == g
                            if bool(mask_g.any()):
                                itok_u8[mask_g] = itok_u8[mask_g][:, d4.cell_gather[g]]
                        imsk = self.intra_masks._gather_rows_d4(sub_idxs, gs_sub, d4.act_gather)
                        ipit = self.intra_pi_tgt._gather_rows_d4(sub_idxs, gs_sub, d4.act_forward)
                    else:
                        imsk = self.intra_masks[sub_idxs]
                        ipit = self.intra_pi_tgt[sub_idxs]
                    out_b["_intra_tokens"] = itok_u8.astype(np.int64)
                    out_b["_intra_masks"] = imsk
                    out_b["_intra_pi_tgt"] = ipit
                    out_b["_intra_w"] = iw[valid_intra_idx]
            else:
                itok_u8 = self.intra_tokens[idxs]
                if d4 is not None:
                    assert gs_i is not None
                    if m > 0:
                        for g in range(1, d4.n_elems):
                            mask_g = gs_i == g
                            if bool(mask_g.any()):
                                itok_u8[mask_g] = itok_u8[mask_g][:, d4.cell_gather[g]]
                    imsk = self.intra_masks._gather_rows_d4(idxs, gs_i, d4.act_gather)
                    ipit = self.intra_pi_tgt._gather_rows_d4(idxs, gs_i, d4.act_forward)
                else:
                    imsk = self.intra_masks[idxs]
                    ipit = self.intra_pi_tgt[idxs]
                out_b["intra_tokens"] = itok_u8.astype(np.int64)
                out_b["intra_masks"] = imsk
                out_b["intra_pi_tgt"] = ipit
                out_b["intra_w"] = iw
        return out_b

    def state_dict(self) -> dict:
        """Serialize active replay buffer slices for atomic training resume."""
        n = int(self.size)
        sd: dict = {
            "size": n,
            "cursor": int(self.cursor),
            "maxlen": int(self.maxlen),
            "total_rows_added": int(max(n, self.total_rows_added)),
        }
        for name in _REPLAY_ARRAY_NAMES:
            arr = getattr(self, name, None)
            if arr is not None:
                if isinstance(arr, (_PackedBoolMatrix, _SparsePolicyMatrix)):
                    sd[name] = arr.to_packed_dict(n)
                else:
                    sd[name] = _pack_replay_array(arr[:n])
        return sd

    def export_incremental_chunks(
        self,
        chunks_dir: Path,
        *,
        max_chunk_rows: int = DEFAULT_REPLAY_CHUNK_MAX_ROWS,
    ) -> dict:
        """Write only newly appended immutable replay chunks to `chunks_dir` and return a lightweight manifest."""
        import io as _io

        n = int(self.size)
        m = int(self.maxlen)
        cur = int(self.cursor)
        live_end = int(max(n, self.total_rows_added))
        live_start = live_end - n
        if n <= 0:
            self._sealed_chunks = []
            return {
                "format": "chunked_v1",
                "size": 0,
                "cursor": cur,
                "maxlen": m,
                "total_rows_added": live_end,
                "chunks": [],
            }

        chunks_dir = Path(chunks_dir)
        chunks_dir.mkdir(parents=True, exist_ok=True)

        # Auto-scale chunk size for very large buffers so total chunks stay well below Hub's 32/64 caps.
        step = max(1, int(max_chunk_rows), (m + 15) // 16)
        kept = [
            dict(c)
            for c in self._sealed_chunks
            if int(c["end_row"]) > live_start and (int(c["end_row"]) - int(c["start_row"])) == step
        ]
        contiguous = bool(kept)
        if contiguous:
            if int(kept[0]["start_row"]) > live_start or int(kept[-1]["end_row"]) > live_end:
                contiguous = False
            else:
                for prev, nxt in zip(kept, kept[1:]):
                    if int(prev["end_row"]) != int(nxt["start_row"]):
                        contiguous = False
                        break
        if not contiguous:
            kept = []

        covered_end = int(kept[-1]["end_row"]) if kept else live_start
        base = 0 if n < m else cur
        sealed = list(kept)
        manifest_chunks = list(kept)

        while covered_end < live_end:
            chunk_end = min(live_end, covered_end + step)
            is_full = (chunk_end - covered_end) == step
            o0 = covered_end - live_start
            o1 = chunk_end - live_start
            idxs = (base + np.arange(o0, o1, dtype=np.int64)) % m
            fields: dict[str, Any] = {}
            for name in _REPLAY_ARRAY_NAMES:
                arr = getattr(self, name, None)
                if arr is not None:
                    fields[name] = _pack_replay_array(arr[idxs])
            chunk_payload = {
                "format": "replay_chunk_v1",
                "start_row": int(covered_end),
                "end_row": int(chunk_end),
                "n_rows": int(chunk_end - covered_end),
                "fields": fields,
            }
            buf_io = _io.BytesIO()
            torch.save(chunk_payload, buf_io)
            raw_bytes = buf_io.getvalue()
            chunk_id = hashlib.sha256(raw_bytes).hexdigest()
            dst = chunks_dir / f"{chunk_id}.rc"
            if not dst.is_file():
                tmp_fd, tmp_name = tempfile.mkstemp(dir=str(chunks_dir), prefix=f".{chunk_id[:12]}.", suffix=".rc.tmp")
                try:
                    with os.fdopen(tmp_fd, "wb") as fh:
                        fh.write(raw_bytes)
                        fh.flush()
                    os.replace(tmp_name, dst)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            entry = {"id": chunk_id, "start_row": int(covered_end), "end_row": int(chunk_end)}
            manifest_chunks.append(entry)
            if is_full:
                sealed.append(entry)
            covered_end = chunk_end

        self._sealed_chunks = sealed
        return {
            "format": "chunked_v1",
            "size": n,
            "cursor": cur,
            "maxlen": m,
            "total_rows_added": live_end,
            "chunks": [dict(c) for c in manifest_chunks],
        }

    def load_state_dict(
        self,
        sd: dict,
        *,
        allow_resize: bool = False,
        chunk_paths: dict[str, Path] | None = None,
    ) -> None:
        """Restore serialized replay buffer arrays (monolithic or `chunked_v1`), optionally resizing maxlen."""
        saved_maxlen = int(sd.get("maxlen", self.maxlen))
        n_raw = int(sd.get("size", 0))
        if n_raw < 0 or n_raw > saved_maxlen:
            raise ValueError(
                f"RootReplayBuffer size out of bounds on resume: size={n_raw} vs saved_maxlen={saved_maxlen}"
            )
        self.total_rows_added = max(n_raw, int(sd.get("total_rows_added", n_raw)))
        self._version += 1
        self._sampling_cdf_cache = None
        if self.unbounded:
            w_need = self._raw_window_size(self.total_rows_added)
            phys = max(self.maxlen, n_raw, min(self.total_rows_added, max(int(self.window_min), w_need)))
            if phys != self.maxlen:
                self.size = 0
                self.cursor = 0
                self._resize_physical(phys)
        eff_allow_resize = bool(allow_resize or self.unbounded)

        if sd.get("format") == "chunked_v1":
            if saved_maxlen != self.maxlen and not eff_allow_resize:
                raise ValueError(
                    f"RootReplayBuffer maxlen mismatch on resume: checkpoint={saved_maxlen} vs configured={self.maxlen}"
                )
            if n_raw <= 0:
                self.size = 0
                self.cursor = 0
                self._sealed_chunks = []
                return
            if chunk_paths is None:
                raise ValueError("Chunked replay buffer resume requires chunk_paths")
            chunks_meta = sd.get("chunks")
            if not isinstance(chunks_meta, list) or not chunks_meta:
                raise ValueError("Chunked replay buffer manifest missing chunks")
            live_end = int(self.total_rows_added)
            live_start = live_end - n_raw
            if saved_maxlen != self.maxlen:
                n_keep = min(n_raw, self.maxlen)
                keep_start = live_end - n_keep
                self.size = int(n_keep)
                self.cursor = int(n_keep % max(1, self.maxlen))
                dst_base = 0
            else:
                n_keep = n_raw
                keep_start = live_start
                self.size = int(n_raw)
                self.cursor = int(sd.get("cursor", n_raw)) % max(1, self.maxlen)
                dst_base = 0 if n_raw < self.maxlen else self.cursor

            covered = keep_start
            kept_meta: list[dict[str, Any]] = []
            for entry in chunks_meta:
                cid = str(entry["id"]).lower()
                c_start = int(entry["start_row"])
                c_end = int(entry["end_row"])
                if c_end <= c_start:
                    raise ValueError(f"Invalid replay chunk range: [{c_start}, {c_end})")
                if c_end <= keep_start:
                    continue
                if cid not in chunk_paths:
                    raise FileNotFoundError(f"Missing replay chunk file for id={cid}")
                c_path = Path(chunk_paths[cid])
                chunk = _load_replay_chunk_file(c_path)
                if chunk.get("format") != "replay_chunk_v1":
                    raise ValueError(f"Unsupported replay chunk format: {chunk.get('format')!r}")
                c_n = int(chunk["n_rows"])
                if int(chunk["start_row"]) != c_start or int(chunk["end_row"]) != c_end or c_n != (c_end - c_start):
                    raise ValueError(f"Replay chunk metadata mismatch for id={cid}")
                ov_start = max(c_start, keep_start)
                ov_end = min(c_end, live_end)
                if ov_start != covered:
                    raise ValueError(f"Non-contiguous replay chunks: expected start {covered}, got {ov_start}")
                if ov_start < ov_end:
                    src_lo = ov_start - c_start
                    src_hi = ov_end - c_start
                    dst_o0 = ov_start - keep_start
                    dst_o1 = ov_end - keep_start
                    dst_idxs = (dst_base + np.arange(dst_o0, dst_o1, dtype=np.int64)) % self.maxlen
                    # A chunk spans at most two contiguous slices of the ring.
                    split = min(len(dst_idxs), self.maxlen - int(dst_idxs[0]))
                    src_rows = np.arange(src_lo, src_hi, dtype=np.int64)
                    fields = chunk["fields"]
                    for name in _REPLAY_ARRAY_NAMES:
                        dst = getattr(self, name, None)
                        src_raw = fields.get(name)
                        if dst is not None and src_raw is not None:
                            if isinstance(dst, (_PackedBoolMatrix, _SparsePolicyMatrix)):
                                dst.load_packed_dict(src_raw, c_n, src_rows[:split], start=int(dst_idxs[0]))
                                if split < len(dst_idxs):
                                    dst.load_packed_dict(src_raw, c_n, src_rows[split:])
                            else:
                                src = _unpack_replay_array(src_raw, (c_n, *dst.shape[1:]), dst.dtype)
                                dst[dst_idxs] = src[src_lo:src_hi]
                    covered = ov_end
                    kept_meta.append({"id": cid, "start_row": c_start, "end_row": c_end})
            if covered != live_end:
                raise ValueError(f"Incomplete replay chunks: covered up to {covered}, expected {live_end}")
            self._sealed_chunks = kept_meta
            return

        self._sealed_chunks = []
        if saved_maxlen != self.maxlen:
            if not eff_allow_resize:
                raise ValueError(
                    f"RootReplayBuffer maxlen mismatch on resume: checkpoint={saved_maxlen} vs configured={self.maxlen}"
                )
            if n_raw <= 0:
                self.size = 0
                self.cursor = 0
                return
            if n_raw < saved_maxlen:
                chrono = np.arange(n_raw, dtype=np.int64)
            else:
                saved_cur = int(sd.get("cursor", 0)) % max(1, saved_maxlen)
                chrono = (saved_cur + np.arange(n_raw, dtype=np.int64)) % saved_maxlen
            n_keep = min(n_raw, self.maxlen)
            keep = chrono[-n_keep:]
            self.size = int(n_keep)
            self.cursor = int(n_keep % max(1, self.maxlen))
            for name in _REPLAY_ARRAY_NAMES:
                dst = getattr(self, name, None)
                src_raw = sd.get(name)
                if dst is not None and src_raw is not None:
                    if isinstance(dst, (_PackedBoolMatrix, _SparsePolicyMatrix)):
                        dst.load_packed_dict(src_raw, n_raw, keep=keep)
                    else:
                        src = _unpack_replay_array(src_raw, (n_raw, *dst.shape[1:]), dst.dtype)
                        dst[:n_keep] = src[keep]
            return
        n = n_raw
        self.size = n
        self.cursor = int(sd.get("cursor", n)) % max(1, self.maxlen)
        if n <= 0:
            return
        for name in _REPLAY_ARRAY_NAMES:
            dst = getattr(self, name, None)
            src_raw = sd.get(name)
            if dst is not None and src_raw is not None:
                if isinstance(dst, (_PackedBoolMatrix, _SparsePolicyMatrix)):
                    dst.load_packed_dict(src_raw, n_raw, keep=None)
                else:
                    src = _unpack_replay_array(src_raw, (n_raw, *dst.shape[1:]), dst.dtype)
                    dst[:n] = src[:n]


def _trunk_grad_norm_scoped(loss_t: torch.Tensor, params: list[torch.Tensor], *, retain_graph: bool) -> float:
    if not loss_t.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss_t, params, retain_graph=retain_graph, allow_unused=True)
    sq = 0.0
    for g in grads:
        if g is not None:
            v = g.detach().float()
            sq += float((v * v).sum().item())
    return float(sq ** 0.5)


def _to_device(val: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        if val.device == device:
            return val
        return val.to(device, non_blocking=(device.type == "cuda" and val.is_pinned()))
    return torch.from_numpy(val).to(device)


def _count_true_cpu(arr: np.ndarray | torch.Tensor) -> int:
    if isinstance(arr, np.ndarray):
        return int(np.count_nonzero(arr))
    if arr.device.type == "cpu":
        return int(arr.count_nonzero().item())
    return int(arr.sum().item())


def _stage_train_batch(
    b: dict,
    *,
    cfg: PBBVWConfig,
    use_field: bool,
    pin_memory: bool,
) -> dict:
    """Convert sampled replay batch into CPU (optionally pinned) tensors with precomputed CPU counts/indices."""
    def _to_cpu_tensor(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        return t.pin_memory() if pin_memory else t

    has_pi_np = b["has_pi"]
    n_has_pi = int(np.count_nonzero(has_pi_np))
    has_any_pi = n_has_pi > 0
    staged: dict[str, Any] = {
        "tokens": _to_cpu_tensor(b["tokens"]),
        "masks": _to_cpu_tensor(b["masks"]),
        "pi_tgt": _to_cpu_tensor(b["pi_tgt"]),
        "v_tgt": _to_cpu_tensor(b["v_tgt"]),
        "has_pi": _to_cpu_tensor(has_pi_np),
        "n_has_pi": n_has_pi,
        "has_any_pi": has_any_pi,
        "fold_split": int(b.get("fold_split", 0)),
        "folds_disjoint": bool(b.get("folds_disjoint", False)),
        "persistent_ok": bool(b.get("persistent_ok", False)),
        "sub_half": b.get("sub_half"),
    }
    if cfg.value_bins == 3:
        staged["draw_prob"] = _to_cpu_tensor(b["draw_prob"])
    if use_field:
        staged["field_tgt"] = _to_cpu_tensor(b["field_tgt"])
        sub_half_raw = b.get("sub_half")
        w_np = (
            _build_sub_half_weights_np(sub_half_raw, int(staged["fold_split"]))
            if isinstance(sub_half_raw, np.ndarray)
            else None
        )
        staged["_sub_half_w"] = _to_cpu_tensor(w_np) if w_np is not None else None
    if cfg.use_ews_flow and cfg.ews_weight > 0.0 and has_any_pi:
        staged["log_work_tgt"] = _to_cpu_tensor(b["log_work_tgt"])
    if cfg.enable_aux_heads:
        if cfg.score_loss_weight > 0.0:
            staged["score_tgt"] = _to_cpu_tensor(b["score_tgt"])
        if cfg.st_value_weight > 0.0:
            staged["st_v_tgt"] = _to_cpu_tensor(b["st_v_tgt"])
        if cfg.opp_policy_weight > 0.0 and "opp_pi_tgt" in b:
            has_opp_np = b["has_opp_pi"]
            n_has_opp = int(np.count_nonzero(has_opp_np))
            staged["n_has_opp"] = n_has_opp
            if n_has_opp > 0:
                staged["has_opp_pi"] = _to_cpu_tensor(has_opp_np)
                staged["opp_pi_tgt"] = _to_cpu_tensor(b["opp_pi_tgt"])
    if cfg.intra_tree_policy and "valid_intra_idx" in b:
        valid_intra_idx = b["valid_intra_idx"]
        staged["valid_intra_idx"] = valid_intra_idx
        if len(valid_intra_idx) > 0:
            staged["_intra_tokens"] = _to_cpu_tensor(b["_intra_tokens"])
            staged["_intra_masks"] = _to_cpu_tensor(b["_intra_masks"])
            staged["_intra_pi_tgt"] = _to_cpu_tensor(b["_intra_pi_tgt"])
            staged["_intra_w"] = _to_cpu_tensor(b["_intra_w"])
    elif cfg.intra_tree_policy and "intra_w" in b:
        valid_intra_idx = np.flatnonzero(b["intra_w"] > 0.0)
        staged["valid_intra_idx"] = valid_intra_idx
        if len(valid_intra_idx) > 0:
            staged["_intra_tokens"] = _to_cpu_tensor(b["intra_tokens"][valid_intra_idx])
            staged["_intra_masks"] = _to_cpu_tensor(b["intra_masks"][valid_intra_idx])
            staged["_intra_pi_tgt"] = _to_cpu_tensor(b["intra_pi_tgt"][valid_intra_idx])
            staged["_intra_w"] = _to_cpu_tensor(b["intra_w"][valid_intra_idx])
    return staged


def _iter_prefetched_train_batches(
    buf: RootReplayBuffer,
    *,
    batch_size: int,
    rng: np.random.Generator,
    n_steps: int,
    d4,
    cfg: PBBVWConfig,
    use_field: bool,
    use_two_fold: bool,
    exact_size: bool,
    pin_memory: bool,
    queue_depth: int = 2,
):
    """Yield sampled & staged batches from a single background thread with bounded pinned buffers."""
    q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=max(1, int(queue_depth)))
    stop_event = threading.Event()
    total_steps = max(0, int(n_steps))

    def _put(item: tuple[str, Any]) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker() -> None:
        try:
            for _ in range(total_steps):
                if stop_event.is_set():
                    return
                raw_b = buf.sample(
                    batch_size,
                    rng,
                    d4=d4,
                    surprise_frac=cfg.policy_surprise_weight,
                    two_fold_disjoint=use_two_fold,
                    persistent_fold_parity=False,
                    exact_size=exact_size,
                    _valid_intra_only=bool(cfg.intra_tree_policy),
                )
                staged = _stage_train_batch(
                    raw_b,
                    cfg=cfg,
                    use_field=use_field,
                    pin_memory=pin_memory,
                )
                if not _put(("batch", staged)):
                    return
            _put(("done", None))
        except BaseException as exc:
            _put(("error", exc))

    worker = threading.Thread(target=_worker, name="replay-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = q.get()
            if kind == "batch":
                yield payload
            elif kind == "done":
                break
            else:
                raise payload
    finally:
        stop_event.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        worker.join()


def compute_root_losses(
    out_b: dict[str, torch.Tensor],
    batch: dict,
    cfg: PBBVWConfig,
    device: torch.device,
    *,
    msk_b: torch.Tensor | None = None,
    has_pi_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Compute value loss, masked policy CE, and weighted main root loss from one forward pass."""
    if msk_b is None:
        msk_b = _to_device(batch["masks"], device)
    pi_b = _to_device(batch["pi_tgt"], device)
    v_b = _to_device(batch["v_tgt"], device)
    if has_pi_b is None:
        has_pi_b = _to_device(batch["has_pi"], device)
    if cfg.value_bins == 3 and "v_logits" in out_b:
        v_loss = wdl_value_loss(out_b["v_logits"], v_b, draw_prob=_to_device(batch["draw_prob"], device))
    elif cfg.value_bins > 0 and "v_logits" in out_b:
        v_loss = hl_gauss_loss(out_b["v_logits"], v_b)
    else:
        v_loss = F.huber_loss(out_b["v"], v_b, delta=cfg.huber_delta)
    if "n_has_pi" in batch:
        n_has_pi = int(batch["n_has_pi"])
    elif "has_any_pi" in batch and not bool(batch["has_any_pi"]):
        n_has_pi = 0
    else:
        n_has_pi = _count_true_cpu(batch["has_pi"])
    has_any_pi = n_has_pi > 0
    if has_any_pi:
        ce_pi = -(pi_b * out_b["log_pi"].masked_fill(~msk_b, 0.0)).sum(dim=-1)
        if n_has_pi == int(ce_pi.shape[0]):
            pi_loss = ce_pi.mean()
        else:
            pi_loss = torch.where(has_pi_b, ce_pi, ce_pi.new_zeros(())).sum() / float(n_has_pi)
    else:
        pi_loss = v_loss.new_zeros(())
    main_loss = cfg.value_loss_weight * v_loss + pi_loss
    return main_loss, v_loss, pi_loss, has_any_pi


@torch.no_grad()
def _measure_replay_sample(
    model: BoardTransformer,
    cfg: PBBVWConfig,
    buf: RootReplayBuffer,
    idx: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    tau: float,
    *,
    fresh: bool,
) -> dict[str, float | int]:
    was_training = model.training
    try:
        model.eval()
        tokens = _to_device(buf.tokens[idx].astype(np.int64), device)
        masks = _to_device(buf.masks[idx], device)
        pi_tgt = _to_device(buf.pi_tgt[idx], device)
        has_pi = buf.has_pi[idx]
        has_pi_t = _to_device(has_pi, device)
        n_has_pi = int(np.count_nonzero(has_pi))
        rng_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices), torch.autocast(
            device.type, dtype=amp_dtype, enabled=amp_dtype is not None,
        ):
            if model.is_v2_arch and model.cond_mode not in ("manual_8bucket", "sc_clora"):
                h, _ = model.forward_v2_trunk(tokens, use_outer_compile=False)
                out = model.forward_train_heads(h, masks, tau=tau, policy_only=not fresh)
            else:
                out = model(tokens, masks, tau=tau)

        metrics = {}
        if n_has_pi:
            log_pi = out["log_pi"]
            hit = log_pi.argmax(dim=-1) == pi_tgt.argmax(dim=-1)
            valid = (torch.isfinite(log_pi).all(dim=-1) | ~has_pi_t).all()
            metrics["fresh_policy_top1" if fresh else "policy_top1"] = torch.where(
                valid, (hit & has_pi_t).sum() / n_has_pi, torch.nan,
            )
        if fresh:
            batch = {
                "pi_tgt": pi_tgt, "v_tgt": buf.v_tgt[idx], "n_has_pi": n_has_pi,
                "draw_prob": buf.draw_prob[idx],
            }
            _, v_loss, pi_loss, _ = compute_root_losses(
                out, batch, cfg, device, msk_b=masks, has_pi_b=has_pi_t,
            )
            if n_has_pi:
                metrics["fresh_loss_policy"] = pi_loss
            metrics["fresh_loss_value"] = v_loss
            if cfg.value_bins == 3:
                # The terminal score margin has the outcome's sign from the current player's view.
                # The WDL logits are ordered loss, draw, win.
                logits = out["v_logits"]
                margin = _to_device(buf.score_tgt[idx], device)
                valid = torch.isfinite(logits).all() & torch.isfinite(margin).all()
                metrics["fresh_value_accuracy"] = torch.where(
                    valid, (logits.argmax(dim=-1) - 1 == margin.sign()).float().mean(), torch.nan,
                )
        values = torch.stack(list(metrics.values())).tolist() if metrics else []
        result = {k: v for k, v in zip(metrics, values) if math.isfinite(v) and v >= 0.0}
        if fresh:
            result["fresh_positions"] = int(idx.size)
        return result
    except Exception as exc:
        print(f"[training metrics] replay sample skipped ({type(exc).__name__})", flush=True)
        return {}
    finally:
        model.train(was_training)


class InterfaceGradTracker:
    """Tracks `st_rcos` orthogonal projection telemetry, cross-batch `rho_null`, and EMA state."""

    def __init__(self, d_model: int) -> None:
        self.steps = 0
        self.cross_cos_steps = 0
        self.rho_null_steps = 0
        self.rho_null_hd_steps = 0
        self.skipped_steps = 0
        self.rho_sum = 0.0
        self.rho_matched_sum = 0.0
        self.cross_cos_sum = 0.0
        self.rho_null_sum = 0.0
        self.rho_null_hd_sum = 0.0
        self.cos_pf_sum = 0.0
        self.ratio_sum = 0.0
        self.priv_ce_sum = 0.0
        self.ema_state: dict[str, float] = {}
        self.prev_fold_dirs: dict[str, torch.Tensor] = {}
        self.rho_null_iso = float(1.0 / (math.sqrt(2.0 * float(d_model)) * math.sqrt(2.0 * math.pi)))

    def record_step(
        self,
        hook_metrics: dict[str, float],
        priv_ce: float | None,
        pending_ema: dict[str, float],
        pending_fold_dirs: dict[str, torch.Tensor],
        step_ok: bool,
    ) -> None:
        if priv_ce is None:
            return
        if not (step_ok and hook_metrics.get("finite", 0.0) > 0.5 and math.isfinite(priv_ce)):
            self.skipped_steps += 1
            return
        if pending_ema:
            self.ema_state.update(pending_ema)
        if pending_fold_dirs:
            self.prev_fold_dirs.update(pending_fold_dirs)
        self.steps += 1
        rho_step = float(hook_metrics.get("rho", 0.0))
        self.rho_sum += rho_step
        self.cos_pf_sum += float(hook_metrics.get("cos_pf", 0.0))
        self.ratio_sum += float(hook_metrics.get("ratio", 0.0))
        self.priv_ce_sum += priv_ce
        if hook_metrics.get("cross_cos_valid", 0.0) > 0.5:
            self.cross_cos_steps += 1
            self.cross_cos_sum += float(hook_metrics.get("cross_cos", 0.0))
        if hook_metrics.get("rho_null_valid", 0.0) > 0.5:
            self.rho_null_steps += 1
            self.rho_null_sum += float(hook_metrics.get("rho_null", 0.0))
            self.rho_matched_sum += rho_step
        if hook_metrics.get("rho_null_halfdiff_valid", 0.0) > 0.5:
            self.rho_null_hd_steps += 1
            self.rho_null_hd_sum += float(hook_metrics.get("rho_null_halfdiff", 0.0))

    def summary(self) -> dict[str, float | int]:
        return {
            "iface_steps": int(self.steps),
            "iface_cross_cos_steps": int(self.cross_cos_steps),
            "iface_rho_null_steps": int(self.rho_null_steps),
            "iface_rho_null_hd_steps": int(self.rho_null_hd_steps),
            "iface_skipped_steps": int(self.skipped_steps),
            "iface_rho_mean": (self.rho_sum / self.steps) if self.steps > 0 else 0.0,
            "iface_cross_cos_mean": (self.cross_cos_sum / self.cross_cos_steps) if self.cross_cos_steps > 0 else 0.0,
            "iface_rho_null_mean": (self.rho_null_sum / self.rho_null_steps) if self.rho_null_steps > 0 else 0.0,
            "iface_rho_null_halfdiff_mean": (self.rho_null_hd_sum / self.rho_null_hd_steps) if self.rho_null_hd_steps > 0 else 0.0,
            "iface_rho_excess_mean": float((self.rho_matched_sum - self.rho_null_sum) / self.rho_null_steps) if self.rho_null_steps > 0 else 0.0,
            "iface_rho_null_iso": float(self.rho_null_iso),
            "iface_cos_pf_mean": (self.cos_pf_sum / self.steps) if self.steps > 0 else 0.0,
            "iface_ratio_mean": (self.ratio_sum / self.steps) if self.steps > 0 else 0.0,
            "field_priv_ce_mean": (self.priv_ce_sum / self.steps) if self.steps > 0 else 0.0,
        }

    def state_dict(self) -> dict:
        return {
            "iface_steps": int(self.steps),
            "iface_cross_cos_steps": int(self.cross_cos_steps),
            "iface_rho_null_steps": int(self.rho_null_steps),
            "iface_rho_null_hd_steps": int(self.rho_null_hd_steps),
            "iface_skipped_steps": int(self.skipped_steps),
            "iface_rho_sum": float(self.rho_sum),
            "iface_rho_matched_sum": float(self.rho_matched_sum),
            "iface_cross_cos_sum": float(self.cross_cos_sum),
            "iface_rho_null_sum": float(self.rho_null_sum),
            "iface_rho_null_hd_sum": float(self.rho_null_hd_sum),
            "iface_cos_pf_sum": float(self.cos_pf_sum),
            "iface_ratio_sum": float(self.ratio_sum),
            "field_priv_ce_sum": float(self.priv_ce_sum),
            "iface_ema_state": {str(k): float(v) for k, v in self.ema_state.items()} if self.ema_state else None,
            "prev_fold_dirs": {str(k): v.detach().cpu() for k, v in self.prev_fold_dirs.items()} if self.prev_fold_dirs else None,
        }

    def load_state_dict(self, ck: dict, device: torch.device) -> None:
        self.steps = int(ck.get("iface_steps", 0))
        self.cross_cos_steps = int(ck.get("iface_cross_cos_steps", self.steps))
        self.rho_null_steps = int(ck.get("iface_rho_null_steps", 0))
        self.rho_null_hd_steps = int(ck.get("iface_rho_null_hd_steps", 0))
        self.skipped_steps = int(ck.get("iface_skipped_steps", 0))
        self.rho_sum = float(ck.get("iface_rho_sum", 0.0))
        self.rho_matched_sum = float(ck.get("iface_rho_matched_sum", self.rho_sum))
        self.cross_cos_sum = float(ck.get("iface_cross_cos_sum", 0.0))
        self.rho_null_sum = float(ck.get("iface_rho_null_sum", 0.0))
        self.rho_null_hd_sum = float(ck.get("iface_rho_null_hd_sum", 0.0))
        self.cos_pf_sum = float(ck.get("iface_cos_pf_sum", 0.0))
        self.ratio_sum = float(ck.get("iface_ratio_sum", 0.0))
        self.priv_ce_sum = float(ck.get("field_priv_ce_sum", 0.0))
        if isinstance(ck.get("iface_ema_state"), dict):
            self.ema_state = {str(k): float(v) for k, v in ck["iface_ema_state"].items()}
        if isinstance(ck.get("prev_fold_dirs"), dict):
            self.prev_fold_dirs = {
                str(k): t.to(device=device, dtype=torch.float32).clone()
                for k, t in ck["prev_fold_dirs"].items()
            }


class FlopLedger:
    """Depth-exact FLOP accounting across variable-depth loop training and search evaluation."""

    def __init__(self, fwd_flops: float, fwd_flops_by_iters: dict[int, float]) -> None:
        self.fwd_flops = float(fwd_flops)
        self.fwd_flops_by_iters = dict(fwd_flops_by_iters)
        self.cum_eval_flops_total = 0.0
        self.train_fwd_flops_total = 0.0

    @classmethod
    def for_model(cls, model: BoardTransformer, game: Game, cfg: PBBVWConfig) -> FlopLedger:
        by_it: dict[int, float] = {}
        is_loop = cfg.arch in _LOOP_ARCHS
        if is_loop:
            sched_depths = [max(1, int(x)) for _, ds in cfg.loop_train_schedule for x in ds]
            extra_depths = [
                max(1, int(d))
                for d in (cfg.adaptive_loop_root_iters, cfg.adaptive_loop_leaf_iters)
                if d is not None
            ]
            depths = sorted({
                max(1, int(cfg.loop_mid_iters)),
                *(max(1, int(x)) for x in cfg.loop_train_iters),
                *sched_depths,
                *extra_depths,
            })
            for d_it in depths:
                by_it[d_it] = estimate_fwd_flops_per_state(model, game, n_iters=d_it)
        fwd = by_it.get(
            int(cfg.loop_mid_iters),
            estimate_fwd_flops_per_state(model, game, n_iters=cfg.loop_mid_iters if is_loop else None),
        )
        return cls(fwd, by_it)

    def record_evals(self, n_evals: int, n_iters: int | None = None) -> None:
        per_state = self.fwd_flops_by_iters.get(int(n_iters), self.fwd_flops) if n_iters is not None else self.fwd_flops
        self.cum_eval_flops_total += float(n_evals) * float(per_state)

    def record_train_rows(self, n_rows: int, step_n_iters: int | None) -> None:
        per_state = self.fwd_flops_by_iters.get(int(step_n_iters), self.fwd_flops) if step_n_iters is not None else self.fwd_flops
        self.train_fwd_flops_total += float(n_rows) * float(per_state)

    def total_petaflops(self) -> float:
        return float((self.cum_eval_flops_total + 3.0 * self.train_fwd_flops_total) / 1e15)

    def state_dict(self) -> dict[str, float]:
        return {
            "cum_eval_flops_total": float(self.cum_eval_flops_total),
            "train_fwd_flops_total": float(self.train_fwd_flops_total),
        }

    def load_state_dict(self, ck: dict, *, fallback_evals: int, fallback_train_rows: int) -> None:
        self.cum_eval_flops_total = float(ck["cum_eval_flops_total"]) if "cum_eval_flops_total" in ck else float(fallback_evals) * self.fwd_flops
        self.train_fwd_flops_total = float(ck["train_fwd_flops_total"]) if "train_fwd_flops_total" in ck else float(fallback_train_rows) * self.fwd_flops


def _extract_intra_tensors(
    b: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Extract valid non-zero-weight intra-tree rows on `device`, or None when empty."""
    if "valid_intra_idx" in b:
        k_valid = int(len(b["valid_intra_idx"]))
        if k_valid == 0:
            return None
        return (
            _to_device(b["_intra_tokens"], device),
            _to_device(b["_intra_masks"], device),
            _to_device(b["_intra_pi_tgt"], device),
            _to_device(b["_intra_w"], device),
            k_valid,
        )
    iw_raw = b["intra_w"]
    if isinstance(iw_raw, np.ndarray):
        valid_idx = np.flatnonzero(iw_raw > 0.0)
        k_valid = int(len(valid_idx))
        if k_valid == 0:
            return None
        return (
            torch.from_numpy(np.ascontiguousarray(b["intra_tokens"][valid_idx])).to(device),
            torch.from_numpy(np.ascontiguousarray(b["intra_masks"][valid_idx])).to(device),
            torch.from_numpy(np.ascontiguousarray(b["intra_pi_tgt"][valid_idx])).to(device),
            torch.from_numpy(np.ascontiguousarray(iw_raw[valid_idx])).to(device),
            k_valid,
        )
    iw_t = _to_device(iw_raw, device)
    valid_i = iw_t > 0.0
    if not bool(valid_i.any().item()):
        return None
    itok_b = _to_device(b["intra_tokens"], device)[valid_i]
    imsk_b = _to_device(b["intra_masks"], device)[valid_i]
    ipi_b = _to_device(b["intra_pi_tgt"], device)[valid_i]
    iw_valid = iw_t[valid_i]
    return itok_b, imsk_b, ipi_b, iw_valid, int(itok_b.shape[0])


def _resolve_sub_half_weights(
    b: dict,
    fold_split: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, np.ndarray | torch.Tensor | None]:
    """Resolve precomputed FP32 `sub_half_w` on `device` or raw GPU `sub_half` fallback."""
    if "_sub_half_w" in b:
        sh_w_raw = b["_sub_half_w"]
        return (_to_device(sh_w_raw, device) if sh_w_raw is not None else None), None
    sh_raw = b.get("sub_half")
    if isinstance(sh_raw, np.ndarray):
        w_np = _build_sub_half_weights_np(sh_raw, fold_split)
        return (torch.from_numpy(w_np).to(device) if w_np is not None else None), None
    if isinstance(sh_raw, torch.Tensor) and sh_raw.device.type == "cpu":
        w_np = _build_sub_half_weights_np(sh_raw.detach().numpy(), fold_split)
        return (torch.from_numpy(w_np).to(device) if w_np is not None else None), None
    return None, sh_raw


class _CompiledTrainSuite:
    """Compiled training callables (`mode='default'`) for stem+trunk, root/intra heads, and private field head."""

    def __init__(self, model: BoardTransformer, cfg: PBBVWConfig, *, need_field_logits: bool) -> None:
        self.model = model
        self.cfg = cfg
        self.need_field_logits = bool(need_field_logits)

        def _trunk_iface(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h, h_z = model.forward_v2_trunk(tokens, return_interface=True, use_outer_compile=False)
            assert h_z is not None
            return h, h_z.detach().float()

        def _trunk_plain(tokens: torch.Tensor) -> torch.Tensor:
            h, _ = model.forward_v2_trunk(tokens, return_interface=False, use_outer_compile=False)
            return h

        def _root_heads_loss(
            h_root: torch.Tensor,
            msk_b: torch.Tensor,
            pi_b: torch.Tensor,
            v_b: torch.Tensor,
            draw_b: torch.Tensor | None,
            has_pi_b: torch.Tensor,
            tau_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
            out = model.forward_train_heads(
                h_root,
                msk_b,
                tau=tau_t,
                policy_only=False,
                need_field_logits=self.need_field_logits,
            )
            if cfg.value_bins == 3 and "v_logits" in out:
                v_loss = wdl_value_loss(out["v_logits"], v_b, draw_prob=draw_b)
            elif cfg.value_bins > 0 and "v_logits" in out:
                v_loss = hl_gauss_loss(out["v_logits"], v_b)
            else:
                v_loss = F.huber_loss(out["v"], v_b, delta=cfg.huber_delta)
            ce_pi = -(pi_b * out["log_pi"].masked_fill(~msk_b, 0.0)).sum(dim=-1)
            valid_f = has_pi_b.to(torch.float32)
            n_valid = valid_f.sum()
            pi_loss = torch.where(
                n_valid > 0.0,
                torch.where(has_pi_b, ce_pi, ce_pi.new_zeros(())).sum() / n_valid.clamp_min(1.0),
                v_loss.new_zeros(()),
            )
            main_loss = cfg.value_loss_weight * v_loss + pi_loss
            return main_loss, v_loss.detach().float(), pi_loss.detach().float(), out.get("field_logits")

        def _intra_heads_loss(
            h_intra: torch.Tensor,
            imsk_b: torch.Tensor,
            ipi_b: torch.Tensor,
            iw_valid: torch.Tensor,
            inv_root_bsz_t: torch.Tensor,
            tau_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_i = model.forward_train_heads(h_intra, imsk_b, tau=tau_t, policy_only=True)
            ce_i = -(ipi_b * out_i["log_pi"].masked_fill(~imsk_b, 0.0)).sum(dim=-1)
            intra_loss = (iw_valid * ce_i).sum() * inv_root_bsz_t
            return intra_loss, intra_loss.detach().float()

        self.trunk_iface = torch.compile(_trunk_iface, mode="default")
        self.trunk_plain = torch.compile(_trunk_plain, mode="default")
        self.root_heads = torch.compile(_root_heads_loss, mode="default")
        self.intra_heads = torch.compile(_intra_heads_loss, mode="default")
        self.priv_field = torch.compile(_private_field_forward_and_grad, mode="default")


class _FullStepCUDAGraphRunner:
    """Full-step hardware CUDA Graph runner (`forward + heads + hook + backward + grad_clip`)."""

    def __init__(
        self,
        *,
        suite: _CompiledTrainSuite,
        model: BoardTransformer,
        cfg: PBBVWConfig,
        device: torch.device,
        amp_dtype: torch.dtype,
        is_iface_mode: bool,
        use_field: bool,
        non_field_params: list[torch.Tensor],
        field_head_params: list[torch.Tensor],
        iface_tracker: InterfaceGradTracker,
    ) -> None:
        self.suite = suite
        self.model = model
        self.cfg = cfg
        self.device = device
        self.amp_dtype = amp_dtype
        self.is_iface_mode = is_iface_mode
        self.use_field = use_field
        self.non_field_params = non_field_params
        self.field_head_params = field_head_params
        self.iface_tracker = iface_tracker
        self.trainable_params = [p for p in model.parameters() if p.requires_grad]
        self._active_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._grad_buffers: list[torch.Tensor] = []
        self._pool = torch.cuda.graph_pool_handle()
        self._pool_reserved_bytes: int = 0
        self._cap_stream = torch.cuda.Stream(device=device)
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._buf_shape: tuple[int, int, int] | None = None

        d = int(model.d_model)
        # Single 12-float scalar upload buffer: [tau, fld_w, fold_split, folds_ok, has_shw, has_prev_dirs,
        # ema_cos, has_ema_cos, ema_null, has_ema_null, ema_hd, has_ema_hd]
        self._cpu_scalars = torch.zeros((12,), dtype=torch.float32).pin_memory()
        self._s_scalars = torch.zeros((12,), dtype=torch.float32, device=device)
        self._s_prev_ua1 = torch.zeros((d,), dtype=torch.float32, device=device)
        self._s_prev_ua2 = torch.zeros((d,), dtype=torch.float32, device=device)

    @staticmethod
    def _copy_into(dst: torch.Tensor, src_raw: np.ndarray | torch.Tensor) -> None:
        if isinstance(src_raw, np.ndarray):
            dst.copy_(torch.from_numpy(np.ascontiguousarray(src_raw)))
        elif src_raw.device == dst.device:
            dst.copy_(src_raw)
        else:
            dst.copy_(src_raw, non_blocking=(dst.is_cuda and src_raw.is_pinned()))

    @staticmethod
    def _select_intra_bucket(root_bsz: int, k_valid: int) -> int:
        # PyTorch CUDA Graph private pools cannot share memory across distinct graph captures;
        # keep only {0, root_bsz} instead of splitting into mid/full buckets that double private VRAM.
        return 0 if k_valid <= 0 else int(root_bsz)

    def ensure_grad_buffers(self) -> None:
        if self._active_pairs is not None:
            for p, gbuf in self._active_pairs:
                if p.grad is not gbuf:
                    p.grad = gbuf

    def zero_grad_buffers(self) -> None:
        self.ensure_grad_buffers()
        if self._grad_buffers:
            torch._foreach_zero_(self._grad_buffers)

    def _init_static_bufs(self, root_bsz: int, n_cells: int, n_actions: int) -> None:
        dev = self.device
        d = int(self.model.d_model)
        self._s_tok = torch.zeros((root_bsz, n_cells), dtype=torch.long, device=dev)
        self._s_msk = torch.ones((root_bsz, n_actions), dtype=torch.bool, device=dev)
        self._s_pi = torch.zeros((root_bsz, n_actions), dtype=torch.float32, device=dev)
        self._s_has_pi = torch.ones((root_bsz,), dtype=torch.bool, device=dev)
        self._s_v = torch.zeros((root_bsz,), dtype=torch.float32, device=dev)
        self._s_draw = torch.zeros((root_bsz,), dtype=torch.float32, device=dev) if self.cfg.value_bins == 3 else None
        self._s_fld = torch.zeros((root_bsz, n_cells), dtype=torch.long, device=dev) if self.use_field else None
        self._s_shw = torch.zeros((root_bsz,), dtype=torch.float32, device=dev)
        self._s_row_idx = torch.arange(root_bsz, dtype=torch.float32, device=dev).unsqueeze(1)
        self._s_inv_root_bsz = torch.full((), 1.0 / float(root_bsz), dtype=torch.float32, device=dev)
        self._s_itok = torch.zeros((root_bsz, n_cells), dtype=torch.long, device=dev)
        self._s_imsk = torch.ones((root_bsz, n_actions), dtype=torch.bool, device=dev)
        self._s_ipi = torch.zeros((root_bsz, n_actions), dtype=torch.float32, device=dev)
        self._s_iw = torch.zeros((root_bsz,), dtype=torch.float32, device=dev)
        packed_len = (19 if self.use_field else 7) if self.is_iface_mode else 6
        self._out_packed = torch.zeros((packed_len,), dtype=torch.float32, device=dev)
        self._out_ua1 = torch.zeros((d,), dtype=torch.float32, device=dev) if (self.is_iface_mode and self.use_field) else None
        self._out_ua2 = torch.zeros((d,), dtype=torch.float32, device=dev) if (self.is_iface_mode and self.use_field) else None
        self._buf_shape = (root_bsz, n_cells, n_actions)

    def _run_body(self, root_bsz: int, intra_bucket: int, *, zero_grads: bool) -> None:
        dev = self.device
        if zero_grads and self._grad_buffers:
            torch._foreach_zero_(self._grad_buffers)
        dh: dict[str, Any] = {}
        hook_handle = None
        fld_loss_priv: torch.Tensor | None = None
        tau_t = self._s_scalars[0]
        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
            if self.is_iface_mode:
                h_root, h_z_det = self.suite.trunk_iface(self._s_tok)
            else:
                h_root = self.suite.trunk_plain(self._s_tok)
                h_z_det = None
            main_loss, v_loss_t, pi_loss_t, fld_logits = self.suite.root_heads(
                h_root, self._s_msk, self._s_pi, self._s_v, self._s_draw, self._s_has_pi, tau_t,
            )
        loss = main_loss
        if self.use_field:
            assert self._s_fld is not None
            if self.is_iface_mode:
                fld_loss_priv, f_cells = self.suite.priv_field(
                    h_root[:, 1:, :], self._s_fld, self.model.field_head,
                )
                fold1_mask = self._s_row_idx < self._s_scalars[2]
                folds_valid_t = self._s_scalars[3] > 0.5
                has_shw_t = self._s_scalars[4] > 0.5
                has_prev_dirs_t = self._s_scalars[5] > 0.5
                ema_bufs = {
                    "cos": (self._s_scalars[6], self._s_scalars[7] > 0.5),
                    "null_cos": (self._s_scalars[8], self._s_scalars[9] > 0.5),
                    "null_cos_hd": (self._s_scalars[10], self._s_scalars[11] > 0.5),
                }
                hook_handle = h_root.register_hook(
                    _make_interface_grad_hook(
                        f_cells=f_cells,
                        h_z_det=h_z_det,
                        fold_split=0,
                        folds_disjoint=True,
                        balance_mode=self.cfg.field_balance_mode,
                        fixed_rho=float(self.cfg.field_grad_target),
                        metrics_out={},
                        sub_half_w=self._s_shw,
                        ema_beta=float(self.cfg.field_balance_ema),
                        deferred_out=dh,
                        prev_fold_dirs_bufs=(self._s_prev_ua1, self._s_prev_ua2, has_prev_dirs_t),
                        ema_state_bufs=ema_bufs,
                        fold_mask_bufs=(fold1_mask, folds_valid_t, has_shw_t),
                    )
                )
            else:
                assert fld_logits is not None
                ce_f = F.cross_entropy(
                    fld_logits.reshape(-1, 3), self._s_fld.reshape(-1), reduction="none",
                ).reshape(root_bsz, -1)
                fld_loss = ce_f.sum(dim=-1).mean() if self.cfg.field_reduction == "sum" else ce_f.mean()
                loss = loss + self._s_scalars[1] * fld_loss

        root_loss_t = loss.detach().float()
        priv_t = fld_loss_priv.detach().float() if (self.is_iface_mode and fld_loss_priv is not None) else root_loss_t.new_zeros(())
        bwd_loss = (loss + fld_loss_priv) if fld_loss_priv is not None else loss
        try:
            bwd_loss.backward()
        finally:
            if hook_handle is not None:
                hook_handle.remove()
        del h_root, h_z_det

        if intra_bucket > 0:
            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                h_intra = self.suite.trunk_plain(self._s_itok[:intra_bucket])
                intra_loss, intra_t = self.suite.intra_heads(
                    h_intra,
                    self._s_imsk[:intra_bucket],
                    self._s_ipi[:intra_bucket],
                    self._s_iw[:intra_bucket],
                    self._s_inv_root_bsz,
                    tau_t,
                )
            intra_loss.backward()
            del h_intra
        else:
            intra_t = root_loss_t.new_zeros(())

        if self.is_iface_mode:
            norm_nf = torch.nn.utils.clip_grad_norm_(self.non_field_params, 1.0, foreach=True)
            norm_f = torch.nn.utils.clip_grad_norm_(self.field_head_params, 1.0, foreach=True)
            base_vec = torch.stack((
                root_loss_t, pi_loss_t, v_loss_t, intra_t, priv_t,
                norm_nf.detach().to(device=dev, dtype=torch.float32),
                norm_f.detach().to(device=dev, dtype=torch.float32),
            ))
            packed_hook_t = dh.get("packed_hook")
            packed_out = (
                torch.cat((base_vec, packed_hook_t.to(device=dev, dtype=torch.float32)), dim=0)
                if packed_hook_t is not None
                else base_vec
            )
            self._out_packed.copy_(packed_out)
            if self._out_ua1 is not None and self._out_ua2 is not None:
                c1, c2 = dh.get("cand_u_a1"), dh.get("cand_u_a2")
                if c1 is not None and c2 is not None:
                    self._out_ua1.copy_(c1)
                    self._out_ua2.copy_(c2)
            return

        norm_all = torch.nn.utils.clip_grad_norm_(self.trainable_params, 1.0, foreach=True)
        self._out_packed.copy_(torch.stack((
            root_loss_t, pi_loss_t, v_loss_t, intra_t, priv_t,
            norm_all.detach().to(device=dev, dtype=torch.float32),
        )))

    def _capture_graph(self, root_bsz: int, intra_bucket: int) -> torch.cuda.CUDAGraph:
        cur_stream = torch.cuda.current_stream(self.device)
        self._cap_stream.wait_stream(cur_stream)
        try:
            with torch.cuda.stream(self._cap_stream):
                if self._active_pairs is None:
                    self.model.zero_grad(set_to_none=True)
                    self._run_body(root_bsz, intra_bucket, zero_grads=False)
                    cur_stream.wait_stream(self._cap_stream)
                    self._active_pairs = [(p, p.grad) for p in self.trainable_params if p.grad is not None]
                    self._grad_buffers = [g for _, g in self._active_pairs]
                    self._cap_stream.wait_stream(cur_stream)
                else:
                    self.ensure_grad_buffers()
                for _ in range(3):
                    self._run_body(root_bsz, intra_bucket, zero_grads=True)
            cur_stream.wait_stream(self._cap_stream)
            # Return global warmup blocks to CUDA before capturing into the non-coalescable private pool.
            torch.cuda.empty_cache()
            reserved_before = int(torch.cuda.memory_reserved(self.device))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool, stream=self._cap_stream):
                self._run_body(root_bsz, intra_bucket, zero_grads=True)
            cur_stream.wait_stream(self._cap_stream)
            reserved_after = int(torch.cuda.memory_reserved(self.device))
            self._pool_reserved_bytes += max(0, reserved_after - reserved_before)
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            min_headroom_b = max(2 * (1024 ** 3), int(total_b) // 8)
            if total_b > 0 and self._pool_reserved_bytes > int(total_b) // 4 and int(free_b) < min_headroom_b:
                pool_bytes = self._pool_reserved_bytes
                self._graphs.clear()
                self._pool = torch.cuda.graph_pool_handle()
                self._pool_reserved_bytes = 0
                del g
                raise torch.cuda.OutOfMemoryError(
                    f"CUDA Graph private pool ({pool_bytes} B) leaves insufficient free VRAM "
                    f"({free_b} B < {min_headroom_b} B)"
                )
        finally:
            cur_stream.wait_stream(self._cap_stream)
        self._graphs[intra_bucket] = g
        return g

    def try_run_step(
        self,
        b: dict,
        tau_m: float,
        field_weight_val: float,
        hook_metrics: dict[str, float],
        pending_ema: dict[str, float],
        pending_fold_dirs: dict[str, torch.Tensor],
    ) -> tuple[float, float, float, float, float | None, bool, float, int, int] | None:
        tok_raw = b["tokens"]
        root_bsz, n_cells = int(tok_raw.shape[0]), int(tok_raw.shape[1])
        expected_bsz = int(self.cfg.node_batch_size + self.cfg.td_batch_size)
        if root_bsz <= 0 or root_bsz != expected_bsz:
            return None
        n_has_pi = int(b["n_has_pi"]) if "n_has_pi" in b else _count_true_cpu(b["has_pi"])
        if n_has_pi <= 0:
            return None

        fold_split = int(b.get("fold_split", 0))
        folds_disjoint = bool(b.get("folds_disjoint", False))
        shw_src: np.ndarray | torch.Tensor | None = None
        if self.use_field and self.is_iface_mode:
            if "_sub_half_w" in b:
                shw_src = b["_sub_half_w"]
            else:
                sh_raw = b.get("sub_half")
                if isinstance(sh_raw, np.ndarray):
                    shw_src = _build_sub_half_weights_np(sh_raw, fold_split)
                elif isinstance(sh_raw, torch.Tensor) and sh_raw.device.type == "cpu":
                    shw_src = _build_sub_half_weights_np(sh_raw.detach().numpy(), fold_split)
                elif sh_raw is not None:
                    return None

        itok_src = imsk_src = ipi_src = iw_src = None
        k_valid = 0
        if self.cfg.intra_tree_policy:
            if "valid_intra_idx" in b:
                k_valid = int(len(b["valid_intra_idx"]))
                if k_valid > 0:
                    itok_src, imsk_src, ipi_src, iw_src = (
                        b["_intra_tokens"], b["_intra_masks"], b["_intra_pi_tgt"], b["_intra_w"],
                    )
            elif "intra_w" in b:
                extracted = _extract_intra_tensors(b, self.device)
                if extracted is not None:
                    itok_src, imsk_src, ipi_src, iw_src, k_valid = extracted
        if k_valid > root_bsz:
            return None
        intra_bucket = self._select_intra_bucket(root_bsz, k_valid)

        msk_raw = b["masks"]
        n_actions = int(msk_raw.shape[1])
        if self._buf_shape != (root_bsz, n_cells, n_actions):
            self._graphs.clear()
            self._pool = torch.cuda.graph_pool_handle()
            self._pool_reserved_bytes = 0
            self._init_static_bufs(root_bsz, n_cells, n_actions)

        self._copy_into(self._s_tok, tok_raw)
        self._copy_into(self._s_msk, msk_raw)
        self._copy_into(self._s_pi, b["pi_tgt"])
        self._copy_into(self._s_has_pi, b["has_pi"])
        self._copy_into(self._s_v, b["v_tgt"])
        if self._s_draw is not None:
            self._copy_into(self._s_draw, b["draw_prob"])
        if self._s_fld is not None:
            self._copy_into(self._s_fld, b["field_tgt"])
        has_shw = bool(shw_src is not None and int(shw_src.shape[0]) == root_bsz)
        if has_shw and shw_src is not None:
            self._copy_into(self._s_shw, shw_src)
        else:
            self._s_shw.zero_()

        if intra_bucket > 0 and itok_src is not None:
            assert imsk_src is not None and ipi_src is not None and iw_src is not None
            self._copy_into(self._s_itok[:k_valid], itok_src)
            self._copy_into(self._s_imsk[:k_valid], imsk_src)
            self._copy_into(self._s_ipi[:k_valid], ipi_src)
            self._copy_into(self._s_iw[:k_valid], iw_src)
            if k_valid < intra_bucket:
                pad_n = intra_bucket - k_valid
                self._s_itok[k_valid:intra_bucket].copy_(self._s_itok[:1].expand(pad_n, -1))
                self._s_imsk[k_valid:intra_bucket].copy_(self._s_imsk[:1].expand(pad_n, -1))
                self._s_ipi[k_valid:intra_bucket].zero_()
                self._s_iw[k_valid:intra_bucket].zero_()

        folds_ok = bool(folds_disjoint and (0 < fold_split < root_bsz))
        pdirs = self.iface_tracker.prev_fold_dirs
        has_prev_dirs = bool("u_a1" in pdirs and "u_a2" in pdirs)
        if has_prev_dirs:
            self._s_prev_ua1.copy_(pdirs["u_a1"])
            self._s_prev_ua2.copy_(pdirs["u_a2"])
        ema = self.iface_tracker.ema_state
        cs = self._cpu_scalars.numpy()
        cs[0] = float(tau_m)
        cs[1] = float(field_weight_val)
        cs[2] = float(fold_split) if folds_ok else 0.0
        cs[3] = 1.0 if folds_ok else 0.0
        cs[4] = 1.0 if has_shw else 0.0
        cs[5] = 1.0 if has_prev_dirs else 0.0
        cs[6] = float(ema.get("cos", 0.0))
        cs[7] = 1.0 if "cos" in ema else 0.0
        cs[8] = float(ema.get("null_cos", 0.0))
        cs[9] = 1.0 if "null_cos" in ema else 0.0
        cs[10] = float(ema.get("null_cos_hd", 0.0))
        cs[11] = 1.0 if "null_cos_hd" in ema else 0.0
        self._s_scalars.copy_(self._cpu_scalars, non_blocking=True)
        self.ensure_grad_buffers()

        g = self._graphs.get(intra_bucket)
        if g is None:
            g = self._capture_graph(root_bsz, intra_bucket)

        count_inference(root_bsz)
        if intra_bucket > 0:
            count_inference(intra_bucket)
        g.replay()

        packed_vals = self._out_packed.cpu().tolist()
        if self.is_iface_mode:
            root_loss_val, pi_loss_val, v_loss_val, intra_loss_val, priv_ce_raw, nf_val, f_val = packed_vals[:7]
            if len(packed_vals) > 7:
                _unpack_interface_hook_state(
                    packed_vals[7:],
                    balance_mode=self.cfg.field_balance_mode,
                    metrics_out=hook_metrics,
                    pending_ema_out=pending_ema,
                    pending_fold_dirs_out=pending_fold_dirs,
                    cand_u_a1=self._out_ua1,
                    cand_u_a2=self._out_ua2,
                )
            grads_finite = bool(math.isfinite(nf_val) and math.isfinite(f_val))
            grad_norm_val = math.hypot(nf_val, f_val)
            priv_ce_val = float(priv_ce_raw) if self.use_field else None
        else:
            root_loss_val, pi_loss_val, v_loss_val, intra_loss_val, _, norm_val = packed_vals[:6]
            grads_finite = bool(math.isfinite(norm_val))
            grad_norm_val = float(norm_val)
            priv_ce_val = None
        return (
            float(root_loss_val),
            float(pi_loss_val),
            float(v_loss_val),
            float(intra_loss_val),
            priv_ce_val,
            grads_finite,
            grad_norm_val,
            root_bsz,
            k_valid,
        )


class _GumbelStepRunner:
    """Executes one split-backward root+intra step and isolated gradient-ratio diagnostics."""

    def __init__(
        self,
        *,
        model: BoardTransformer,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        cfg: PBBVWConfig,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        use_scaler: bool,
        is_iface_mode: bool,
        use_field: bool,
        trunk_params: list[torch.Tensor],
        non_field_params: list[torch.Tensor],
        field_head_params: list[torch.Tensor],
        iface_tracker: InterfaceGradTracker,
        flop_ledger: FlopLedger,
        auto_grad_checkpoint: bool = False,
    ) -> None:
        self.auto_grad_checkpoint = auto_grad_checkpoint
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.cfg = cfg
        self.device = device
        self.amp_dtype = amp_dtype
        self.use_scaler = use_scaler
        self.is_iface_mode = is_iface_mode
        self.use_field = use_field
        self.trunk_params = trunk_params
        self.non_field_params = non_field_params
        self.field_head_params = field_head_params
        self.iface_tracker = iface_tracker
        self.flop_ledger = flop_ledger
        self.field_eff_weight: float | None = None if cfg.field_balance_mode == "grad_norm" else float(cfg.field_weight)
        self.field_balance_step = 0
        self.train_steps_by_iters: dict[int, int] = {}
        self.attempted_steps_by_iters: dict[int, int] = {}
        self.skipped_nonfinite_steps: int = 0
        self.train_root_rows: int = 0
        self.train_intra_rows: int = 0
        self.last_policy_loss: float = 0.0
        self.last_value_loss: float = 0.0
        self.last_grad_norm = None

        self._tf32_capable = False
        self._compiled_suite: _CompiledTrainSuite | None = None
        self._can_cudagraph = False
        self._cg_runner: _FullStepCUDAGraphRunner | None = None
        self._cg_disabled = False
        if device.type == "cuda":
            try:
                major, _ = torch.cuda.get_device_capability(device)
                self._tf32_capable = int(major) >= 8
                total_mem = int(torch.cuda.get_device_properties(device).total_memory)
            except Exception:
                major, total_mem = 0, 0
            can_full_compile = (
                bool(cfg.compile_train)
                and int(major) >= 7
                and hasattr(torch, "compile")
                and model.is_v2_arch
                and cfg.arch not in _LOOP_ARCHS
                and not model.use_grad_checkpoint
                and model.cond_mode not in ("manual_8bucket", "sc_clora")
                and not cfg.use_ews_flow
                and not cfg.enable_aux_heads
            )
            if can_full_compile:
                need_fld_logits = bool(use_field and not is_iface_mode)
                self._compiled_suite = _CompiledTrainSuite(model, cfg, need_field_logits=need_fld_logits)
                self._can_cudagraph = bool(
                    int(major) >= 8
                    and total_mem >= 15 * (1024 ** 3)
                    and not use_scaler
                    and amp_dtype in (torch.float16, torch.bfloat16)
                    and not (use_field and not is_iface_mode and cfg.field_balance_mode == "grad_norm")
                )

    def _backward_root(
        self,
        b: dict,
        step_n_iters: int | None,
        tau_m: float,
        hook_metrics: dict[str, float],
        pending_ema: dict[str, float],
        pending_fold_dirs: dict[str, torch.Tensor],
        deferred_hook: dict[str, Any] | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        tok_b = _to_device(b["tokens"], self.device)
        msk_b = _to_device(b["masks"], self.device)
        has_pi_b = _to_device(b["has_pi"], self.device)
        root_bsz = int(tok_b.shape[0])
        n_has_pi_root = int(b["n_has_pi"]) if "n_has_pi" in b else _count_true_cpu(b["has_pi"])

        suite = self._compiled_suite if not self.model.use_grad_checkpoint else None
        if suite is not None and step_n_iters is None and n_has_pi_root > 0:
            count_inference(root_bsz)
            pi_b = _to_device(b["pi_tgt"], self.device)
            v_b = _to_device(b["v_tgt"], self.device)
            draw_b = _to_device(b["draw_prob"], self.device) if self.cfg.value_bins == 3 else None
            tau_t = torch.full((), float(tau_m), device=self.device, dtype=torch.float32)
            ac_ctx = (
                torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
                if self.amp_dtype in (torch.float16, torch.bfloat16)
                else contextlib.nullcontext()
            )
            with ac_ctx:
                if self.is_iface_mode:
                    h_root, h_z_det = suite.trunk_iface(tok_b)
                else:
                    h_root = suite.trunk_plain(tok_b)
                    h_z_det = None
                main_loss, v_loss, pi_loss, fld_logits = suite.root_heads(
                    h_root, msk_b, pi_b, v_b, draw_b, has_pi_b, tau_t,
                )
            out_b: dict[str, Any] = {"h": h_root}
            if h_z_det is not None:
                out_b["h_z"] = h_z_det
            if fld_logits is not None:
                out_b["field_logits"] = fld_logits
            has_any_pi = True
        elif (
            self.model.is_v2_arch
            and self.model.cond_mode not in ("manual_8bucket", "sc_clora")
        ):
            count_inference(root_bsz)
            need_fld = bool(self.use_field and not self.is_iface_mode)
            need_wk = bool(self.cfg.use_ews_flow and self.cfg.ews_weight > 0.0)
            need_ax = bool(self.cfg.enable_aux_heads)
            ac_ctx = (
                torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
                if self.amp_dtype in (torch.float16, torch.bfloat16)
                else contextlib.nullcontext()
            )
            with ac_ctx:
                h_root, h_z = self.model.forward_v2_trunk(
                    tok_b, return_interface=self.is_iface_mode, n_iters=step_n_iters, use_outer_compile=True,
                )
                out_b = self.model.forward_train_heads(
                    h_root, msk_b, tau=tau_m, policy_only=False,
                    need_field_logits=need_fld, need_work=need_wk, need_aux=need_ax,
                )
            if self.is_iface_mode:
                out_b["h"] = h_root
                if h_z is not None:
                    out_b["h_z"] = h_z
            main_loss, v_loss, pi_loss, has_any_pi = compute_root_losses(
                out_b, b, self.cfg, self.device, msk_b=msk_b, has_pi_b=has_pi_b,
            )
        else:
            out_b = _forward_model(
                self.model, tok_b, msk_b, tau=tau_m, amp_dtype=self.amp_dtype,
                return_interface=self.is_iface_mode, n_iters=step_n_iters,
            )
            main_loss, v_loss, pi_loss, has_any_pi = compute_root_losses(
                out_b, b, self.cfg, self.device, msk_b=msk_b, has_pi_b=has_pi_b,
            )
        loss = main_loss
        fld_loss_priv: torch.Tensor | None = None
        hook_handle = None
        if self.use_field:
            fld_b = _to_device(b["field_tgt"], self.device)
            if self.is_iface_mode:
                if suite is not None and step_n_iters is None:
                    fld_loss_priv, f_cells = suite.priv_field(out_b["h"][:, 1:, :], fld_b, self.model.field_head)
                else:
                    fld_loss_priv, f_cells = _private_field_forward_and_grad(
                        out_b["h"][:, 1:, :], fld_b, self.model.field_head,
                    )
                fold_split = int(b.get("fold_split", 0))
                sub_half_w_dev, sub_half_pass = _resolve_sub_half_weights(b, fold_split, self.device)
                hook_handle = out_b["h"].register_hook(
                    _make_interface_grad_hook(
                        f_cells=f_cells,
                        h_z_det=out_b["h_z"].detach().float() if "h_z" in out_b else None,
                        fold_split=fold_split,
                        folds_disjoint=bool(b.get("folds_disjoint", False)),
                        balance_mode=self.cfg.field_balance_mode,
                        fixed_rho=float(self.cfg.field_grad_target),
                        metrics_out=hook_metrics,
                        sub_half=sub_half_pass,
                        sub_half_w=sub_half_w_dev,
                        ema_state=self.iface_tracker.ema_state,
                        ema_beta=float(self.cfg.field_balance_ema),
                        persistent_ok=bool(b.get("persistent_ok", False)),
                        pending_ema_out=pending_ema,
                        prev_fold_dirs=self.iface_tracker.prev_fold_dirs,
                        pending_fold_dirs_out=pending_fold_dirs,
                        deferred_out=deferred_hook,
                    )
                )
            else:
                ce_f = F.cross_entropy(out_b["field_logits"].reshape(-1, 3), fld_b.reshape(-1), reduction="none").reshape(root_bsz, -1)
                if self.cfg.field_balance_mode == "grad_norm":
                    fld_loss = ce_f.mean()
                    if self.field_eff_weight is None or (self.field_balance_step % max(1, int(self.cfg.field_balance_every)) == 0):
                        g_main = _trunk_grad_norm_scoped(main_loss, self.trunk_params, retain_graph=True)
                        g_fld = _trunk_grad_norm_scoped(fld_loss, self.trunk_params, retain_graph=True)
                        if math.isfinite(g_main) and math.isfinite(g_fld) and g_main > 1e-12 and g_fld > 1e-12:
                            target_w = min(20.0, max(1e-4, float(self.cfg.field_grad_target) * (g_main / g_fld)))
                            if self.field_eff_weight is None:
                                self.field_eff_weight = target_w
                            else:
                                beta = min(0.99, max(0.0, float(self.cfg.field_balance_ema)))
                                self.field_eff_weight = min(20.0, max(1e-4, math.exp(beta * math.log(self.field_eff_weight) + (1.0 - beta) * math.log(target_w))))
                        elif self.field_eff_weight is None:
                            self.field_eff_weight = max(1e-4, float(self.cfg.field_weight) if self.cfg.field_weight > 0.0 else 0.1)
                    self.field_balance_step += 1
                    loss = loss + float(self.field_eff_weight) * fld_loss
                else:
                    fld_loss = ce_f.sum(dim=-1).mean() if self.cfg.field_reduction == "sum" else ce_f.mean()
                    loss = loss + self.cfg.field_weight * fld_loss

        if self.cfg.use_ews_flow and self.cfg.ews_weight > 0.0 and "log_work" in out_b and has_any_pi:
            lw_b = _to_device(b["log_work_tgt"], self.device)
            n_has_pi = int(b["n_has_pi"]) if "n_has_pi" in b else _count_true_cpu(b["has_pi"])
            if n_has_pi == root_bsz:
                ews_loss = F.huber_loss(out_b["log_work"], lw_b, delta=0.5)
            else:
                huber_all = F.huber_loss(out_b["log_work"], lw_b, delta=0.5, reduction="none")
                ews_loss = torch.where(has_pi_b, huber_all, huber_all.new_zeros(())).sum() / float(n_has_pi)
            loss = loss + self.cfg.ews_weight * ews_loss
        if self.cfg.enable_aux_heads:
            if self.cfg.score_loss_weight > 0.0 and "score_logits" in out_b:
                sc_b = _to_device(b["score_tgt"], self.device)
                loss = loss + self.cfg.score_loss_weight * (hl_gauss_loss(out_b["score_logits"], sc_b) + 2.0 * F.huber_loss(out_b["score_mean"], sc_b, delta=0.25))
            if self.cfg.st_value_weight > 0.0 and "st_v_logits" in out_b:
                loss = loss + self.cfg.st_value_weight * wdl_value_loss(out_b["st_v_logits"], _to_device(b["st_v_tgt"], self.device))
            if self.cfg.opp_policy_weight > 0.0 and "opp_pi_logits" in out_b and "opp_pi_tgt" in b:
                n_has_opp = int(b["n_has_opp"]) if "n_has_opp" in b else _count_true_cpu(b["has_opp_pi"])
                if n_has_opp > 0:
                    has_opp_b = _to_device(b["has_opp_pi"], self.device)
                    opp_log_p = F.log_softmax(out_b["opp_pi_logits"], dim=-1)
                    opp_pi_b = _to_device(b["opp_pi_tgt"], self.device)
                    ce_opp = -(opp_pi_b * opp_log_p).sum(dim=-1)
                    if n_has_opp == root_bsz:
                        opp_loss = ce_opp.mean()
                    else:
                        opp_loss = torch.where(has_opp_b, ce_opp, ce_opp.new_zeros(())).sum() / float(n_has_opp)
                    loss = loss + self.cfg.opp_policy_weight * opp_loss

        root_loss_t = loss.detach().float()
        pi_loss_t = pi_loss.detach().float()
        v_loss_t = v_loss.detach().float()
        priv_ce_t = fld_loss_priv.detach().float() if (self.is_iface_mode and fld_loss_priv is not None) else None
        backward_loss = (loss + fld_loss_priv) if fld_loss_priv is not None else loss
        try:
            self.scaler.scale(backward_loss).backward()
        finally:
            if hook_handle is not None:
                hook_handle.remove()
        return root_bsz, root_loss_t, pi_loss_t, v_loss_t, priv_ce_t

    def _resolve_intra_n_iters(self, step_n_iters: int | None) -> int | None:
        """Return actual generator loop depth for intra-tree non-root nodes."""
        if self.cfg.arch not in _LOOP_ARCHS:
            return None
        if self.cfg.adaptive_loop_leaf_iters is not None:
            return max(1, int(self.cfg.adaptive_loop_leaf_iters))
        return step_n_iters

    def _resolve_root_diag_n_iters(self) -> int | None:
        if self.cfg.arch not in _LOOP_ARCHS:
            return None
        if self.cfg.adaptive_loop_root_iters is not None:
            return max(1, int(self.cfg.adaptive_loop_root_iters))
        return max(1, int(self.cfg.loop_mid_iters))

    def _backward_intra(
        self,
        b: dict,
        intra_n_iters: int | None,
        tau_m: float,
        root_bsz: int,
    ) -> tuple[torch.Tensor | None, int]:
        if not (self.cfg.intra_tree_policy and ("valid_intra_idx" in b or "intra_w" in b)):
            return None, 0
        extracted = _extract_intra_tensors(b, self.device)
        if extracted is None:
            return None, 0
        itok_b, imsk_b, ipi_b, iw_valid, k_valid = extracted

        suite = self._compiled_suite if not self.model.use_grad_checkpoint else None
        has_compiled_outer = getattr(self.model, "_compiled_train_outer", None) is not None
        if (suite is not None or has_compiled_outer) and 0 < k_valid < root_bsz:
            bucket_size = min(root_bsz, ((k_valid + 63) // 64) * 64)
            pad = bucket_size - k_valid
            if pad > 0:
                itok_b = torch.cat((itok_b, itok_b[:1].expand(pad, -1)), dim=0)
                imsk_b = torch.cat((imsk_b, imsk_b[:1].expand(pad, -1)), dim=0)
                ipi_b = torch.cat((ipi_b, ipi_b.new_zeros((pad, ipi_b.shape[1]))), dim=0)
                iw_valid = torch.cat((iw_valid, iw_valid.new_zeros((pad,))), dim=0)

        if suite is not None and intra_n_iters is None:
            count_inference(itok_b.shape[0])
            tau_t = torch.full((), float(tau_m), device=self.device, dtype=torch.float32)
            inv_root_t = torch.full((), 1.0 / float(root_bsz), device=self.device, dtype=torch.float32)
            ac_ctx = (
                torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
                if self.amp_dtype in (torch.float16, torch.bfloat16)
                else contextlib.nullcontext()
            )
            with ac_ctx:
                h_intra = suite.trunk_plain(itok_b)
                intra_loss, intra_loss_t = suite.intra_heads(
                    h_intra, imsk_b, ipi_b, iw_valid, inv_root_t, tau_t,
                )
        elif (
            self.model.is_v2_arch
            and self.model.cond_mode not in ("manual_8bucket", "sc_clora")
        ):
            count_inference(itok_b.shape[0])
            ac_ctx = (
                torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
                if self.amp_dtype in (torch.float16, torch.bfloat16)
                else contextlib.nullcontext()
            )
            with ac_ctx:
                h_intra, _ = self.model.forward_v2_trunk(
                    itok_b, return_interface=False, n_iters=intra_n_iters, use_outer_compile=True,
                )
                out_i = self.model.forward_train_heads(h_intra, imsk_b, tau=tau_m, policy_only=True)
            ce_i = -(ipi_b * out_i["log_pi"].masked_fill(~imsk_b, 0.0)).sum(dim=-1)
            intra_loss = (iw_valid * ce_i).sum() / float(root_bsz)
            intra_loss_t = intra_loss.detach().float()
        else:
            out_i = _forward_model(self.model, itok_b, imsk_b, tau=tau_m, amp_dtype=self.amp_dtype, n_iters=intra_n_iters)
            ce_i = -(ipi_b * out_i["log_pi"].masked_fill(~imsk_b, 0.0)).sum(dim=-1)
            intra_loss = (iw_valid * ce_i).sum() / float(root_bsz)
            intra_loss_t = intra_loss.detach().float()
        self.scaler.scale(intra_loss).backward()
        return intra_loss_t, k_valid

    def train_step(
        self,
        b: dict,
        rng: np.random.Generator,
        tau_m: float,
        *,
        round_idx: int = 0,
        loop_depth_rng: np.random.Generator | None = None,
    ) -> tuple[float, int, bool]:
        prev_tf32_m: bool | None = None
        prev_tf32_c: bool | None = None
        prev_matmul_prec: str | None = None
        if self._tf32_capable:
            prev_matmul_prec = torch.get_float32_matmul_precision()
            prev_tf32_m = bool(torch.backends.cuda.matmul.allow_tf32)
            prev_tf32_c = bool(torch.backends.cudnn.allow_tf32)
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        try:
            return self._train_step_inner(
                b, rng, tau_m, round_idx=round_idx, loop_depth_rng=loop_depth_rng,
            )
        finally:
            if prev_tf32_m is not None and prev_tf32_c is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_m
                torch.backends.cudnn.allow_tf32 = prev_tf32_c
            if prev_matmul_prec is not None:
                torch.set_float32_matmul_precision(prev_matmul_prec)

    def _train_step_inner(
        self,
        b: dict,
        rng: np.random.Generator,
        tau_m: float,
        *,
        round_idx: int = 0,
        loop_depth_rng: np.random.Generator | None = None,
    ) -> tuple[float, int, bool]:
        step_n_iters: int | None = None
        if self.cfg.arch in _LOOP_ARCHS:
            active_depths: tuple[int, ...] = self.cfg.loop_train_iters
            if self.cfg.loop_train_schedule:
                active_depths = self.cfg.loop_train_schedule[-1][1]
                for end_r, ds in self.cfg.loop_train_schedule:
                    if int(round_idx) < int(end_r):
                        active_depths = ds
                        break
            if active_depths:
                d_rng = loop_depth_rng if loop_depth_rng is not None else rng
                step_n_iters = int(active_depths[int(d_rng.integers(0, len(active_depths)))])
        intra_n_iters = self._resolve_intra_n_iters(step_n_iters)
        eff_step_iter = (
            int(step_n_iters)
            if step_n_iters is not None
            else (max(1, int(self.cfg.loop_mid_iters)) if self.cfg.arch in _LOOP_ARCHS else None)
        )
        if eff_step_iter is not None:
            self.attempted_steps_by_iters[eff_step_iter] = self.attempted_steps_by_iters.get(eff_step_iter, 0) + 1

        if (
            self._can_cudagraph
            and not self._cg_disabled
            and self._compiled_suite is not None
            and not self.model.use_grad_checkpoint
            and step_n_iters is None
            and intra_n_iters is None
            and _make_interface_grad_hook is _DEFAULT_MAKE_INTERFACE_GRAD_HOOK
        ):
            hook_metrics_cg: dict[str, float] = {}
            pending_ema_cg: dict[str, float] = {}
            pending_fold_dirs_cg: dict[str, torch.Tensor] = {}
            cg_oom = False
            cg_res = None
            try:
                if self._cg_runner is None:
                    assert self.amp_dtype is not None
                    self._cg_runner = _FullStepCUDAGraphRunner(
                        suite=self._compiled_suite,
                        model=self.model,
                        cfg=self.cfg,
                        device=self.device,
                        amp_dtype=self.amp_dtype,
                        is_iface_mode=self.is_iface_mode,
                        use_field=self.use_field,
                        non_field_params=self.non_field_params,
                        field_head_params=self.field_head_params,
                        iface_tracker=self.iface_tracker,
                    )
                cg_res = self._cg_runner.try_run_step(
                    b,
                    tau_m=tau_m,
                    field_weight_val=float(self.cfg.field_weight),
                    hook_metrics=hook_metrics_cg,
                    pending_ema=pending_ema_cg,
                    pending_fold_dirs=pending_fold_dirs_cg,
                )
            except torch.cuda.OutOfMemoryError:
                cg_oom = True
            if cg_oom:
                self._cg_runner = None
                self._cg_disabled = True
                pending_fold_dirs_cg.clear()
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if cg_res is not None:
                (
                    root_loss_val,
                    pi_loss_val,
                    v_loss_val,
                    intra_loss_val,
                    priv_ce_val,
                    grads_finite,
                    grad_norm_val,
                    root_bsz,
                    intra_rows,
                ) = cg_res
                self.train_root_rows += int(root_bsz)
                self.train_intra_rows += int(intra_rows)
                step_rows = int(root_bsz) + int(intra_rows)
                self.flop_ledger.record_train_rows(root_bsz, step_n_iters)
                if intra_rows > 0:
                    self.flop_ledger.record_train_rows(intra_rows, intra_n_iters)
                self.last_grad_norm = float(grad_norm_val)
                self.last_policy_loss = float(pi_loss_val)
                self.last_value_loss = float(v_loss_val)
                if grads_finite:
                    self.optimizer.step()
                    step_ok = True
                else:
                    self._cg_runner.zero_grad_buffers()
                    step_ok = False
                if step_ok:
                    if eff_step_iter is not None:
                        self.train_steps_by_iters[eff_step_iter] = self.train_steps_by_iters.get(eff_step_iter, 0) + 1
                else:
                    self.skipped_nonfinite_steps += 1
                if self.is_iface_mode:
                    self.iface_tracker.record_step(
                        hook_metrics_cg, priv_ce_val, pending_ema_cg, pending_fold_dirs_cg, step_ok,
                    )
                return float(root_loss_val) + float(intra_loss_val), step_rows, step_ok

        self.optimizer.zero_grad(set_to_none=(self._cg_runner is None))
        balance_state = self.field_eff_weight, self.field_balance_step
        while True:
            hook_metrics = {}
            pending_ema = {}
            pending_fold_dirs = {}
            deferred_hook: dict[str, Any] = {}
            try:
                root_bsz, root_loss_t, pi_loss_t, v_loss_t, priv_ce_t = self._backward_root(
                    b, step_n_iters, tau_m, hook_metrics, pending_ema, pending_fold_dirs, deferred_hook,
                )
                intra_loss_t, intra_rows = self._backward_intra(b, intra_n_iters, tau_m, root_bsz)
                break
            except torch.cuda.OutOfMemoryError:
                if not self.auto_grad_checkpoint or self.model.use_grad_checkpoint:
                    raise
            # Leave the exception scope to release its graph. No optimizer or statistics update has run.
            self._cg_runner = None
            self._cg_disabled = True
            self._compiled_suite = None
            self.optimizer.zero_grad(set_to_none=True)
            self.field_eff_weight, self.field_balance_step = balance_state
            self.model._compiled_train_outer = None
            self.model.use_grad_checkpoint = True
            pending_fold_dirs.clear()
            deferred_hook.clear()
            torch.cuda.empty_cache()
            print("[training] CUDA activation memory exhausted, retrying the same batch with gradient checkpointing", flush=True)
        self.train_root_rows += int(root_bsz)
        self.train_intra_rows += int(intra_rows)
        step_rows = root_bsz + intra_rows
        self.flop_ledger.record_train_rows(root_bsz, step_n_iters)
        if intra_rows > 0:
            self.flop_ledger.record_train_rows(intra_rows, intra_n_iters)

        self.scaler.unscale_(self.optimizer)
        zero_t = root_loss_t.new_zeros(())
        intra_t = intra_loss_t if intra_loss_t is not None else zero_t
        priv_t = priv_ce_t if priv_ce_t is not None else zero_t
        use_foreach_clip = self.device.type == "cuda"
        if self.is_iface_mode:
            norm_nf = torch.nn.utils.clip_grad_norm_(self.non_field_params, 1.0, foreach=use_foreach_clip)
            norm_f = torch.nn.utils.clip_grad_norm_(self.field_head_params, 1.0, foreach=use_foreach_clip)
            base_vec = torch.stack((
                root_loss_t,
                pi_loss_t,
                v_loss_t,
                intra_t,
                priv_t,
                norm_nf.detach().to(device=root_loss_t.device, dtype=torch.float32),
                norm_f.detach().to(device=root_loss_t.device, dtype=torch.float32),
            ))
            packed_hook_t = deferred_hook.get("packed_hook")
            if packed_hook_t is not None:
                packed_all = torch.cat(
                    (base_vec, packed_hook_t.to(device=root_loss_t.device, dtype=torch.float32)),
                    dim=0,
                ).cpu().tolist()
                root_loss_val, pi_loss_val, v_loss_val, intra_loss_val, priv_ce_raw, nf_val, f_val = packed_all[:7]
                _unpack_interface_hook_state(
                    packed_all[7:],
                    balance_mode=self.cfg.field_balance_mode,
                    metrics_out=hook_metrics,
                    pending_ema_out=pending_ema,
                    pending_fold_dirs_out=pending_fold_dirs,
                    cand_u_a1=deferred_hook.get("cand_u_a1"),
                    cand_u_a2=deferred_hook.get("cand_u_a2"),
                )
            else:
                root_loss_val, pi_loss_val, v_loss_val, intra_loss_val, priv_ce_raw, nf_val, f_val = base_vec.cpu().tolist()
            grads_finite = bool(math.isfinite(nf_val) and math.isfinite(f_val))
            self.last_grad_norm = math.hypot(nf_val, f_val)
        else:
            norm_all = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=use_foreach_clip)
            packed = torch.stack((
                root_loss_t,
                pi_loss_t,
                v_loss_t,
                intra_t,
                priv_t,
                norm_all.detach().to(device=root_loss_t.device, dtype=torch.float32),
            )).cpu().tolist()
            root_loss_val, pi_loss_val, v_loss_val, intra_loss_val, priv_ce_raw, norm_val = packed
            grads_finite = bool(math.isfinite(norm_val))
            self.last_grad_norm = float(norm_val)
        self.last_policy_loss = float(pi_loss_val)
        self.last_value_loss = float(v_loss_val)
        priv_ce_val = float(priv_ce_raw) if priv_ce_t is not None else None
        if self.use_scaler:
            prev_scale = float(self.scaler.get_scale())
            if grads_finite:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                step_ok = bool(prev_scale > 0.0 and float(self.scaler.get_scale()) >= prev_scale)
                if not step_ok:
                    self.optimizer.zero_grad(set_to_none=True)
            else:
                self.optimizer.zero_grad(set_to_none=True)
                backoff = float(self.scaler.get_backoff_factor()) if hasattr(self.scaler, "get_backoff_factor") else 0.5
                new_scale = prev_scale * backoff
                self.scaler.update(new_scale)
                step_ok = False
        else:
            if grads_finite:
                self.optimizer.step()
                step_ok = True
            else:
                self.optimizer.zero_grad(set_to_none=True)
                step_ok = False
        if step_ok:
            if eff_step_iter is not None:
                self.train_steps_by_iters[eff_step_iter] = self.train_steps_by_iters.get(eff_step_iter, 0) + 1
        else:
            self.skipped_nonfinite_steps += 1
        if self.is_iface_mode:
            self.iface_tracker.record_step(hook_metrics, priv_ce_val, pending_ema, pending_fold_dirs, step_ok)
        return float(root_loss_val) + float(intra_loss_val), step_rows, step_ok

    def eval_grad_ratios(
        self,
        buf: RootReplayBuffer,
        diag_rng: np.random.Generator,
        batch_size: int,
        d4,
        use_two_fold: bool,
        tau_m: float,
    ) -> tuple[float | None, float | None, float | None]:
        """Measure trunk gradient ratios inside isolated root then intra sub-scopes."""
        bp = buf.sample(min(batch_size, buf.size), diag_rng, d4=d4, surprise_frac=0.0, two_fold_disjoint=use_two_fold)

        def _root_diag() -> tuple[int, float, float | None, float | None]:
            ptok = torch.from_numpy(bp["tokens"]).to(self.device)
            pmsk = torch.from_numpy(bp["masks"]).to(self.device)
            root_diag_iters = self._resolve_root_diag_n_iters()
            pout = _forward_model(self.model, ptok, pmsk, tau=tau_m, amp_dtype=self.amp_dtype, n_iters=root_diag_iters)
            proot_loss, pv_loss, _, _ = compute_root_losses(pout, bp, self.cfg, self.device)
            pv_scaled = self.cfg.value_loss_weight * pv_loss
            root_bsz = int(ptok.shape[0])
            gm_norm = _trunk_grad_norm_scoped(proot_loss, self.trunk_params, retain_graph=(self.use_field and not self.is_iface_mode))
            out_fv, out_fm = None, None
            if self.use_field and not self.is_iface_mode:
                pfld = torch.from_numpy(bp["field_tgt"]).to(self.device)
                pce_f = F.cross_entropy(pout["field_logits"].reshape(-1, 3), pfld.reshape(-1), reduction="none").reshape(root_bsz, -1)
                active_fw = float(self.field_eff_weight or 0.0) if self.cfg.field_balance_mode == "grad_norm" else float(self.cfg.field_weight)
                pf_raw = pce_f.mean() if (self.cfg.field_balance_mode == "grad_norm" or self.cfg.field_reduction != "sum") else pce_f.sum(dim=-1).mean()
                gv_norm = _trunk_grad_norm_scoped(pv_scaled, self.trunk_params, retain_graph=True)
                gf_norm = _trunk_grad_norm_scoped(active_fw * pf_raw, self.trunk_params, retain_graph=False)
                out_fv = gf_norm / max(1e-12, gv_norm) if gv_norm > 0.0 else 0.0
                out_fm = gf_norm / max(1e-12, gm_norm) if gm_norm > 0.0 else 0.0
            return root_bsz, gm_norm, out_fv, out_fm

        def _intra_diag(root_bsz: int, gm_norm: float) -> float | None:
            if not (self.cfg.intra_tree_policy and "intra_w" in bp and gm_norm > 0.0):
                return None
            piw = torch.from_numpy(bp["intra_w"]).to(self.device)
            pvalid = piw > 0.0
            if not bool(pvalid.any().item()):
                return None
            pitok = torch.from_numpy(bp["intra_tokens"]).to(self.device)[pvalid]
            pimsk = torch.from_numpy(bp["intra_masks"]).to(self.device)[pvalid]
            pipi = torch.from_numpy(bp["intra_pi_tgt"]).to(self.device)[pvalid]
            intra_diag_iters = self._resolve_intra_n_iters(self._resolve_root_diag_n_iters())
            pout_i = _forward_model(self.model, pitok, pimsk, tau=tau_m, amp_dtype=self.amp_dtype, n_iters=intra_diag_iters)
            pce_i = -(pipi * pout_i["log_pi"].masked_fill(~pimsk, 0.0)).sum(dim=-1)
            gi_norm = _trunk_grad_norm_scoped((piw[pvalid] * pce_i).sum() / float(root_bsz), self.trunk_params, retain_graph=False)
            return gi_norm / max(1e-12, gm_norm)

        prev_ckpt = bool(self.model.use_grad_checkpoint)
        try:
            # Diagnostic passes run outside the CUDA Graph pool; activation checkpointing skips
            # _compiled_train_outer and keeps diagnostic VRAM minimal without altering gradient ratios.
            self.model.use_grad_checkpoint = True
            self.model.zero_grad(set_to_none=(self._cg_runner is None))
            for attempt in range(2):
                oom = False
                try:
                    root_bsz, gm_norm, out_fv, out_fm = _root_diag()
                    out_ir = _intra_diag(root_bsz, gm_norm)
                except torch.cuda.OutOfMemoryError:
                    if attempt > 0 or self._cg_runner is None:
                        raise
                    oom = True
                if not oom:
                    return out_fv, out_fm, out_ir
                # Leave the exception scope before releasing the graph runner so crashed frames free CUDA tensors.
                self._cg_runner = None
                self._cg_disabled = True
                self.model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        finally:
            self.model.use_grad_checkpoint = prev_ckpt
            self.model.zero_grad(set_to_none=(self._cg_runner is None))


def _validate_gumbel_resume(
    ck: dict,
    cfg: PBBVWConfig,
    *,
    rounds: int,
    lr_horizon: int,
    evals_per_round: int,
    train_steps_per_round: int,
    base_lrs: list[float],
    swa_enabled: bool,
    opt_group_names: list[str] | None = None,
    opt_group_param_counts: list[int] | None = None,
    allow_hot_patch: bool = False,
) -> None:
    """Validate strict checkpoint compatibility before restoring state."""
    ck_round = int(ck.get("round", 0))
    if ck_round > int(rounds):
        raise ValueError(f"Resume checkpoint already at round={ck_round} > requested rounds={rounds}")
    for key, requested in (("train_steps", train_steps_per_round), ("evals_per_round", evals_per_round)):
        if allow_hot_patch and key == "train_steps":
            continue
        if requested is not None and key in ck and int(ck[key]) != requested:
            raise ValueError(f"Resume {key} mismatch: checkpoint={ck[key]} vs requested={requested}")
    ck_has_intra = bool(ck["intra_tree_policy"]) if "intra_tree_policy" in ck else (
        isinstance(ck.get("buf"), dict) and ck["buf"].get("intra_tokens") is not None
    )
    if ck_has_intra != bool(cfg.intra_tree_policy):
        raise ValueError(f"Resume intra_tree_policy mismatch: checkpoint={ck_has_intra} vs configured={bool(cfg.intra_tree_policy)}")
    if ck_has_intra:
        if "intra_scale_mode" in ck and str(ck["intra_scale_mode"]) != str(cfg.intra_scale_mode):
            raise ValueError(f"Resume intra_scale_mode mismatch: checkpoint={ck['intra_scale_mode']!r} vs configured={cfg.intra_scale_mode!r}")
        if int(ck.get("intra_tree_min_visits", 1)) != int(cfg.intra_tree_min_visits):
            raise ValueError(f"Resume intra_tree_min_visits mismatch: checkpoint={ck.get('intra_tree_min_visits', 1)!r} vs configured={cfg.intra_tree_min_visits}")
    if "train_steps" not in ck and ck_round > 0:
        trained = int(ck["train_rows"]) > 0
        if (trained and train_steps_per_round == 0) or (
            not trained and train_steps_per_round > 0 and int(ck.get("buf", {}).get("size", 0)) >= 16
        ):
            raise ValueError("Legacy resume train_rows incompatible with requested train_steps")
    ck_lr_schedule = str(ck.get("lr_schedule", "constant"))
    if not cfg.allow_schedule_migration and ck_lr_schedule != str(cfg.lr_schedule):
        raise ValueError(f"Resume lr_schedule mismatch: checkpoint={ck_lr_schedule!r} vs configured={cfg.lr_schedule!r}")
    if not cfg.allow_schedule_migration:
        if "opt_group_names" in ck and opt_group_names is not None:
            if [str(x) for x in ck["opt_group_names"]] != [str(x) for x in opt_group_names]:
                raise ValueError(
                    f"Resume opt_group_names mismatch: checkpoint={ck['opt_group_names']!r} vs configured={opt_group_names!r}"
                )
        if "opt_group_param_counts" in ck and opt_group_param_counts is not None:
            if [int(x) for x in ck["opt_group_param_counts"]] != [int(x) for x in opt_group_param_counts]:
                raise ValueError(
                    f"Resume opt_group_param_counts mismatch: checkpoint={ck['opt_group_param_counts']!r} "
                    f"vs configured={opt_group_param_counts!r}"
                )
    if not cfg.allow_schedule_migration:
        if "base_lrs" in ck:
            ck_base_lrs = ck["base_lrs"]
            if not isinstance(ck_base_lrs, (list, tuple)) or len(ck_base_lrs) != len(base_lrs):
                raise ValueError(f"Resume base_lrs param-group count mismatch: checkpoint vs configured={len(base_lrs)}")
            for idx_pg, (lr_ck, lr_cfg) in enumerate(zip(ck_base_lrs, base_lrs)):
                if not math.isclose(float(lr_ck), float(lr_cfg), rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Resume base_lrs[{idx_pg}] mismatch: checkpoint={float(lr_ck)!r} vs configured={float(lr_cfg)!r}")
        else:
            if str(cfg.lr_schedule) != "constant":
                raise ValueError(f"Legacy resume checkpoint lacks 'base_lrs' and cannot resume with lr_schedule={cfg.lr_schedule!r}")
            opt_pgs = (ck.get("optimizer") or {}).get("param_groups") if isinstance(ck.get("optimizer"), dict) else None
            if not isinstance(opt_pgs, list) or len(opt_pgs) != len(base_lrs):
                raise ValueError(f"Legacy resume optimizer param_groups count mismatch vs configured={len(base_lrs)}")
            for idx_pg, (pg_ck, lr_cfg) in enumerate(zip(opt_pgs, base_lrs)):
                if not isinstance(pg_ck, dict) or "lr" not in pg_ck:
                    raise ValueError(f"Legacy resume optimizer param_groups[{idx_pg}] missing 'lr'")
                if not math.isclose(float(pg_ck["lr"]), float(lr_cfg), rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Legacy resume optimizer param_groups[{idx_pg}]['lr'] mismatch")
    if not cfg.allow_schedule_migration:
        if cfg.lr_schedule == "cosine":
            if "planned_rounds" in ck and int(ck["planned_rounds"]) != int(lr_horizon):
                raise ValueError(f"Resume planned_rounds mismatch for cosine LR: checkpoint={ck['planned_rounds']} vs requested={lr_horizon}")
            if "lr_min_ratio" in ck and not math.isclose(float(ck["lr_min_ratio"]), float(cfg.lr_min_ratio), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Resume lr_min_ratio mismatch: checkpoint={ck['lr_min_ratio']!r} vs configured={cfg.lr_min_ratio!r}")
            if "lr_warmup_rounds" in ck and int(ck["lr_warmup_rounds"]) != int(cfg.lr_warmup_rounds):
                raise ValueError(f"Resume lr_warmup_rounds mismatch: checkpoint={ck['lr_warmup_rounds']} vs configured={cfg.lr_warmup_rounds}")
        elif cfg.lr_schedule == "inv_sqrt":
            if "lr_min_ratio" in ck and not math.isclose(float(ck["lr_min_ratio"]), float(cfg.lr_min_ratio), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Resume lr_min_ratio mismatch: checkpoint={ck['lr_min_ratio']!r} vs configured={cfg.lr_min_ratio!r}")
            if "lr_warmup_rounds" in ck and int(ck["lr_warmup_rounds"]) != int(cfg.lr_warmup_rounds):
                raise ValueError(f"Resume lr_warmup_rounds mismatch: checkpoint={ck['lr_warmup_rounds']} vs configured={cfg.lr_warmup_rounds}")
            if not allow_hot_patch and "lr_decay_rounds" in ck and int(ck["lr_decay_rounds"]) != int(cfg.lr_decay_rounds):
                raise ValueError(f"Resume lr_decay_rounds mismatch: checkpoint={ck['lr_decay_rounds']} vs configured={cfg.lr_decay_rounds}")
            if "lr_power_alpha" in ck and not math.isclose(float(ck["lr_power_alpha"]), float(cfg.lr_power_alpha), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Resume lr_power_alpha mismatch: checkpoint={ck['lr_power_alpha']!r} vs configured={cfg.lr_power_alpha!r}")
        if "decouple_wd_groups" in ck and bool(ck["decouple_wd_groups"]) != bool(cfg.decouple_wd_groups):
            raise ValueError(f"Resume decouple_wd_groups mismatch: checkpoint={ck['decouple_wd_groups']!r} vs configured={cfg.decouple_wd_groups!r}")
        if "adam_beta2" in ck and not math.isclose(float(ck["adam_beta2"]), float(cfg.adam_beta2), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Resume adam_beta2 mismatch: checkpoint={ck['adam_beta2']!r} vs configured={cfg.adam_beta2!r}")
        if "replay_window_enabled" in ck and bool(ck["replay_window_enabled"]) != bool(cfg.replay_window_enabled):
            raise ValueError(
                f"Resume replay_window_enabled mismatch: checkpoint={ck['replay_window_enabled']!r} vs configured={cfg.replay_window_enabled!r}"
            )
        if bool(cfg.replay_window_enabled):
            for _wk in ("replay_window_r0", "replay_window_beta"):
                if _wk in ck and not math.isclose(float(ck[_wk]), float(getattr(cfg, _wk)), rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Resume {_wk} mismatch: checkpoint={ck[_wk]!r} vs configured={getattr(cfg, _wk)!r}")
            if "replay_window_min" in ck and int(ck["replay_window_min"]) != int(cfg.replay_window_min):
                raise ValueError(f"Resume replay_window_min mismatch: checkpoint={ck['replay_window_min']!r} vs configured={cfg.replay_window_min!r}")
        elif float(cfg.replay_window_c) > 0.0:
            for _wk in ("replay_window_c", "replay_window_beta"):
                if _wk in ck and not math.isclose(float(ck[_wk]), float(getattr(cfg, _wk)), rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Resume {_wk} mismatch: checkpoint={ck[_wk]!r} vs configured={getattr(cfg, _wk)!r}")
            if "replay_window_min" in ck and int(ck["replay_window_min"]) != int(cfg.replay_window_min):
                raise ValueError(f"Resume replay_window_min mismatch: checkpoint={ck['replay_window_min']!r} vs configured={cfg.replay_window_min!r}")
        for _ft_k in ("fast_move_temp_early", "fast_move_temp_end", "fast_move_temp_halflife"):
            if not math.isclose(float(ck.get(_ft_k, 0.0)), float(getattr(cfg, _ft_k)), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"Resume {_ft_k} mismatch: checkpoint={ck.get(_ft_k, 0.0)!r} vs configured={getattr(cfg, _ft_k)!r}"
                )
    if "gate_min_floor" in ck and not math.isclose(float(ck["gate_min_floor"]), float(cfg.gate_min_floor), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Resume gate_min_floor mismatch: checkpoint={ck['gate_min_floor']!r} vs configured={cfg.gate_min_floor!r}")
    if "gate_weight_decay" in ck and not math.isclose(float(ck["gate_weight_decay"]), float(cfg.gate_weight_decay), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Resume gate_weight_decay mismatch: checkpoint={ck['gate_weight_decay']!r} vs configured={cfg.gate_weight_decay!r}")
    ck_swa_scale = int(ck.get("swa_scale", 0))
    if not cfg.allow_schedule_migration and not allow_hot_patch and ck_swa_scale != int(cfg.swa_scale):
        # Local CLI resumes and imports allow tuning or disabling an already-active SWA window
        # (old > 0, new >= 0) without relaxing other schedule/optimizer guards, while keeping
        # legacy 0 -> >0 rejection intact. Hub live_round resumes set allow_hot_patch=True.
        if not (ck_swa_scale > 0 and int(cfg.swa_scale) >= 0):
            raise ValueError(f"Resume swa_scale mismatch: checkpoint={ck_swa_scale} vs configured={cfg.swa_scale}")
    if bool(ck.get("promote_voluntary_end_fast", False)) != bool(cfg.promote_voluntary_end_fast):
        raise ValueError(
            f"Resume promote_voluntary_end_fast mismatch: checkpoint={bool(ck.get('promote_voluntary_end_fast', False))} "
            f"vs configured={bool(cfg.promote_voluntary_end_fast)}"
        )
    if not cfg.allow_schedule_migration and not allow_hot_patch and int(ck.get("n_evals_fast", 1)) != int(cfg.n_evals_fast):
        raise ValueError(
            f"Resume n_evals_fast mismatch: checkpoint={int(ck.get('n_evals_fast', 1))} vs configured={int(cfg.n_evals_fast)}"
        )
    if not cfg.allow_schedule_migration and not allow_hot_patch and int(ck.get("max_considered_actions", 16)) != int(cfg.max_considered_actions):
        raise ValueError(
            f"Resume max_considered_actions mismatch: checkpoint={int(ck.get('max_considered_actions', 16))} vs configured={int(cfg.max_considered_actions)}"
        )
    if str(ck.get("value_target_mode", "mix50")) != str(cfg.value_target_mode):
        raise ValueError(
            f"Resume value_target_mode mismatch: checkpoint={str(ck.get('value_target_mode', 'mix50'))!r} "
            f"vs configured={str(cfg.value_target_mode)!r}"
        )
    if bool(ck.get("fast_search_add_gumbel", False)) != bool(cfg.fast_search_add_gumbel):
        raise ValueError(
            f"Resume fast_search_add_gumbel mismatch: checkpoint={bool(ck.get('fast_search_add_gumbel', False))} "
            f"vs configured={bool(cfg.fast_search_add_gumbel)}"
        )
    if str(ck.get("p_full_mode", "uniform")) != str(cfg.p_full_mode):
        raise ValueError(
            f"Resume p_full_mode mismatch: checkpoint={str(ck.get('p_full_mode', 'uniform'))!r} "
            f"vs configured={str(cfg.p_full_mode)!r}"
        )
    if int(ck.get("intra_tree_min_visits", 1)) != int(cfg.intra_tree_min_visits):
        raise ValueError(
            f"Resume intra_tree_min_visits mismatch: checkpoint={ck.get('intra_tree_min_visits', 1)!r} "
            f"vs configured={int(cfg.intra_tree_min_visits)}"
        )
    if int(ck.get("edge_dist_k", 5)) != int(cfg.edge_dist_k):
        raise ValueError(
            f"Resume edge_dist_k mismatch: checkpoint={int(ck.get('edge_dist_k', 5))} vs configured={int(cfg.edge_dist_k)}"
        )
    if "arch" in ck and str(ck["arch"]) != str(cfg.arch):
        raise ValueError(f"Resume arch mismatch: checkpoint={ck['arch']!r} vs configured={cfg.arch!r}")
    if cfg.arch in _LOOP_ARCHS:
        if "adaptive_loop_root_iters" not in ck or "adaptive_loop_leaf_iters" not in ck:
            raise ValueError("Legacy loop checkpoint missing explicit adaptive_loop_root_iters/leaf_iters cannot resume")
        for req_loop_k in ("loop_mid_iters", "loop_train_iters", "loop_train_schedule"):
            if req_loop_k not in ck:
                raise ValueError(f"Loop resume checkpoint missing required key {req_loop_k!r}")
        if int(ck["loop_mid_iters"]) != int(cfg.loop_mid_iters):
            raise ValueError(
                f"Resume loop_mid_iters mismatch: checkpoint={ck['loop_mid_iters']!r} vs configured={cfg.loop_mid_iters!r}"
            )
        ck_lti = [int(x) for x in ck["loop_train_iters"]]
        cfg_lti = [int(x) for x in cfg.loop_train_iters]
        if ck_lti != cfg_lti:
            raise ValueError(f"Resume loop_train_iters mismatch: checkpoint={ck_lti!r} vs configured={cfg_lti!r}")
        ck_lts = [[int(er), [int(d) for d in ds]] for er, ds in ck["loop_train_schedule"]]
        cfg_lts = [[int(er), [int(d) for d in ds]] for er, ds in cfg.loop_train_schedule]
        if ck_lts != cfg_lts:
            raise ValueError(f"Resume loop_train_schedule mismatch: checkpoint={ck_lts!r} vs configured={cfg_lts!r}")
        req_root = int(cfg.adaptive_loop_root_iters) if cfg.adaptive_loop_root_iters is not None else None
        req_leaf = int(cfg.adaptive_loop_leaf_iters) if cfg.adaptive_loop_leaf_iters is not None else None
        if ck["adaptive_loop_root_iters"] != req_root:
            raise ValueError(
                f"Resume adaptive_loop_root_iters mismatch: checkpoint={ck['adaptive_loop_root_iters']!r} vs configured={req_root!r}"
            )
        if ck["adaptive_loop_leaf_iters"] != req_leaf:
            raise ValueError(
                f"Resume adaptive_loop_leaf_iters mismatch: checkpoint={ck['adaptive_loop_leaf_iters']!r} vs configured={req_leaf!r}"
            )
        if cfg.intra_tree_policy and int(ck.get("loop_intra_dispatch_version", 1)) != _LOOP_INTRA_DISPATCH_VERSION:
            raise ValueError(
                f"Resume loop_intra_dispatch_version mismatch: checkpoint={ck.get('loop_intra_dispatch_version', 1)!r} "
                f"vs required={_LOOP_INTRA_DISPATCH_VERSION}"
            )
    else:
        if "adaptive_loop_root_iters" in ck and ck["adaptive_loop_root_iters"] != cfg.adaptive_loop_root_iters:
            raise ValueError(
                f"Resume adaptive_loop_root_iters mismatch: checkpoint={ck['adaptive_loop_root_iters']!r} "
                f"vs configured={cfg.adaptive_loop_root_iters!r}"
            )
        if "adaptive_loop_leaf_iters" in ck and ck["adaptive_loop_leaf_iters"] != cfg.adaptive_loop_leaf_iters:
            raise ValueError(
                f"Resume adaptive_loop_leaf_iters mismatch: checkpoint={ck['adaptive_loop_leaf_iters']!r} "
                f"vs configured={cfg.adaptive_loop_leaf_iters!r}"
            )
    _unc_defaults = {
        "unc_p_min": 0.05,
        "unc_p_max": 0.85,
        "unc_beta": 1.5,
        "unc_w_entropy": 1.0,
        "unc_w_v_var": 1.0,
        "unc_w_td_jump": 1.5,
    }
    for _uk, _udef in _unc_defaults.items():
        if _uk in ck or str(cfg.p_full_mode) in ("uncertainty", "uncertainty_v2"):
            ck_v = float(ck.get(_uk, _udef))
            cfg_v = float(getattr(cfg, _uk))
            if not math.isclose(ck_v, cfg_v, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Resume {_uk} mismatch: checkpoint={ck_v!r} vs configured={cfg_v!r}")
    if "value_td_lambda" in ck and not math.isclose(float(ck["value_td_lambda"]), float(cfg.value_td_lambda), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"Resume value_td_lambda mismatch: checkpoint={ck['value_td_lambda']!r} vs configured={cfg.value_td_lambda!r}"
        )
    if not cfg.allow_schedule_migration:
        if not math.isclose(float(ck.get("tau_play_start", 0.55)), float(cfg.tau_play_start), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"Resume tau_play_start mismatch: checkpoint={ck.get('tau_play_start', 0.55)!r} vs configured={cfg.tau_play_start!r}"
            )
        if not math.isclose(float(ck.get("tau_play_end", 0.12)), float(cfg.tau_play_end), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"Resume tau_play_end mismatch: checkpoint={ck.get('tau_play_end', 0.12)!r} vs configured={cfg.tau_play_end!r}"
            )
    if swa_enabled:
        if "swa_every" in ck and int(ck["swa_every"]) != int(cfg.swa_every):
            raise ValueError(f"Resume swa_every mismatch: checkpoint={ck['swa_every']} vs configured={cfg.swa_every}")
        if "swa_start_round" in ck and int(ck["swa_start_round"]) != int(cfg.swa_start_round):
            raise ValueError(f"Resume swa_start_round mismatch: checkpoint={ck['swa_start_round']} vs configured={cfg.swa_start_round}")


def _compute_consistent_traj_wdl(
    term: float,
    is_draw_term: float,
    is_full: list[bool],
    vmix: list[float],
    vraw: list[float],
    draw_raw: list[float],
    *,
    mode: str,
    td_lambda: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return player-to-move value and draw probability for every ply."""
    full = np.asarray(is_full, dtype=bool)
    values = np.clip(np.asarray(np.where(full, vmix, vraw), dtype=np.float64), -1.0, 1.0)
    draws = np.clip(np.asarray(draw_raw, dtype=np.float64), 0.0, 1.0 - np.abs(values))
    term_v = float(np.clip(term, -1.0, 1.0))
    term_d = float(np.clip(is_draw_term, 0.0, 1.0 - abs(term_v)))

    if mode == "mix50":
        # Fast rows use the signed outcome alone. Keep the full-row average in float64.
        remaining = np.arange(len(full), 0, -1)
        signed_term = np.where(remaining % 2 == 0, term_v, -term_v)
        values = np.where(full, 0.5 * signed_term + 0.5 * values, signed_term)
        draws = np.where(full, 0.5 * term_d + 0.5 * draws, term_d)
    elif mode in ("truncate_fast_boot", "td_lambda_full"):
        targets = np.column_stack((values, draws))
        after = np.array([term_v, term_d])
        lam = float(np.clip(td_lambda, 0.0, 1.0))
        for t in range(len(full) - 1, -1, -1):
            after[0] = -after[0]  # Switching sides swaps wins and losses, preserving draws.
            if not full[t]:
                after[:] = targets[t]
            elif mode == "truncate_fast_boot":
                targets[t] = 0.5 * after + 0.5 * targets[t]
            else:
                bootstrap = (1.0 - lam) * targets[t] + lam * after
                targets[t] = after
                after = bootstrap
        values, draws = targets.T
    elif mode != "vmix":
        raise ValueError(f"Unsupported value_target_mode: {mode!r}")

    return values.astype(np.float32), draws.astype(np.float32)


def _compute_consistent_traj_values(
    term: float,
    is_full: list[bool],
    vmix: list[float],
    vraw: list[float],
    *,
    mode: str,
    td_lambda: float = 0.8,
) -> np.ndarray:
    values, _ = _compute_consistent_traj_wdl(
        term, 0.0, is_full, vmix, vraw, [0.0] * len(is_full), mode=mode, td_lambda=td_lambda
    )
    return values


def _compute_consistent_traj_draws(
    is_draw_term: float,
    is_full: list[bool],
    draw_raw: list[float],
    *,
    term: float = 0.0,
    vmix: list[float] | None = None,
    vraw: list[float] | None = None,
    mode: str,
    td_lambda: float = 0.8,
) -> np.ndarray:
    """Omitted value channels represent neutral positions."""
    _, draws = _compute_consistent_traj_wdl(
        term, is_draw_term, is_full,
        vmix if vmix is not None else [0.0] * len(is_full),
        vraw if vraw is not None else [0.0] * len(is_full),
        draw_raw, mode=mode, td_lambda=td_lambda,
    )
    return draws


def compute_fast_move_temp(
    ply: int,
    *,
    temp_early: float,
    temp_end: float,
    halflife: float,
    board_rows: int,
    board_cols: int,
) -> float:
    """KataGo-style ply-decayed fast-step move temperature (`Search::interpolateEarly`)."""
    hl = float(halflife) if float(halflife) > 0.0 else math.sqrt(float(board_rows * board_cols))
    return float(temp_end) + (float(temp_early) - float(temp_end)) * (
        0.5 ** (float(ply) / max(1e-6, hl))
    )


def compute_uncertainty_full_probs(
    log_pi: np.ndarray,
    legal_masks: np.ndarray,
    v_mean: np.ndarray,
    v_var: np.ndarray,
    prev_v_raw: np.ndarray,
    has_prev_v: np.ndarray,
    *,
    p_target: float,
    p_min: float = 0.05,
    p_max: float = 0.85,
    beta: float = 1.5,
    w_entropy: float = 1.0,
    w_v_var: float = 1.0,
    w_td_jump: float = 1.5,
    mode: str = "uncertainty",
) -> tuple[np.ndarray, dict[str, float]]:
    """Allocate per-state full-search probabilities by rule-free uncertainty while preserving batch expectation."""
    n_slots = int(legal_masks.shape[0])
    out_p = np.zeros((n_slots,), dtype=np.float64)
    stats_zero = {
        "sp_unc_p_mean": 0.0,
        "sp_unc_entropy_mean": 0.0,
        "sp_unc_v_var_mean": 0.0,
        "sp_unc_td_jump_mean": 0.0,
    }
    if n_slots == 0:
        return out_p, stats_zero

    legal = np.asarray(legal_masks, dtype=bool)
    n_legal = legal.sum(axis=-1)
    multi = n_legal >= 2
    m_cnt = int(multi.sum())
    if m_cnt == 0 or float(p_target) <= 0.0:
        return out_p, stats_zero

    lp = np.asarray(log_pi, dtype=np.float64)
    lp_m = np.where(legal, np.where(np.isfinite(lp), lp, -60.0), -1e9)
    row_max = np.max(lp_m, axis=-1, keepdims=True)
    exp_p = np.where(legal, np.exp(np.clip(lp_m - row_max, -60.0, 0.0)), 0.0)
    sum_p = np.maximum(exp_p.sum(axis=-1, keepdims=True), 1e-12)
    pi_probs = np.where(legal, exp_p / sum_p, 0.0)

    ent = -np.sum(np.where(legal, pi_probs * np.log(np.maximum(pi_probs, 1e-12)), 0.0), axis=-1)
    denom = np.where(multi, np.log(np.maximum(n_legal.astype(np.float64), 2.0)), 1.0)
    h_norm = np.where(multi, np.clip(ent / denom, 0.0, 1.0), 0.0)

    var_c = np.clip(np.asarray(v_var, dtype=np.float64), 0.0, 1.0)
    vm_c = np.asarray(v_mean, dtype=np.float64)
    pv_c = np.asarray(prev_v_raw, dtype=np.float64)
    hpv = np.asarray(has_prev_v, dtype=bool)
    td_jump = np.where(hpv, np.clip(0.5 * np.abs(vm_c + pv_c), 0.0, 1.0), 0.0)

    if str(mode) == "uncertainty_v2":
        top2 = np.partition(lp_m, -2, axis=-1)[:, -2:]
        margin_top2 = np.clip(top2[:, 1] - top2[:, 0], 0.0, 30.0)
        ambig_top2 = np.where(multi, np.exp(-margin_top2), 0.0)
        u_all = float(w_entropy) * ambig_top2 + 0.5 * float(w_v_var) * var_c + 2.0 * float(w_td_jump) * td_jump
    else:
        u_all = float(w_entropy) * h_norm + float(w_v_var) * var_c + float(w_td_jump) * td_jump
    u_m = u_all[multi]
    mu = float(np.mean(u_m))
    sd = max(float(np.std(u_m)), 1e-6)
    z_m = (u_m - mu) / sd

    lo_p = max(0.0, min(1.0, float(p_min)))
    hi_p = max(lo_p, min(1.0, float(p_max)))
    target_sum = float(np.clip(float(n_slots) * float(p_target), m_cnt * lo_p, m_cnt * hi_p))
    if hi_p - lo_p <= 1e-12:
        p_m = np.full((m_cnt,), lo_p, dtype=np.float64)
    else:
        lo_b, hi_b = -16.0, 16.0
        scaled_z = float(beta) * z_m
        for _ in range(24):
            mid = 0.5 * (lo_b + hi_b)
            sig = 1.0 / (1.0 + np.exp(-np.clip(scaled_z + mid, -60.0, 60.0)))
            cand = np.clip(lo_p + (hi_p - lo_p) * sig, lo_p, hi_p)
            if float(cand.sum()) < target_sum:
                lo_b = mid
            else:
                hi_b = mid
        mid = 0.5 * (lo_b + hi_b)
        sig = 1.0 / (1.0 + np.exp(-np.clip(scaled_z + mid, -60.0, 60.0)))
        p_m = np.clip(lo_p + (hi_p - lo_p) * sig, lo_p, hi_p)

    out_p[multi] = p_m
    stats = {
        "sp_unc_p_mean": float(out_p.mean()),
        "sp_unc_entropy_mean": float(h_norm[multi].mean()),
        "sp_unc_v_var_mean": float(var_c[multi].mean()),
        "sp_unc_td_jump_mean": float(td_jump[multi].mean()),
    }
    return out_p, stats


def _compute_outcome_var_from_out(out_all: dict[str, torch.Tensor], v_all_np: np.ndarray) -> np.ndarray:
    """Compute bounded scalar outcome variance from WDL/value logits (fallback 1 - v^2)."""
    if "v_logits" in out_all:
        vl = out_all["v_logits"].float()
        n_bins = int(vl.shape[-1])
        if n_bins == 3:
            p = torch.softmax(vl, dim=-1).cpu().numpy()
            return np.clip((p[:, 0] + p[:, 2]) - np.square(p[:, 2] - p[:, 0]), 0.0, 1.0)
        if n_bins >= 2:
            p = torch.softmax(vl, dim=-1).cpu().numpy()
            c = np.linspace(-1.0, 1.0, n_bins, dtype=np.float64)[None, :]
            e_m = np.sum(p * c, axis=-1)
            return np.clip(np.sum(p * (c * c), axis=-1) - e_m * e_m, 0.0, 1.0)
    return np.clip(1.0 - np.square(v_all_np.astype(np.float64)), 0.0, 1.0)


def _sample_fast_moves_from_out(
    out_fast: dict[str, torch.Tensor],
    msk_dev: torch.Tensor,
    slots: list[dict],
    game: Game,
    *,
    use_fast_temp: bool,
    temp_early: float,
    temp_end: float,
    temp_halflife: float,
    track_draw_raw: bool,
    states: list,
    legal_masks_np: np.ndarray,
    tau_play: float = 1.0,
    use_proof_bounds: bool = False,
) -> tuple[list[int], list[float], list[float] | None]:
    """Sample M=1 fast-step actions and extract raw value/draw predictions from cached network output."""
    v_fast_list = out_fast["v"].float().cpu().tolist()
    dr_fast_list = (
        torch.softmax(out_fast["v_logits"].float(), dim=-1)[:, 1].cpu().tolist()
        if (track_draw_raw and "v_logits" in out_fast)
        else None
    )
    if use_proof_bounds:
        d_msk_dev = torch.from_numpy(game.admissible_fast_masks(states, legal_masks_np)).to(msk_dev.device)
    else:
        d_msk_dev = msk_dev
    if use_fast_temp:
        temps_np = np.array(
            [
                compute_fast_move_temp(
                    int(sl["start_ply"]) + len(sl["tokens"]),
                    temp_early=temp_early,
                    temp_end=temp_end,
                    halflife=temp_halflife,
                    board_rows=game.rows,
                    board_cols=game.cols,
                )
                for sl in slots
            ],
            dtype=np.float32,
        )
        temps_t = torch.from_numpy(temps_np).to(d_msk_dev.device).unsqueeze(1)
        u_f = out_fast["u"].float()
        scaled_u = (u_f / temps_t.clamp(min=1e-4)).masked_fill(~d_msk_dev, -float("inf"))
        probs_t = torch.softmax(scaled_u, dim=-1).masked_fill(~d_msk_dev, 0.0)
        greedy_mask = temps_t.squeeze(1) <= 1e-4
        if bool(greedy_mask.any().item()):
            g_acts = u_f.masked_fill(~d_msk_dev, -float("inf")).argmax(dim=-1)
            g_oh = torch.zeros_like(probs_t)
            g_oh.scatter_(1, g_acts.unsqueeze(1), 1.0)
            g_oh = g_oh.masked_fill(~d_msk_dev, 0.0)
            probs_t = torch.where(greedy_mask.unsqueeze(1), g_oh, probs_t)
        row_s = probs_t.sum(dim=-1, keepdim=True)
        bad = (row_s <= 0.0) | (~torch.isfinite(row_s))
    else:
        if float(tau_play) <= 1e-4:
            scores = out_fast.get("u", out_fast["log_pi"]).float()
            g_acts = scores.masked_fill(~d_msk_dev, -float("inf")).argmax(dim=-1)
            probs_t = torch.zeros_like(scores)
            probs_t.scatter_(1, g_acts.unsqueeze(1), 1.0)
            probs_t = probs_t.masked_fill(~d_msk_dev, 0.0)
        else:
            lp_f = out_fast["log_pi"].float()
            probs_t = torch.softmax(
                lp_f.masked_fill(~d_msk_dev, -float("inf")), dim=-1
            ).masked_fill(~d_msk_dev, 0.0)
        row_s = probs_t.sum(dim=-1, keepdim=True)
        bad = (row_s <= 0.0) | (~torch.isfinite(row_s))
    if bool(bad.any().item()):
        m_f = d_msk_dev.float()
        probs_t = torch.where(bad, m_f / m_f.sum(dim=-1, keepdim=True).clamp(min=1.0), probs_t)
    sampled = torch.multinomial(probs_t, 1).squeeze(1).cpu().tolist()
    return sampled, v_fast_list, dr_fast_list


def _build_gumbel_model_and_eval(
    game: Game,
    cfg: PBBVWConfig,
    device: torch.device,
) -> tuple[BoardTransformer, torch.nn.Module, bool]:
    """Instantiate a Gumbel-AZ BoardTransformer plus optional outer/eval torch.compile wrappers."""
    az_bt_kwargs: dict = dict(
        d_model=cfg.d_model, n_heads=cfg.n_heads, depth=cfg.depth,
        enable_work_head=cfg.use_ews_flow, detach_work_head=not cfg.use_ews_flow,
        arch=cfg.arch, value_bins=cfg.value_bins, pass_token_mode=cfg.pass_token_mode,
        enable_aux_heads=cfg.enable_aux_heads, score_bins=cfg.score_bins,
        cond_mode=cfg.cond_mode, cond_start_layer=cfg.cond_start_layer,
        cond_norm=cfg.cond_norm,
        n_experts=cfg.n_experts, lora_rank=cfg.lora_rank, n_buckets=cfg.n_buckets,
        use_grad_checkpoint=bool(cfg.use_grad_checkpoint),
        rule_cond_modes=int(getattr(game, "rule_cond_modes", 0)),
    )
    if str(cfg.arch).startswith(("u_", "h_")):
        az_bt_kwargs["pos_mode"] = cfg.pos_mode
        az_bt_kwargs["edge_dist_k"] = int(cfg.edge_dist_k)
        az_bt_kwargs["loop_mid_iters"] = cfg.loop_mid_iters
        az_bt_kwargs["d_outer_override"] = int(cfg.d_model)
        az_bt_kwargs["n_heads_override"] = int(cfg.n_heads)
        az_bt_kwargs["stem_mode"] = str(cfg.stem_mode)
        az_bt_kwargs["gate_min_floor"] = float(cfg.gate_min_floor)
        if cfg.d_inner_override is not None:
            az_bt_kwargs["d_inner_override"] = int(cfg.d_inner_override)
        if cfg.n_outer_override is not None:
            az_bt_kwargs["n_outer_override"] = int(cfg.n_outer_override)
        if cfg.ffn_hidden_override is not None:
            az_bt_kwargs["ffn_hidden_override"] = int(cfg.ffn_hidden_override)
    model = BoardTransformer(game, **az_bt_kwargs).to(device)
    if cfg.adaptive_loop_root_iters is not None:
        model.adaptive_loop_root_iters = int(cfg.adaptive_loop_root_iters)
    if cfg.adaptive_loop_leaf_iters is not None:
        model.adaptive_loop_leaf_iters = int(cfg.adaptive_loop_leaf_iters)
    cuda_compile_ok = False
    if device.type == "cuda" and hasattr(torch, "compile"):
        try:
            cuda_compile_ok = int(torch.cuda.get_device_capability(device)[0]) >= 7
        except Exception:
            cuda_compile_ok = False
    compile_train_active = False
    if cfg.compile_train and cuda_compile_ok:
        _bump_dynamo_recompile_limit(128)
        ft_cfg = getattr(getattr(torch, "_functorch", None), "config", None)
        if ft_cfg is not None and hasattr(ft_cfg, "backward_pass_autocast"):
            ft_cfg.backward_pass_autocast = "off"
        compile_train_active = bool(model.enable_train_outer_compile(mode=cfg.compile_train_mode))
    eval_model = (
        CompiledEvalWrapper(model, mode=cfg.compile_eval_mode)
        if (cfg.compile_eval and cuda_compile_ok)
        else model
    )
    return model, eval_model, compile_train_active


def _new_sp_slot(st: Any, start_ply: int, *, opening=(), opening_rounds=(), source="initial") -> dict:
    """Allocate a fresh self-play game slot starting from `st` at `start_ply`."""
    return {
        "state": st, "start_ply": int(start_ply), "states": [],
        "moves": list(opening), "rounds": list(opening_rounds), "source": source, "searches": [],
        "tokens": [], "masks": [], "pis": [], "vmix": [], "vraw": [],
        "draw_raw": [], "log_work": [], "kl": [], "is_full": [],
        "intra_tokens": [], "intra_masks": [], "intra_pis": [], "intra_w": [],
    }


def _filter_opening_candidates(game: Game, acts: tuple[int, ...], box_margin: int) -> tuple[int, ...]:
    margin = max(0, int(box_margin))
    if (
        margin > 0
        and getattr(game, "action_mode", "") in ("place", "place_pass")
        and game.rows > 2 * margin
        and game.cols > 2 * margin
    ):
        box_acts = tuple(
            int(a)
            for a in acts
            if 0 <= int(a) < game.n_cells
            and margin <= (int(a) // game.cols) < (game.rows - margin)
            and margin <= (int(a) % game.cols) < (game.cols - margin)
        )
        if box_acts:
            return box_acts
    return acts


def _select_wdl_balanced_opening(
    game: Game,
    *,
    eval_model: torch.nn.Module | None,
    device: torch.device | None,
    amp_dtype: torch.dtype | None,
    max_plies: int,
    box_margin: int,
    n_candidates: int,
    draw_penalty: float,
    temp: float,
    eps: float,
    rng: np.random.Generator,
) -> tuple[Any, list[int], int]:
    """Generate a rule-only opening and balance the final ply using batched WDL imbalance cost."""
    st = game.sample_initial_state(rng)
    moves = []
    k_total = int(rng.integers(1, max(1, int(max_plies)) + 1))
    for _ in range(max(0, k_total - 1)):
        acts = game.legal_actions(st)
        if not acts:
            return st, moves, 0
        cand = _filter_opening_candidates(game, acts, box_margin)
        act = int(cand[int(rng.integers(0, len(cand)))])
        nxt = game.step(st, act)
        if game.terminal_value(nxt) is not None:
            break
        st = nxt
        moves.append(act)

    acts_last = game.legal_actions(st)
    if not acts_last:
        return st, moves, 0
    cand_last = _filter_opening_candidates(game, acts_last, box_margin)
    k_pick = min(len(cand_last), max(2, int(n_candidates)))
    chosen_idxs = rng.choice(len(cand_last), size=k_pick, replace=False)
    cand_pairs: list[tuple[int, Any]] = []
    for idx_c in chosen_idxs:
        act_c = int(cand_last[int(idx_c)])
        nxt_c = game.step(st, act_c)
        if game.terminal_value(nxt_c) is None:
            cand_pairs.append((act_c, nxt_c))
    if not cand_pairs:
        return st, moves, 0
    if len(cand_pairs) == 1 or eval_model is None or device is None:
        sel = int(rng.integers(0, len(cand_pairs)))
        return cand_pairs[sel][1], [*moves, cand_pairs[sel][0]], 0

    tok_c = torch.from_numpy(np.stack([game.encode_tokens(nxt_c) for _, nxt_c in cand_pairs], axis=0)).to(device)
    msk_c = torch.from_numpy(np.stack([game.legal_mask(nxt_c) for _, nxt_c in cand_pairs], axis=0)).to(device)
    root_it = getattr(eval_model, "adaptive_loop_root_iters", None)
    was_training = eval_model.training
    eval_model.eval()
    try:
        with torch.no_grad():
            out_c = _forward_model(eval_model, tok_c, msk_c, tau=1.0, amp_dtype=amp_dtype, n_iters=root_it)
    finally:
        eval_model.train(was_training)
    ev_used = int(len(cand_pairs))

    if "v_logits" in out_c and int(out_c["v_logits"].shape[-1]) == 3:
        probs_wdl = torch.softmax(out_c["v_logits"].float(), dim=-1).cpu().numpy()
        v_abs = np.abs(probs_wdl[:, 2] - probs_wdl[:, 0])
        p_d = probs_wdl[:, 1]
    else:
        v_abs = np.abs(out_c["v"].float().cpu().numpy())
        p_d = np.zeros_like(v_abs)

    cost = v_abs + float(draw_penalty) * p_d
    pool_idxs = np.arange(len(cand_pairs), dtype=np.int64)
    logits = -cost[pool_idxs] / max(1e-3, float(temp))
    logits -= float(np.max(logits))
    w_b = np.exp(logits)
    w_sum = float(w_b.sum())
    if w_sum > 0.0 and math.isfinite(w_sum):
        w_b = w_b / w_sum
        eps_c = min(1.0, max(0.0, float(eps)))
        p_pick = (1.0 - eps_c) * w_b + (eps_c / float(len(pool_idxs)))
        sel_rel = int(rng.choice(len(pool_idxs), p=p_pick))
    else:
        sel_rel = int(rng.integers(0, len(pool_idxs)))
    sel = int(pool_idxs[sel_rel])
    return cand_pairs[sel][1], [*moves, cand_pairs[sel][0]], ev_used


def _spawn_gumbel_sp_slot(
    game: Game,
    *,
    external_restart_states: list[tuple] | None = None,
    model_round: int = -1,
    external_restart_prob: float = 0.0,
    rgsc_pool: RegretStatePool | None = None,
    rgsc_prob: float = 0.0,
    allow_rgsc: bool = False,
    random_opening_prob: float = 0.0,
    random_opening_max_plies: int = 0,
    random_opening_box_margin: int = 0,
    balanced_opening_prob: float = 0.0,
    balanced_opening_candidates: int = 8,
    balanced_opening_draw_penalty: float = 0.30,
    balanced_opening_temp: float = 0.15,
    balanced_opening_eps: float = 0.15,
    eval_model: torch.nn.Module | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    out_evals: list[int] | None = None,
    rng: np.random.Generator,
) -> tuple[dict, bool, bool]:
    """Sample either an external restart, an RGSC regret restart, WDL-balanced opening, or rule-only start."""
    if external_restart_states and float(external_restart_prob) > 0.0 and float(rng.random()) < float(external_restart_prob):
        es_state, moves = external_restart_states[int(rng.integers(0, len(external_restart_states)))]
        if out_evals is not None:
            out_evals.append(0)
        return _new_sp_slot(es_state, len(moves), opening=moves, opening_rounds=[-1]*len(moves), source="book"), True, False
    if allow_rgsc and rgsc_pool is not None and len(rgsc_pool) >= 32 and rgsc_pool.valid_count() > 0 and float(rng.random()) < float(rgsc_prob):
        (rs_state, moves, rounds), rs_ply = rgsc_pool.sample(rng)
        if out_evals is not None:
            out_evals.append(0)
        return _new_sp_slot(rs_state, rs_ply, opening=moves, opening_rounds=rounds, source="rgsc"), False, True

    bal_p = max(0.0, float(balanced_opening_prob))
    rand_p = max(0.0, float(random_opening_prob))
    eff_bal_p = bal_p if (eval_model is not None and bal_p > 0.0 and int(random_opening_max_plies) > 0) else 0.0
    eff_rand_p = rand_p if (rand_p > 0.0 and int(random_opening_max_plies) > 0) else 0.0
    u_open = float(rng.random()) if (eff_bal_p > 0.0 or eff_rand_p > 0.0) else 1.0
    if eff_bal_p > 0.0 and u_open < eff_bal_p:
        st, moves, ev_used = _select_wdl_balanced_opening(
            game,
            eval_model=eval_model,
            device=device,
            amp_dtype=amp_dtype,
            max_plies=int(random_opening_max_plies),
            box_margin=int(random_opening_box_margin),
            n_candidates=int(balanced_opening_candidates),
            draw_penalty=float(balanced_opening_draw_penalty),
            temp=float(balanced_opening_temp),
            eps=float(balanced_opening_eps),
            rng=rng,
        )
        if out_evals is not None:
            out_evals.append(int(ev_used))
        return _new_sp_slot(st, len(moves), opening=moves, opening_rounds=[-1]*(len(moves)-1) + ([model_round if ev_used else -1] if moves else []), source="balanced"), False, False

    st = game.sample_initial_state(rng)
    moves = []
    if eff_rand_p > 0.0 and u_open < (eff_bal_p + eff_rand_p):
        n_open = int(rng.integers(1, int(random_opening_max_plies) + 1))
        for _ in range(n_open):
            acts = game.legal_actions(st)
            if not acts:
                break
            cand = _filter_opening_candidates(game, acts, random_opening_box_margin)
            act = int(cand[int(rng.integers(0, len(cand)))])
            nxt = game.step(st, act)
            if game.terminal_value(nxt) is not None:
                break
            st = nxt
            moves.append(act)
    if out_evals is not None:
        out_evals.append(0)
    return _new_sp_slot(st, len(moves), opening=moves, opening_rounds=[-1]*len(moves), source="random" if moves else "initial"), False, False


def finished_game_rows(game, cfg, sl, nxt):
    term = game.terminal_value(nxt)
    length = len(sl["tokens"])
    store_intra = cfg.intra_tree_policy
    store_opp = cfg.enable_aux_heads and cfg.opp_policy_weight > 0
    t_even = (
        game.terminal_ownership_tokens(nxt).astype(np.uint8)
        if cfg.ownership_mode == "area"
        else game.terminal_field_tokens(nxt).astype(np.uint8)
    )
    t_odd = game.flip_tokens(t_even).astype(np.uint8)
    term_f64 = float(term)
    is_draw_term = 1.0 if abs(term_f64) <= 0.5 else 0.0
    term_margin = float(game.terminal_score_margin(nxt))
    rem_par_arr = (length - np.arange(length, dtype=np.int64)) & 1
    scores_all = np.where(rem_par_arr == 0, term_margin, -term_margin).astype(np.float32)
    gamma = max(0.0, min(0.99, 1.0 - 1.0 / max(1.0, float(cfg.st_value_horizon))))
    hps = np.asarray(sl["is_full"], dtype=bool)
    st_vs_all = np.zeros((length,), dtype=np.float32)
    if cfg.enable_aux_heads and cfg.st_value_weight > 0:
        running_st = term_f64
        for t in range(length - 1, -1, -1):
            v_step_t = float(sl["vmix"][t]) if hps[t] else float(sl["vraw"][t])
            running_st = (1.0 - gamma) * v_step_t + gamma * (-running_st)
            st_vs_all[t] = float(max(-1.0, min(1.0, running_st)))
    has_opp_all = np.zeros((length,), dtype=bool)
    if length > 1:
        has_opp_all[:-1] = hps[1:]
    opp_pis_all = np.zeros((length, game.n_actions), dtype=np.float32) if store_opp else None
    if opp_pis_all is not None:
        for t in np.flatnonzero(has_opp_all).tolist():
            opp_pis_all[t] = sl["pis"][t + 1]
    surp_all = np.clip(np.asarray(sl["kl"], dtype=np.float32), 0.05, 5.0)
    vs, dps = _compute_consistent_traj_wdl(
        term_f64, is_draw_term, sl["is_full"], sl["vmix"], sl["vraw"], sl["draw_raw"],
        mode=cfg.value_target_mode, td_lambda=cfg.value_td_lambda,
    )
    batch_dict: dict[str, Any] | None = None
    if cfg.train_fast_value_field:
        pis_all = np.zeros((length, game.n_actions), dtype=np.float32)
        for t in np.flatnonzero(hps).tolist():
            pis_all[t] = sl["pis"][t]
        flds = np.where((rem_par_arr == 0)[:, None], t_even, t_odd).astype(np.uint8, copy=False)
        lws = np.asarray(sl["log_work"], dtype=np.float32)
        batch_dict = {
            "tokens": np.stack(sl["tokens"], axis=0).astype(np.uint8, copy=False),
            "masks": np.stack(sl["masks"], axis=0).astype(bool, copy=False),
            "pis": pis_all,
            "vs": vs,
            "fields": flds,
            "has_pi": hps,
            "log_works": lws,
            "draw_probs": dps,
            "scores": scores_all,
            "st_vs": st_vs_all,
            "opp_pis": opp_pis_all,
            "has_opp_pi": has_opp_all,
            "surprise_ws": surp_all,
            "intra_tokens": np.stack(sl["intra_tokens"], axis=0).astype(np.uint8, copy=False) if store_intra else None,
            "intra_masks": np.stack(sl["intra_masks"], axis=0).astype(bool, copy=False) if store_intra else None,
            "intra_pis": np.stack(sl["intra_pis"], axis=0).astype(np.float32, copy=False) if store_intra else None,
            "intra_ws": np.asarray(sl["intra_w"], dtype=np.float32) if store_intra else None,
        }
    else:
        keep_arr = np.flatnonzero(hps)
        if len(keep_arr):
            keep_list = keep_arr.tolist()
            rem_par_kept = rem_par_arr[keep_arr]
            flds = np.where((rem_par_kept == 0)[:, None], t_even, t_odd).astype(np.uint8, copy=False)
            lws = np.asarray([sl["log_work"][t] for t in keep_list], dtype=np.float32)
            batch_dict = {
                "tokens": np.stack([sl["tokens"][t] for t in keep_list], axis=0).astype(np.uint8, copy=False),
                "masks": np.stack([sl["masks"][t] for t in keep_list], axis=0).astype(bool, copy=False),
                "pis": np.stack([sl["pis"][t] for t in keep_list], axis=0).astype(np.float32, copy=False),
                "vs": vs[keep_arr],
                "fields": flds,
                "has_pi": None,
                "log_works": lws,
                "draw_probs": dps[keep_arr],
                "scores": scores_all[keep_arr],
                "st_vs": st_vs_all[keep_arr],
                "opp_pis": opp_pis_all[keep_arr] if opp_pis_all is not None else None,
                "has_opp_pi": has_opp_all[keep_arr],
                "surprise_ws": surp_all[keep_arr],
                "intra_tokens": np.stack([sl["intra_tokens"][t] for t in keep_list], axis=0).astype(np.uint8, copy=False) if store_intra else None,
                "intra_masks": np.stack([sl["intra_masks"][t] for t in keep_list], axis=0).astype(bool, copy=False) if store_intra else None,
                "intra_pis": np.stack([sl["intra_pis"][t] for t in keep_list], axis=0).astype(np.float32, copy=False) if store_intra else None,
                "intra_ws": np.asarray([sl["intra_w"][t] for t in keep_list], dtype=np.float32) if store_intra else None,
            }
    return batch_dict


def collect_gumbel_selfplay_batch(
    game: Game,
    cfg: PBBVWConfig,
    eval_model: torch.nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    sp_slots: list[dict],
    *,
    target_evals: int | None,
    tau_play: float,
    tau_m: float,
    rng: np.random.Generator,
    model_round: int = 0,
    out_records: list | None = None,
    emit_trajectory: Callable[[dict[str, Any]], None],
    external_restart_states: list[tuple] | None = None,
    external_restart_prob: float = 0.0,
    rgsc_pool: RegretStatePool | None = None,
) -> dict[str, Any]:
    """Play to the evaluation budget, or finish exactly the supplied slots when no budget is given."""
    sp_evals = 0
    sp_root_evals = 0
    sp_leaf_evals = 0
    sp_trajs = 0
    sp_vol_term = 0
    sp_lt60 = 0
    sp_end_pieces: list[int] = []
    sp_lengths: list[int] = []
    batches_played = 0
    sp_steps = 0
    sp_fast_steps = 0
    sp_vol_promos = 0
    sp_vol_promo_pass_kept = 0
    sp_vol_promo_evals = 0
    sp_vol_promo_sec = 0.0
    unc_slots = 0.0
    unc_p_sum = 0.0
    unc_h_sum = 0.0
    unc_var_sum = 0.0
    unc_td_sum = 0.0
    dag_hits = 0
    rgsc_restarts = 0
    ext_restarts = 0
    intra_trees_seen = 0
    intra_valid_trees = 0
    intra_n1_trees = 0
    intra_w_sum = 0.0
    intra_elig_sum = 0

    budget = math.inf if target_evals is None else int(target_evals)
    if budget <= 0:
        return {
            "evals": 0, "root_evals": 0, "leaf_evals": 0,
            "sp_trajs": 0, "sp_vol_term": 0, "sp_lt60": 0,
            "sp_end_pieces": sp_end_pieces, "sp_lengths": sp_lengths,
            "sp_steps": 0, "sp_fast_steps": 0,
            "sp_vol_promos": 0, "sp_vol_promo_pass_kept": 0, "sp_vol_promo_evals": 0, "sp_vol_promo_sec": 0.0,
            "unc_slots": 0.0, "unc_p_sum": 0.0, "unc_h_sum": 0.0, "unc_var_sum": 0.0, "unc_td_sum": 0.0,
            "dag_hits": 0, "rgsc_restarts": 0, "ext_restarts": 0,
            "intra_trees_seen": 0, "intra_valid_trees": 0, "intra_n1_trees": 0, "intra_w_sum": 0.0, "intra_elig_sum": 0,
        }

    store_intra = bool(cfg.intra_tree_policy)
    use_unc = str(cfg.p_full_mode) in ("uncertainty", "uncertainty_v2")
    use_fast_temp = float(cfg.fast_move_temp_early) > 0.0 or float(cfg.fast_move_temp_end) > 0.0
    track_draw_raw = int(cfg.value_bins) == 3

    while sp_slots and sp_evals < budget:
        rem = budget - sp_evals
        if target_evals is None:
            batch_slots = sp_slots
        else:
            slot_cap = rem if cfg.n_evals_fast <= 1 else max(1, (rem + cfg.n_evals_fast - 1) // cfg.n_evals_fast)
            batch_slots = sp_slots[:slot_cap]
        batches_played += 1
        ended = []
        cur_states = [sl["state"] for sl in batch_slots]
        sp_steps += len(batch_slots)

        evidence = [{} for _ in batch_slots]
        chosen_acts = [0] * len(batch_slots)
        tok_map: dict[int, np.ndarray] = {}
        msk_map: dict[int, np.ndarray] = {}
        pi_map: dict[int, np.ndarray] = {}
        vm_map: dict[int, float] = {}
        vr_map: dict[int, float] = {}
        dr_map: dict[int, float] = {}
        lw_map: dict[int, float] = {}
        kl_map: dict[int, float] = {}
        is_full_map: dict[int, bool] = {}
        itok_map: dict[int, np.ndarray] = {}
        imsk_map: dict[int, np.ndarray] = {}
        ipi_map: dict[int, np.ndarray] = {}
        iw_map: dict[int, float] = {}
        zero_itok = np.zeros((game.n_cells,), dtype=np.uint8)
        zero_imsk = np.zeros((game.n_actions,), dtype=bool)
        zero_ipi = np.zeros((game.n_actions,), dtype=np.float32)

        def _run_full_and_populate(
            target_idxs: list[int],
            *,
            reuse_tok_mask: bool = False,
            precomputed_root_out: dict[str, torch.Tensor] | None = None,
        ) -> tuple[int, list[int]]:
            nonlocal sp_evals, sp_root_evals, sp_leaf_evals, dag_hits
            nonlocal intra_trees_seen, intra_valid_trees, intra_n1_trees, intra_w_sum, intra_elig_sum
            t_states = [cur_states[i] for i in target_idxs]
            t_kls: list[float] = []
            t_draws: list[float] | None = [] if track_draw_raw else None
            t_intra: dict[str, np.ndarray] = {}
            trees = []
            t_best, t_pis, t_vmix, t_vraw, t_lw, ev_used, d_hits = gumbel_search_batch(
                game, t_states, eval_model, device,
                n_evals_per_root=cfg.n_evals_full,
                max_considered_actions=cfg.max_considered_actions,
                tau_model=tau_m,
                c_visit=cfg.c_visit, c_scale=cfg.c_scale,
                add_gumbel=True,
                use_proof_bounds=cfg.use_proof_bounds,
                use_dag=cfg.use_dag,
                return_stats=True,
                seed=int(rng.integers(1, 2**31 - 1)),
                amp_dtype=amp_dtype,
                out_trees=trees if out_records is not None else None,
                out_kl_surprise=t_kls,
                out_intra=t_intra if store_intra else None,
                intra_min_visits=cfg.intra_tree_min_visits,
                intra_scale_mode=cfg.intra_scale_mode,
                intra_seed=int(rng.integers(1, 2**31 - 1)) if store_intra else None,
                out_draw_probs=t_draws,
                precomputed_root_out=precomputed_root_out,
            )
            sp_evals += ev_used
            r_ev = min(int(ev_used), len(target_idxs))
            sp_root_evals += r_ev
            sp_leaf_evals += int(ev_used) - r_ev
            dag_hits += d_hits
            if store_intra and t_intra:
                ws_f = t_intra["weights"]
                vis_f = t_intra["visits"]
                el_f = t_intra["eligible"]
                intra_trees_seen += int(ws_f.shape[0])
                intra_valid_trees += int((ws_f > 0.0).sum())
                intra_n1_trees += int(((ws_f > 0.0) & (vis_f == 1)).sum())
                intra_w_sum += float(ws_f.sum())
                intra_elig_sum += int(el_f.sum())
            for row_k, i in enumerate(target_idxs):
                if out_records is not None:
                    evidence[i] = dict(edges=trees[row_k][0], root_q=trees[row_k][1], policy=t_pis[row_k][game.legal_mask(t_states[row_k])],
                                       intra=int(t_intra["node"][row_k]) if store_intra else 0,
                                       promoted=reuse_tok_mask and precomputed_root_out is None)
                chosen_acts[i] = int(t_best[row_k])
                if not reuse_tok_mask:
                    tok_map[i] = game.encode_tokens(cur_states[i])
                    msk_map[i] = game.legal_mask(cur_states[i])
                pi_map[i] = t_pis[row_k].astype(np.float32)
                vm_map[i] = float(t_vmix[row_k])
                vr_map[i] = float(t_vraw[row_k])
                dr_map[i] = float(t_draws[row_k]) if (t_draws is not None and row_k < len(t_draws)) else 0.0
                lw_map[i] = float(t_lw[row_k])
                kl_map[i] = float(t_kls[row_k]) if row_k < len(t_kls) else 0.0
                is_full_map[i] = True
                if store_intra and t_intra and float(t_intra["weights"][row_k]) > 0.0:
                    itok_map[i] = t_intra["tokens"][row_k]
                    imsk_map[i] = t_intra["masks"][row_k]
                    ipi_map[i] = t_intra["pis"][row_k]
                    iw_map[i] = float(t_intra["weights"][row_k])
                else:
                    itok_map[i] = zero_itok
                    imsk_map[i] = zero_imsk
                    ipi_map[i] = zero_ipi
                    iw_map[i] = 0.0
            return int(ev_used), [int(x) for x in t_best]

        if use_unc:
            all_toks = np.stack([game.encode_tokens(s) for s in cur_states], axis=0)
            all_msks = np.stack([game.legal_mask(s) for s in cur_states], axis=0)
            tok_all_dev = torch.from_numpy(all_toks).to(device)
            msk_all_dev = torch.from_numpy(all_msks).to(device)
            root_it = getattr(eval_model, "adaptive_loop_root_iters", None)
            with torch.no_grad():
                out_all = _forward_model(eval_model, tok_all_dev, msk_all_dev, tau=tau_m, amp_dtype=amp_dtype, n_iters=root_it)
            if rem >= cfg.n_evals_full:
                v_all_np = out_all["v"].float().cpu().numpy()
                v_var_np = _compute_outcome_var_from_out(out_all, v_all_np)
                prev_v_np = np.array([float(sl["vraw"][-1]) if sl["vraw"] else 0.0 for sl in batch_slots], dtype=np.float64)
                has_prev_np = np.array([bool(sl["vraw"]) for sl in batch_slots], dtype=bool)
                p_vec, unc_st = compute_uncertainty_full_probs(
                    out_all["log_pi"].float().cpu().numpy(),
                    all_msks,
                    v_all_np,
                    v_var_np,
                    prev_v_np,
                    has_prev_np,
                    p_target=float(cfg.p_full_search),
                    p_min=float(cfg.unc_p_min),
                    p_max=float(cfg.unc_p_max),
                    beta=float(cfg.unc_beta),
                    w_entropy=float(cfg.unc_w_entropy),
                    w_v_var=float(cfg.unc_w_v_var),
                    w_td_jump=float(cfg.unc_w_td_jump),
                    mode=str(cfg.p_full_mode),
                )
                w_u = float(len(batch_slots))
                unc_slots += w_u
                unc_p_sum += w_u * unc_st["sp_unc_p_mean"]
                unc_h_sum += w_u * unc_st["sp_unc_entropy_mean"]
                unc_var_sum += w_u * unc_st["sp_unc_v_var_mean"]
                unc_td_sum += w_u * unc_st["sp_unc_td_jump_mean"]
                full_flags = rng.random(len(batch_slots)) < p_vec
            else:
                full_flags = np.zeros((len(batch_slots),), dtype=bool)
            full_idxs = [i for i, fl in enumerate(full_flags) if fl]
            fast_idxs = [i for i, fl in enumerate(full_flags) if not fl]
            if full_idxs and (sp_evals + len(fast_idxs) + len(full_idxs) * cfg.n_evals_full <= budget + cfg.n_evals_full * 2):
                for i in full_idxs:
                    tok_map[i] = all_toks[i]
                    msk_map[i] = all_msks[i]
                full_t = torch.tensor(full_idxs, dtype=torch.long, device=device)
                sub_full_out = {
                    k: v.index_select(0, full_t)
                    for k, v in out_all.items()
                    if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == len(batch_slots)
                }
                _run_full_and_populate(full_idxs, reuse_tok_mask=True, precomputed_root_out=sub_full_out)
            else:
                fast_idxs = list(range(len(batch_slots)))
        else:
            full_flags = rng.random(len(batch_slots)) < (cfg.p_full_search if rem >= cfg.n_evals_full else 0.0)
            full_idxs = [i for i, fl in enumerate(full_flags) if fl]
            fast_idxs = [i for i, fl in enumerate(full_flags) if not fl]
            if full_idxs and (sp_evals + len(full_idxs) * cfg.n_evals_full <= budget + cfg.n_evals_full * 2):
                _run_full_and_populate(full_idxs, reuse_tok_mask=False)
            else:
                fast_idxs = list(range(len(batch_slots)))

        if fast_idxs:
            sp_fast_steps += len(fast_idxs)
            if int(cfg.n_evals_fast) > 1:
                kf_draws: list[float] | None = [] if track_draw_raw else None
                fast_trees = []
                kf_best, kf_pis, _, kf_vraw, _, kf_ev_used, kf_dh = gumbel_search_batch(
                    game,
                    [cur_states[i] for i in fast_idxs],
                    eval_model,
                    device,
                    out_trees=fast_trees if out_records is not None else None,
                    n_evals_per_root=int(cfg.n_evals_fast),
                    max_considered_actions=cfg.max_considered_actions,
                    tau_model=1.0,
                    c_visit=cfg.c_visit,
                    c_scale=cfg.c_scale,
                    add_gumbel=bool(cfg.fast_search_add_gumbel),
                    use_proof_bounds=cfg.use_proof_bounds,
                    use_dag=cfg.use_dag,
                    return_stats=True,
                    seed=int(rng.integers(1, 2**31 - 1)),
                    amp_dtype=amp_dtype,
                    out_draw_probs=kf_draws,
                )
                sp_evals += kf_ev_used
                r_kf = min(int(kf_ev_used), len(fast_idxs))
                sp_root_evals += r_kf
                sp_leaf_evals += int(kf_ev_used) - r_kf
                dag_hits += kf_dh
                for row_k, i in enumerate(fast_idxs):
                    msk_i = game.legal_mask(cur_states[i])
                    if use_fast_temp:
                        ply_i = int(batch_slots[i]["start_ply"]) + len(batch_slots[i]["tokens"])
                        temp_i = compute_fast_move_temp(
                            ply_i,
                            temp_early=cfg.fast_move_temp_early,
                            temp_end=cfg.fast_move_temp_end,
                            halflife=cfg.fast_move_temp_halflife,
                            board_rows=game.rows,
                            board_cols=game.cols,
                        )
                    else:
                        temp_i = float(tau_play)
                    if temp_i > 1e-4:
                        pi_arr = np.asarray(kf_pis[row_k], dtype=np.float64)
                        valid_acts = np.flatnonzero(msk_i & (pi_arr > 0.0) & np.isfinite(pi_arr))
                        if len(valid_acts) > 1:
                            scaled_logits = np.log(pi_arr[valid_acts]) / temp_i
                            scaled_logits -= float(np.max(scaled_logits))
                            weights = np.exp(scaled_logits)
                            w_sum = float(weights.sum())
                            if w_sum > 0.0 and math.isfinite(w_sum):
                                act_i = int(rng.choice(valid_acts, p=(weights / w_sum)))
                            else:
                                act_i = int(kf_best[row_k])
                        else:
                            act_i = int(kf_best[row_k])
                    else:
                        act_i = int(kf_best[row_k])
                    if out_records is not None:
                        evidence[i] = dict(edges=fast_trees[row_k][0], root_q=fast_trees[row_k][1])
                    chosen_acts[i] = act_i
                    tok_map[i] = game.encode_tokens(cur_states[i])
                    msk_map[i] = msk_i
                    pi_map[i] = np.empty(0, dtype=np.float32)
                    vm_map[i] = 0.0
                    vr_map[i] = float(kf_vraw[row_k])
                    dr_map[i] = float(kf_draws[row_k]) if (kf_draws is not None and row_k < len(kf_draws)) else 0.0
                    lw_map[i] = 0.0
                    kl_map[i] = 0.0
                    is_full_map[i] = False
                    itok_map[i] = zero_itok
                    imsk_map[i] = zero_imsk
                    ipi_map[i] = zero_ipi
                    iw_map[i] = 0.0
            else:
                fast_net_tau = 1.0 if (use_fast_temp or float(tau_play) <= 1e-4) else float(tau_play)
                if use_unc:
                    fast_t = torch.tensor(fast_idxs, dtype=torch.long, device=device)
                    sub_fast_out = {
                        k: v.index_select(0, fast_t)
                        for k, v in out_all.items()
                        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == len(batch_slots)
                    }
                    msk_dev = msk_all_dev.index_select(0, fast_t)
                    if fast_net_tau != 1.0:
                        sub_fast_out = rescale_policy_outputs_for_tau(sub_fast_out, msk_dev, fast_net_tau)
                    f_toks = all_toks[fast_idxs]
                    f_msks = all_msks[fast_idxs]
                else:
                    f_toks = np.stack([game.encode_tokens(cur_states[i]) for i in fast_idxs], axis=0)
                    f_msks = np.stack([game.legal_mask(cur_states[i]) for i in fast_idxs], axis=0)
                    tok_dev = torch.from_numpy(f_toks).to(device)
                    msk_dev = torch.from_numpy(f_msks).to(device)
                    root_it_fast = getattr(eval_model, "adaptive_loop_root_iters", None)
                    with torch.no_grad():
                        sub_fast_out = _forward_model(
                            eval_model,
                            tok_dev,
                            msk_dev,
                            tau=fast_net_tau,
                            amp_dtype=amp_dtype,
                            n_iters=root_it_fast,
                        )
                observe(game, [cur_states[i] for i in fast_idxs], sub_fast_out, fast_net_tau, amp_dtype)
                sampled, v_fast_list, dr_fast_list = _sample_fast_moves_from_out(
                    sub_fast_out,
                    msk_dev,
                    [batch_slots[i] for i in fast_idxs],
                    game,
                    use_fast_temp=use_fast_temp,
                    temp_early=cfg.fast_move_temp_early,
                    temp_end=cfg.fast_move_temp_end,
                    temp_halflife=cfg.fast_move_temp_halflife,
                    track_draw_raw=track_draw_raw,
                    states=[cur_states[i] for i in fast_idxs],
                    legal_masks_np=f_msks,
                    tau_play=tau_play,
                    use_proof_bounds=bool(cfg.use_proof_bounds),
                )
                sp_evals += len(fast_idxs)
                sp_root_evals += len(fast_idxs)
                for row_k, i in enumerate(fast_idxs):
                    chosen_acts[i] = int(sampled[row_k])
                    tok_map[i] = f_toks[row_k]
                    msk_map[i] = f_msks[row_k]
                    pi_map[i] = np.empty(0, dtype=np.float32)
                    vm_map[i] = 0.0
                    vr_map[i] = float(v_fast_list[row_k])
                    dr_map[i] = float(dr_fast_list[row_k]) if dr_fast_list is not None else 0.0
                    lw_map[i] = 0.0
                    kl_map[i] = 0.0
                    is_full_map[i] = False
                    itok_map[i] = zero_itok
                    imsk_map[i] = zero_imsk
                    ipi_map[i] = zero_ipi
                    iw_map[i] = 0.0
                if cfg.promote_voluntary_end_fast:
                    promo_idxs = [
                        i
                        for row_k, i in enumerate(fast_idxs)
                        if game.is_voluntary_end_step(cur_states[i], int(sampled[row_k]), f_msks[row_k])
                    ]
                    if promo_idxs:
                        t_promo0 = perf_counter()
                        p_ev_used, p_best = _run_full_and_populate(promo_idxs, reuse_tok_mask=True)
                        sp_vol_promos += len(promo_idxs)
                        sp_vol_promo_evals += int(p_ev_used)
                        for act_p, i in zip(p_best, promo_idxs):
                            if game.is_voluntary_end_step(cur_states[i], int(act_p), msk_map[i]):
                                sp_vol_promo_pass_kept += 1
                        sp_vol_promo_sec += float(perf_counter() - t_promo0)

        for i, sl in enumerate(batch_slots):
            act = chosen_acts[i]
            sl["moves"].append(act)
            sl["rounds"].append(model_round)
            if out_records is not None:
                evidence[i]["precision"] = str(amp_dtype).removeprefix("torch.") if amp_dtype else "float32"
                sl["searches"].append(evidence[i])
            if rgsc_pool is not None:
                sl["states"].append(cur_states[i])
            sl["tokens"].append(tok_map[i])
            sl["masks"].append(msk_map[i])
            sl["pis"].append(pi_map[i])
            sl["vmix"].append(vm_map[i])
            sl["vraw"].append(vr_map[i])
            sl["draw_raw"].append(dr_map.get(i, 0.0))
            sl["log_work"].append(lw_map[i])
            sl["kl"].append(kl_map[i])
            sl["is_full"].append(is_full_map[i])
            if store_intra:
                sl["intra_tokens"].append(itok_map[i])
                sl["intra_masks"].append(imsk_map[i])
                sl["intra_pis"].append(ipi_map[i])
                sl["intra_w"].append(iw_map[i])
            nxt = game.step(cur_states[i], act)
            term = game.terminal_value(nxt)
            if term is not None:
                length = len(sl["tokens"])
                abs_len_sp = int(sl["start_ply"]) + length
                vol_term = bool(game.is_voluntary_termination(cur_states[i], act, nxt))
                end_pieces = int(game.piece_count(nxt))
                sp_trajs += 1
                sp_lengths.append(abs_len_sp)
                if vol_term:
                    sp_vol_term += 1
                if abs_len_sp < 60:
                    sp_lt60 += 1
                sp_end_pieces.append(end_pieces)
                if rgsc_pool is not None and length >= 4 and len(sl.get("states", ())) == length:
                    for t in range(length):
                        abs_ply = int(sl["start_ply"]) + t
                        if abs_ply >= 4 and t < length - 2:
                            z_t = float(term) if ((length - t) % 2 == 0) else -float(term)
                            vr_t = float(sl["vraw"][t])
                            reg = abs(z_t - vr_t) + (0.5 * abs(float(sl["vmix"][t]) - vr_t) if sl["is_full"][t] else 0.0)
                            if reg >= 0.35:
                                rgsc_pool.add((sl["states"][t], tuple(sl["moves"][:abs_ply]), tuple(sl["rounds"][:abs_ply])), abs_ply, reg)
                batch_dict = finished_game_rows(game, cfg, sl, nxt)
                if out_records is not None:
                    out_records.append(pack_game(game,sl,term))
                emit_trajectory({
                    "batch": batch_dict, "slot": sl, "terminal": term,
                    "abs_len": abs_len_sp,
                    "vol_term": vol_term,
                    "end_pieces": end_pieces,
                })
                if target_evals is None:
                    ended.append(i)
                    continue
                bal_evals: list[int] = []
                can_bal_eval = (
                    float(cfg.balanced_opening_prob) > 0.0
                    and (sp_evals + max(2, int(cfg.balanced_opening_candidates)) <= budget + int(cfg.n_evals_full) * 2)
                )
                new_slot, used_ext, used_rgsc = _spawn_gumbel_sp_slot(
                    game,
                    model_round=model_round,
                    external_restart_states=external_restart_states,
                    external_restart_prob=external_restart_prob,
                    rgsc_pool=rgsc_pool,
                    rgsc_prob=cfg.rgsc_prob,
                    allow_rgsc=True,
                    random_opening_prob=cfg.random_opening_prob,
                    random_opening_max_plies=cfg.random_opening_max_plies,
                    random_opening_box_margin=cfg.random_opening_box_margin,
                    balanced_opening_prob=cfg.balanced_opening_prob,
                    balanced_opening_candidates=cfg.balanced_opening_candidates,
                    balanced_opening_draw_penalty=cfg.balanced_opening_draw_penalty,
                    balanced_opening_temp=cfg.balanced_opening_temp,
                    balanced_opening_eps=cfg.balanced_opening_eps,
                    eval_model=(eval_model if can_bal_eval else None),
                    device=(device if can_bal_eval else None),
                    amp_dtype=(amp_dtype if can_bal_eval else None),
                    out_evals=bal_evals,
                    rng=rng,
                )
                if bal_evals and int(bal_evals[0]) > 0:
                    open_ev = int(bal_evals[0])
                    sp_evals += open_ev
                    sp_root_evals += open_ev
                if used_ext:
                    ext_restarts += 1
                if used_rgsc:
                    rgsc_restarts += 1
                sp_slots[i] = new_slot
            else:
                sl["state"] = nxt
        for i in reversed(ended):
            del sp_slots[i]

    return {
        "evals": int(sp_evals),
        "root_evals": int(sp_root_evals),
        "leaf_evals": int(sp_leaf_evals),
        "sp_trajs": int(sp_trajs),
        "sp_vol_term": int(sp_vol_term),
        "sp_lt60": int(sp_lt60),
        "sp_end_pieces": sp_end_pieces,
        "sp_lengths": sp_lengths,
        "sp_steps": int(sp_steps), "batches_played": batches_played,
        "sp_fast_steps": int(sp_fast_steps),
        "sp_vol_promos": int(sp_vol_promos),
        "sp_vol_promo_pass_kept": int(sp_vol_promo_pass_kept),
        "sp_vol_promo_evals": int(sp_vol_promo_evals),
        "sp_vol_promo_sec": float(sp_vol_promo_sec),
        "unc_slots": float(unc_slots),
        "unc_p_sum": float(unc_p_sum),
        "unc_h_sum": float(unc_h_sum),
        "unc_var_sum": float(unc_var_sum),
        "unc_td_sum": float(unc_td_sum),
        "dag_hits": int(dag_hits),
        "rgsc_restarts": int(rgsc_restarts),
        "ext_restarts": int(ext_restarts),
        "intra_trees_seen": int(intra_trees_seen),
        "intra_valid_trees": int(intra_valid_trees),
        "intra_n1_trees": int(intra_n1_trees),
        "intra_w_sum": float(intra_w_sum),
        "intra_elig_sum": int(intra_elig_sum),
    }


def train_gumbel_az(game, cfg, **kwargs):
    rounds = train_gumbel_rounds(game,cfg,**kwargs)
    try:
        next(rounds)
    except StopIteration as completed:
        return completed.value
    raise RuntimeError("unexpected suspension outside a Hub learning session")


def _notify_train_start(callback, accepted_rows: int, planned_samples: int) -> None:
    """Call a live round's ``on_train_start`` hook with this round's intake, or without arguments for old hooks."""
    try:
        inspect.signature(callback).bind(accepted_rows, planned_samples)
        takes_counts = True
    except (TypeError, ValueError):
        takes_counts = False
    if takes_counts:
        callback(int(accepted_rows), int(planned_samples))
    else:
        callback()


def _sample_credit_after(samples_per_round: int, credit: int, samples_trained: int) -> int:
    """Sample credit carried into the next round; the Hub applies the same formula when it commits the round."""
    return int(min(int(samples_per_round), int(credit) - int(samples_trained)))


def train_gumbel_rounds(
    game: Game,
    cfg: PBBVWConfig,
    *,
    seed: int,
    rounds: int,
    evals_per_round: int | None,
    train_steps_per_round: int,
    device: torch.device,
    save_dir: Path | None = None,
    arm_name: str = "gumbel_az_l1",
    actor_arm: str | None = None,
    milestone_evals: tuple[int, ...] = (),
    eval_every: int = 4,
    checkpoint_every: int = 0,
    resume: bool = False,
    stop_after_round: int = 0,
    external_restart_states: list[tuple] | None = None,
    external_restart_prob: float = 0.0,
    round_callback=None,
    actor_spool_dir: Path | None = None,
    verify_models=None, shard_inputs=None, live_round=None,
    max_model_lag_rounds: int = 8,
    migrate_from_resume: Path | None = None,
) -> dict:
    """Modern Gumbel AlphaZero / PB-Gumbel-DAG baseline: Sequential Halving + [L,U] pruning + DAG + EWS-Flow + RGSC + HL-Gauss."""
    _assert_dag_allowed(game, cfg.use_dag)
    if int(stop_after_round) < 0:
        raise ValueError(f"stop_after_round must be >= 0, got {stop_after_round!r}")
    if int(max_model_lag_rounds) < 0:
        raise ValueError(f"max_model_lag_rounds must be >= 0, got {max_model_lag_rounds!r}")
    end_round = min(int(rounds), int(stop_after_round)) if int(stop_after_round) > 0 else int(rounds)
    if cfg.field_balance_mode not in ("fixed", "grad_norm", "interface_fixed", "rmsnorm_cos", "rmsnorm_cos_ema"):
        raise ValueError(f"Unsupported field_balance_mode: {cfg.field_balance_mode!r}")
    if cfg.intra_scale_mode not in ("root", "prop"):
        raise ValueError(f"Unsupported intra_scale_mode: {cfg.intra_scale_mode!r}")
    if cfg.value_target_mode not in ("mix50", "truncate_fast_boot", "td_lambda_full", "vmix"):
        raise ValueError(f"Unsupported value_target_mode: {cfg.value_target_mode!r}")
    if str(cfg.p_full_mode) not in ("uniform", "uncertainty", "uncertainty_v2"):
        raise ValueError(f"Unsupported p_full_mode: {cfg.p_full_mode!r}")
    if int(cfg.n_evals_fast) < 1:
        raise ValueError(f"n_evals_fast must be >= 1, got {cfg.n_evals_fast!r}")
    if int(cfg.max_considered_actions) < 2:
        raise ValueError(f"max_considered_actions must be >= 2, got {cfg.max_considered_actions!r}")
    if cfg.adaptive_loop_root_iters is not None and int(cfg.adaptive_loop_root_iters) < 1:
        raise ValueError(f"adaptive_loop_root_iters must be >= 1, got {cfg.adaptive_loop_root_iters!r}")
    if cfg.adaptive_loop_leaf_iters is not None and int(cfg.adaptive_loop_leaf_iters) < 1:
        raise ValueError(f"adaptive_loop_leaf_iters must be >= 1, got {cfg.adaptive_loop_leaf_iters!r}")
    if str(cfg.p_full_mode) in ("uncertainty", "uncertainty_v2") and int(cfg.n_evals_fast) != 1:
        raise ValueError(f"p_full_mode='uncertainty' requires n_evals_fast == 1, got {cfg.n_evals_fast!r}")
    if cfg.promote_voluntary_end_fast and int(cfg.n_evals_fast) != 1:
        raise ValueError(f"promote_voluntary_end_fast requires n_evals_fast == 1, got {cfg.n_evals_fast!r}")
    lr_horizon = int(cfg.lr_total_rounds) if int(cfg.lr_total_rounds) > 0 else int(rounds)
    if cfg.lr_schedule != "inv_sqrt" and lr_horizon < int(rounds):
        raise ValueError(f"lr_total_rounds={lr_horizon} must be >= rounds={rounds}")
    _compute_lr_multiplier(
        0,
        max(1, lr_horizon),
        schedule=cfg.lr_schedule,
        min_ratio=cfg.lr_min_ratio,
        warmup_rounds=cfg.lr_warmup_rounds,
        decay_rounds=cfg.lr_decay_rounds,
        power_alpha=cfg.lr_power_alpha,
    )
    if int(cfg.swa_every) < 1:
        raise ValueError(f"swa_every must be >= 1, got {cfg.swa_every!r}")
    if int(cfg.swa_start_round) < 0:
        raise ValueError(f"swa_start_round must be >= 0, got {cfg.swa_start_round!r}")
    if int(cfg.root_buf_cap) < 0 or (0 < int(cfg.root_buf_cap) < 16):
        raise ValueError(f"root_buf_cap must be 0 (auto) or >= 16, got {cfg.root_buf_cap!r}")
    if not (0.0 <= float(cfg.gate_min_floor) < (1.0 / 3.0)):
        raise ValueError(f"gate_min_floor must be in [0.0, 1/3), got {cfg.gate_min_floor!r}")
    if float(cfg.gate_weight_decay) < 0.0:
        raise ValueError(f"gate_weight_decay must be >= 0.0, got {cfg.gate_weight_decay!r}")
    if float(cfg.value_loss_weight) < 0.0 or not math.isfinite(float(cfg.value_loss_weight)):
        raise ValueError(f"value_loss_weight must be finite >= 0.0, got {cfg.value_loss_weight!r}")
    if float(cfg.target_reuse) < 0.0 or not math.isfinite(float(cfg.target_reuse)):
        raise ValueError(f"target_reuse must be finite >= 0.0, got {cfg.target_reuse!r}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    diag_rng = np.random.default_rng(seed + 100003)
    loop_depth_rng = np.random.default_rng(seed + 314159)
    amp_dtype, use_scaler = select_amp_dtype(device, allow_fp16=cfg.allow_fp16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    d4 = maybe_d4_symmetry(game) if cfg.use_d4 else None
    tau_m = 1.0

    loading_session = perf_counter()
    # A pure learner (`evals_per_round is None`) never runs local self-play; avoid allocating an
    # Inductor CUDA Graph pool on `eval_model` during the startup `verifier_self_test`.
    build_cfg = replace(cfg, compile_eval=False) if evals_per_round is None else cfg
    model, eval_model, _ = _build_gumbel_model_and_eval(game, build_cfg, device)
    compile_eval_active = isinstance(eval_model, CompiledEvalWrapper)
    is_iface_mode = cfg.field_balance_mode in ("interface_fixed", "rmsnorm_cos", "rmsnorm_cos_ema")
    if cfg.field_balance_mode in ("rmsnorm_cos", "rmsnorm_cos_ema") and not isinstance(getattr(model, "final_norm", None), RMSNorm):
        raise ValueError(
            f"field_balance_mode={cfg.field_balance_mode!r} requires final_norm to be RMSNorm (got {type(getattr(model, 'final_norm', None)).__name__} under arch={cfg.arch!r})"
        )
    if is_iface_mode and (
        (cfg.use_ews_flow and cfg.ews_weight > 0.0)
        or (cfg.enable_aux_heads and (cfg.score_loss_weight > 0.0 or cfg.st_value_weight > 0.0 or cfg.opp_policy_weight > 0.0))
    ):
        raise ValueError("Interface modes ('interface_fixed', 'rmsnorm_cos', 'rmsnorm_cos_ema') require clean root main_loss without EWS/aux head root terms")
    blocks_attr = getattr(model, "blocks", None) or getattr(model, "outer_blocks", None)
    trunk_params = [
        p
        for p in (
            blocks_attr[-1].parameters()
            if blocks_attr is not None and len(blocks_attr) > 0
            else model.parameters()
        )
        if p.requires_grad
    ]
    field_head_ids = {id(p) for p in model.field_head.parameters()}
    non_field_params = [p for p in model.parameters() if p.requires_grad and id(p) not in field_head_ids]
    field_head_params = [p for p in model.field_head.parameters() if p.requires_grad]
    if cfg.optimizer == "muon":
        optimizer = build_hybrid_muon_adamw(
            model, muon_lr=cfg.muon_lr, adamw_lr=cfg.lr,
            weight_decay=cfg.weight_decay, muon_weight_decay=cfg.muon_wd,
            gate_lr_mult=cfg.gate_lr_mult,
            gate_weight_decay=cfg.gate_weight_decay,
        )
    elif cfg.optimizer == "adamw":
        optimizer = _build_adamw_optimizer(
            model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            gate_lr_mult=cfg.gate_lr_mult,
            gate_weight_decay=cfg.gate_weight_decay,
            decouple_wd_groups=bool(cfg.decouple_wd_groups),
            adam_beta2=float(cfg.adam_beta2),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer!r}")
    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    opt_group_names = [str(pg.get("group_name", f"g{i}")) for i, pg in enumerate(optimizer.param_groups)]
    opt_group_param_counts = [len(pg["params"]) for pg in optimizer.param_groups]
    swa_enabled = int(cfg.swa_scale) > 0
    swa_scale = int(cfg.swa_scale)
    swa_every = int(cfg.swa_every)
    swa_start = max(1, int(cfg.swa_start_round))
    swa_count = 0
    swa_params: list[torch.Tensor] | None = None
    swa_buffer_scale = swa_scale if swa_enabled else 0

    # Match total gradient rows per step cleanly (node_batch_size + td_batch_size)
    gumbel_batch_size = int(cfg.node_batch_size + cfg.td_batch_size)
    if int(cfg.root_buf_cap) > 0:
        buf_cap = int(cfg.root_buf_cap)
    elif cfg.replay_window_enabled:
        buf_cap = 0
    else:
        buf_cap = max(
            cfg.node_buf_maxlen * 3 if cfg.train_fast_value_field else cfg.node_buf_maxlen,
            200000,
        )
    store_opp = bool(cfg.enable_aux_heads and cfg.opp_policy_weight > 0.0)
    store_intra = bool(cfg.intra_tree_policy)
    buf = RootReplayBuffer(
        buf_cap,
        game.n_cells,
        game.n_actions,
        store_opp_pi=store_opp,
        store_intra=store_intra,
        window_enabled=bool(cfg.replay_window_enabled),
        window_r0=float(cfg.replay_window_r0),
        window_c=cfg.replay_window_c,
        window_beta=cfg.replay_window_beta,
        window_min=cfg.replay_window_min,
    )
    rgsc_pool = RegretStatePool(4096) if live_round is None and cfg.rgsc_prob > 0.0 else None

    flop_ledger = FlopLedger.for_model(model, game, cfg)
    iface_tracker = InterfaceGradTracker(model.d_model)
    use_field = is_iface_mode or (cfg.field_balance_mode == "grad_norm") or (cfg.field_weight > 0.0)
    use_two_fold = bool(cfg.two_fold_replay or cfg.field_balance_mode in ("rmsnorm_cos", "rmsnorm_cos_ema", "interface_fixed"))
    runner = _GumbelStepRunner(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        cfg=cfg,
        device=device,
        amp_dtype=amp_dtype,
        use_scaler=use_scaler,
        is_iface_mode=is_iface_mode,
        use_field=use_field,
        trunk_params=trunk_params,
        non_field_params=non_field_params,
        field_head_params=field_head_params,
        iface_tracker=iface_tracker,
        flop_ledger=flop_ledger,
        auto_grad_checkpoint=bool(live_round and live_round.get("auto_grad_checkpoint")),
    )
    start_round = 0
    wall_offset = 0.0
    cum_evals = 0
    train_rows = 0
    n_trajs = 0
    traj_counter = 0
    recent_games = {}
    total_dag_hits = 0
    rgsc_restarts = 0
    ext_restarts = 0

    def _spawn_restart_slot(
        *,
        allow_rgsc: bool,
        use_bal_eval: bool = False,
        out_evals: list[int] | None = None,
    ) -> dict:
        nonlocal ext_restarts, rgsc_restarts
        sl, used_ext, used_rgsc = _spawn_gumbel_sp_slot(
            game, model_round=start_round,
            external_restart_states=external_restart_states,
            external_restart_prob=external_restart_prob,
            rgsc_pool=rgsc_pool,
            rgsc_prob=cfg.rgsc_prob,
            allow_rgsc=allow_rgsc,
            random_opening_prob=cfg.random_opening_prob,
            random_opening_max_plies=cfg.random_opening_max_plies,
            random_opening_box_margin=cfg.random_opening_box_margin,
            balanced_opening_prob=cfg.balanced_opening_prob,
            balanced_opening_candidates=cfg.balanced_opening_candidates,
            balanced_opening_draw_penalty=cfg.balanced_opening_draw_penalty,
            balanced_opening_temp=cfg.balanced_opening_temp,
            balanced_opening_eps=cfg.balanced_opening_eps,
            eval_model=(eval_model if use_bal_eval else None),
            device=(device if use_bal_eval else None),
            amp_dtype=(amp_dtype if use_bal_eval else None),
            out_evals=out_evals,
            rng=rng,
        )
        if used_ext:
            ext_restarts += 1
        if used_rgsc:
            rgsc_restarts += 1
        return sl

    sp_slots: list[dict] = []
    sp_slots_loaded = False
    wall_start = perf_counter()
    history: list[dict] = []
    saved_milestones: set[int] = set()
    saved_swa_milestones: set[int] = set()
    milestone_records: dict[str, dict] = {}
    latest_loss = 0.0
    latest_policy_loss = 0.0
    latest_value_loss = 0.0
    intra_trees_seen = 0
    intra_valid_trees = 0
    intra_n1_trees = 0
    intra_w_sum = 0.0
    intra_elig_sum = 0
    grad_ratio_field_to_v = 0.0
    grad_ratio_field_to_main = 0.0
    grad_ratio_intra_to_root = 0.0
    local_sample_credit = 0.0
    eff_tau_schedule_evals = int(cfg.tau_schedule_evals)
    prev_tau_play: float | None = None

    resume_fp = (save_dir / f"{game.name}_{arm_name}_resume.pt") if save_dir is not None else None
    mig_fp = Path(migrate_from_resume) if migrate_from_resume is not None else None
    migrated_from_other_tag = False
    migrated_at_evals = 0
    actual_resume_fp: Path | None = None
    if resume:
        if resume_fp is not None and resume_fp.exists():
            actual_resume_fp = resume_fp
        elif mig_fp is not None and mig_fp.is_file():
            if not cfg.allow_schedule_migration:
                raise ValueError("migrate_from_resume requires cfg.allow_schedule_migration=True")
            actual_resume_fp = mig_fp
            migrated_from_other_tag = True
    resumed = actual_resume_fp is not None
    ms_file_pat = re.compile(
        rf"^{re.escape(game.name)}_{re.escape(arm_name)}_e([0-9]+)(_swa)?\.pt$"
    )
    if resumed and actual_resume_fp is not None:
        ck = torch.load(actual_resume_fp, map_location=device, weights_only=False)
        _validate_gumbel_resume(
            ck,
            cfg,
            rounds=rounds,
            lr_horizon=lr_horizon,
            evals_per_round=evals_per_round,
            train_steps_per_round=train_steps_per_round,
            base_lrs=base_lrs,
            swa_enabled=swa_enabled,
            opt_group_names=opt_group_names,
            opt_group_param_counts=opt_group_param_counts,
            allow_hot_patch=(live_round is not None),
        )
        ck_round = int(ck.get("round", 0))
        ck_cum_evals = int(ck.get("cum_evals", 0))
        if "buf" in ck:
            chunk_paths_by_id: dict[str, Path] | None = None
            if isinstance(ck["buf"], dict) and ck["buf"].get("format") == "chunked_v1":
                chunk_paths_by_id = {}
                loaded_pairs: list[dict[str, str]] = []
                rc_dir = Path(live_round["replay_chunks_dir"]) if (live_round and live_round.get("replay_chunks_dir")) else None
                if rc_dir is not None:
                    rc_dir.mkdir(parents=True, exist_ok=True)
                for item in (live_round.get("resume_replay_chunks") or [] if live_round else []):
                    c_fp = Path(item["path"])
                    cid = _sha256_file_bytes(c_fp)
                    if rc_dir is not None:
                        stable = rc_dir / f"{cid}.rc"
                        if not stable.is_file():
                            try:
                                os.link(c_fp, stable)
                            except OSError:
                                shutil.copyfile(c_fp, stable)
                        chunk_paths_by_id[cid] = stable
                    else:
                        chunk_paths_by_id[cid] = c_fp
                    if item.get("wire_sha256"):
                        loaded_pairs.append({"id": cid, "wire_sha256": str(item["wire_sha256"])})
                if live_round is not None:
                    live_round["loaded_replay_chunks"] = loaded_pairs
            buf.load_state_dict(
                ck["buf"],
                allow_resize=bool(cfg.allow_buf_resize),
                chunk_paths=chunk_paths_by_id,
            )
            if cfg.allow_schedule_migration and "total_rows_added" not in ck["buf"]:
                saved_size = int(ck["buf"].get("size", 0))
                saved_maxlen = int(ck["buf"].get("maxlen", buf.maxlen))
                if saved_size < saved_maxlen:
                    buf.total_rows_added = max(int(buf.size), saved_size)
                else:
                    buf.total_rows_added = max(int(buf.size), saved_size, ck_cum_evals // 35)
        model.load_state_dict(ck["model"])
        ck_opt_names = [str(x) for x in ck["opt_group_names"]] if "opt_group_names" in ck else None
        ck_opt_counts = [int(x) for x in ck["opt_group_param_counts"]] if "opt_group_param_counts" in ck else None
        opt_compatible = (
            (ck_opt_names is None or ck_opt_names == opt_group_names)
            and (ck_opt_counts is None or ck_opt_counts == opt_group_param_counts)
            and isinstance(ck.get("optimizer"), dict)
            and len(ck["optimizer"].get("param_groups", ())) == len(optimizer.param_groups)
        )
        ck_beta2 = float(ck.get("adam_beta2", 0.999))
        beta2_same = math.isclose(ck_beta2, float(cfg.adam_beta2), rel_tol=1e-9, abs_tol=1e-12)
        if opt_compatible and (not cfg.allow_schedule_migration or beta2_same):
            target_pg_specs = [
                (
                    tuple(pg["betas"]) if "betas" in pg else (0.9, float(cfg.adam_beta2)),
                    float(pg.get("weight_decay", 0.0)),
                )
                for pg in optimizer.param_groups
            ]
            optimizer.load_state_dict(ck["optimizer"])
            _sync_adamw_fused_after_load(optimizer)
            if cfg.allow_schedule_migration:
                for pg, (tgt_betas, tgt_wd) in zip(optimizer.param_groups, target_pg_specs):
                    if cfg.optimizer == "adamw":
                        pg["betas"] = tgt_betas
                    pg["weight_decay"] = float(tgt_wd)
        elif cfg.allow_schedule_migration:
            print(
                f"[resume] optimizer groups or beta2 changed on migration "
                f"(groups={ck_opt_names}->{opt_group_names}, beta2={ck_beta2}->{cfg.adam_beta2}); resetting optimizer moments",
                flush=True,
            )
        else:
            optimizer.load_state_dict(ck["optimizer"])
            _sync_adamw_fused_after_load(optimizer)
        if "scaler" in ck and use_scaler and isinstance(ck["scaler"], dict) and len(ck["scaler"]) > 0:
            scaler.load_state_dict(ck["scaler"])
        if rgsc_pool is not None and "rgsc_pool" in ck:
            rgsc_pool.load_state_dict(ck["rgsc_pool"])
        if live_round is None and "sp_slots" in ck:
            sp_slots = ck["sp_slots"]
            sp_slots_loaded = bool(sp_slots)
            for sl in sp_slots:
                sl.setdefault("draw_raw", [0.0] * len(sl.get("vraw", ())))
        start_round = ck_round
        wall_offset = float(ck.get("wall_seconds", 0.0))
        cum_evals = int(ck.get("cum_evals", 0))
        train_rows = int(ck.get("train_rows", 0))
        flop_ledger.load_state_dict(ck, fallback_evals=cum_evals, fallback_train_rows=train_rows)
        iface_tracker.load_state_dict(ck, device)
        n_trajs = int(ck.get("n_trajs", 0))
        recent_games = dict.fromkeys(ck.get("recent_games", ()))
        traj_counter = int(ck.get("traj_counter", n_trajs))
        total_dag_hits = int(ck.get("total_dag_hits", 0))
        rgsc_restarts = int(ck.get("rgsc_restarts", 0))
        ext_restarts = int(ck.get("ext_restarts", 0))
        history = list(ck.get("history", []))
        migrated_at_evals = int(ck.get("migrated_at_evals", 0))
        saved_milestones = set(int(x) for x in ck.get("saved_milestones", []))
        latest_loss = float(ck.get("latest_loss", 0.0))
        latest_policy_loss = float(ck.get("latest_policy_loss", 0.0))
        latest_value_loss = float(ck.get("latest_value_loss", 0.0))
        intra_trees_seen = int(ck.get("intra_trees_seen", 0))
        intra_valid_trees = int(ck.get("intra_valid_trees", 0))
        intra_n1_trees = int(ck.get("intra_n1_trees", 0))
        intra_w_sum = float(ck.get("intra_w_sum", 0.0))
        intra_elig_sum = int(ck.get("intra_elig_sum", 0))
        grad_ratio_field_to_v = float(ck.get("grad_ratio_field_to_v", 0.0))
        grad_ratio_field_to_main = float(ck.get("grad_ratio_field_to_main", 0.0))
        grad_ratio_intra_to_root = float(ck.get("grad_ratio_intra_to_root", 0.0))
        if cfg.field_balance_mode == "grad_norm" and ck.get("field_eff_weight") is not None:
            runner.field_eff_weight = float(ck["field_eff_weight"])
        runner.field_balance_step = int(ck.get("field_balance_step", 0))
        if (
            not cfg.allow_schedule_migration
            and "base_lrs" in ck
            and isinstance(ck["base_lrs"], (list, tuple))
            and len(ck["base_lrs"]) == len(optimizer.param_groups)
        ):
            base_lrs = [float(x) for x in ck["base_lrs"]]
        if not cfg.allow_schedule_migration:
            if eff_tau_schedule_evals <= 0 and int(ck.get("tau_schedule_evals", 0)) > 0:
                eff_tau_schedule_evals = int(ck["tau_schedule_evals"])
            if ck.get("last_tau_play") is not None:
                prev_tau_play = float(ck["last_tau_play"])
        ck_swa_params_raw = ck.get("swa_params")
        ck_swa_count = max(0, int(ck.get("swa_count", 0)))
        ck_swa_scale = int(ck.get("swa_scale", 0))
        if swa_enabled and ck_swa_params_raw is not None and ck_swa_count > 0:
            eff_old_scale = ck_swa_scale if ck_swa_scale > 0 else swa_scale
            if should_reset_swa_on_scale_change(eff_old_scale, swa_scale, ck_swa_count):
                print(
                    f"[swa] resume swa_scale shrunk {eff_old_scale} -> {swa_scale} "
                    f"(swa_count={ck_swa_count}); resetting SWA buffer",
                    flush=True,
                )
                swa_params = None
                swa_count = 0
                swa_buffer_scale = 0
            else:
                swa_params = [t.to(device=device, dtype=torch.float32).clone() for t in ck_swa_params_raw]
                swa_count = ck_swa_count
                swa_buffer_scale = eff_old_scale
        else:
            swa_params = None
            swa_count = 0
            swa_buffer_scale = 0
        if ck.get("train_steps_by_iters"):
            runner.train_steps_by_iters = {int(k): int(v) for k, v in ck["train_steps_by_iters"].items()}
        if ck.get("attempted_steps_by_iters"):
            runner.attempted_steps_by_iters = {int(k): int(v) for k, v in ck["attempted_steps_by_iters"].items()}
        runner.skipped_nonfinite_steps = int(ck.get("skipped_nonfinite_steps", 0))
        runner.train_root_rows = int(ck.get("train_root_rows", 0))
        runner.train_intra_rows = int(ck.get("train_intra_rows", 0))
        local_sample_credit = max(0.0, float(ck.get("local_sample_credit", 0.0)))
        if isinstance(ck.get("milestone_records"), dict):
            milestone_records = {str(k): dict(v) for k, v in ck["milestone_records"].items()}
        if "saved_swa_milestones" in ck:
            saved_swa_milestones = set(int(x) for x in ck["saved_swa_milestones"])
        elif ck_swa_params_raw is not None and not migrated_from_other_tag:
            for ms in saved_milestones:
                if not (save_dir / f"{game.name}_{arm_name}_e{ms}_swa.pt").exists():
                    continue
                before = [h for h in history if h["cum_nn_evals"] < ms]
                after = next((h for h in history if h["cum_nn_evals"] >= ms), None)
                if after and after.get("swa_count") == 0:
                    continue
                last = before[-1] if before else {"round": 0, "swa_count": 0}
                if last.get("swa_count", 0) > 0 or (
                    after and after.get("swa_count", 0) > 0 and after["round"] == last["round"] + 1
                ):
                    saved_swa_milestones.add(ms)
                else:
                    raise ValueError(f"Legacy checkpoint cannot establish SWA provenance at milestone {ms}")
        if migrated_from_other_tag:
            migrated_at_evals = max(migrated_at_evals, int(cum_evals))
            old_prefix = (
                mig_fp.name[: -len("_resume.pt")]
                if (mig_fp is not None and mig_fp.name.endswith("_resume.pt"))
                else None
            )
            if save_dir is not None:
                for ms in list(saved_milestones):
                    dst_ms = save_dir / f"{game.name}_{arm_name}_e{ms}.pt"
                    if not dst_ms.exists() and old_prefix is not None and mig_fp is not None:
                        src_ms = mig_fp.parent / f"{old_prefix}_e{ms}.pt"
                        if src_ms.is_file():
                            shutil.copy2(src_ms, dst_ms)
                    dst_swa = save_dir / f"{game.name}_{arm_name}_e{ms}_swa.pt"
                    if not dst_swa.exists() and old_prefix is not None and mig_fp is not None:
                        src_swa = mig_fp.parent / f"{old_prefix}_e{ms}_swa.pt"
                        if src_swa.is_file():
                            shutil.copy2(src_swa, dst_swa)
                            saved_swa_milestones.add(int(ms))
                    elif dst_swa.exists() and ("saved_swa_milestones" not in ck or int(ms) in saved_swa_milestones):
                        saved_swa_milestones.add(int(ms))
        if milestone_evals:
            unrecorded_ms = sorted(
                int(ms)
                for ms in milestone_evals
                if int(ms) > 0
                and int(ms) <= cum_evals
                and int(ms) > migrated_at_evals
                and int(ms) not in saved_milestones
            )
            if unrecorded_ms:
                raise ValueError(
                    f"Cannot retroactively request or recover missing milestone(s) {unrecorded_ms} on resume at cum_evals={cum_evals}"
                )
        if "torch_rng_state" in ck:
            torch.set_rng_state(ck["torch_rng_state"].cpu())
            if device.type == "cuda" and "cuda_rng_state" in ck:
                try:
                    torch.cuda.set_rng_state(ck["cuda_rng_state"].cpu(), device)
                except RuntimeError as exc:
                    print(f"[resume] cuda_rng_state incompatible across devices ({exc}); seeding deterministically", flush=True)
                    torch.cuda.manual_seed(seed + start_round * 9973)
            if "np_global_rng_state" in ck:
                np.random.set_state(ck["np_global_rng_state"])
            if "gen_rng_state" in ck:
                rng.bit_generator.state = ck["gen_rng_state"]
            if "diag_rng_state" in ck:
                diag_rng.bit_generator.state = ck["diag_rng_state"]
            if "loop_depth_rng_state" in ck:
                loop_depth_rng.bit_generator.state = ck["loop_depth_rng_state"]
        else:
            torch.manual_seed(seed + start_round * 9973)
            np.random.seed(seed + start_round * 9973)
            rng = np.random.default_rng(seed + start_round * 9973)
        print(
            f"[resume] {game.name}|{arm_name} from round={start_round}/{rounds} "
            f"evals={cum_evals} rows={train_rows} buf={buf.size}",
            flush=True,
        )
        if save_dir is not None:
            sp_rounds_init_fp = save_dir / f"{game.name}_{arm_name}_sp_rounds.jsonl"
            if sp_rounds_init_fp.is_file():
                raw_sp = sp_rounds_init_fp.read_text(encoding="utf-8")
                kept_sp: list[str] = []
                for ln in raw_sp.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    if isinstance(row, dict) and int(row.get("round", 0)) <= int(start_round):
                        kept_sp.append(s)
                trimmed_sp = ("\n".join(kept_sp) + "\n") if kept_sp else ""
                if trimmed_sp != raw_sp:
                    tmp_sp = sp_rounds_init_fp.with_suffix(".jsonl.tmp")
                    tmp_sp.write_text(trimmed_sp, encoding="utf-8")
                    os.replace(tmp_sp, sp_rounds_init_fp)
                    print(
                        f"[resume:info] truncated {sp_rounds_init_fp.name} to <= round {start_round} ({len(kept_sp)} line(s))",
                        flush=True,
                    )

        del ck

    if live_round is not None:
        live_round["load_session_sec"] = perf_counter() - loading_session

    init_slot_evals_list: list[int] = []
    if live_round is None and (not resumed or not sp_slots_loaded):
        sp_slots = [
            _spawn_restart_slot(allow_rgsc=False, use_bal_eval=True, out_evals=init_slot_evals_list)
            for _ in range(cfg.n_parallel_sp)
        ]
    pending_init_evals = int(sum(init_slot_evals_list))

    if save_dir is not None:
        prefix = f"{game.name}_{arm_name}"
        begin_artifact_update(save_dir, prefix)
        if not resumed:
            (save_dir / f"{prefix}.pt").unlink(missing_ok=True)
            resume_fp.unlink(missing_ok=True)
            for path in save_dir.iterdir():
                match = ms_file_pat.fullmatch(path.name)
                if match and path.is_file():
                    path.unlink()
        if swa_params is None:
            (save_dir / f"{prefix}_swa.pt").unlink(missing_ok=True)

    def _trunk_grad_norm(loss_t: torch.Tensor, params: list[torch.Tensor], *, retain_graph: bool) -> float:
        if not loss_t.requires_grad:
            return 0.0
        grads = torch.autograd.grad(loss_t, params, retain_graph=retain_graph, allow_unused=True)
        sq = 0.0
        for g in grads:
            if g is not None:
                v = g.detach().float()
                sq += float((v * v).sum().item())
        return float(sq ** 0.5)

    cur_lr = float(optimizer.param_groups[0]["lr"])
    cur_tau_play = float(prev_tau_play) if prev_tau_play is not None else float(cfg.tau_play_start)
    hb_path_str = os.environ.get("TENGEN_ROUNDS_JSONL", "").strip()
    hb_path = Path(hb_path_str) if hb_path_str else None
    _stop_requested = False
    _is_main_thread = live_round is None and threading.current_thread() is threading.main_thread()
    _prev_sigterm = None
    if _is_main_thread:
        def _on_sigterm(_signum, _frame) -> None:
            nonlocal _stop_requested
            _stop_requested = True

        _prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)

    def _save_round_resume(r_done: int) -> None:
        if save_dir is None:
            return
        rc_dir = (
            Path(live_round["replay_chunks_dir"])
            if (live_round is not None and live_round.get("replay_chunks_dir"))
            else None
        )
        if rc_dir is not None:
            buf_state = buf.export_incremental_chunks(
                rc_dir,
                max_chunk_rows=int(live_round.get("replay_chunk_max_rows", DEFAULT_REPLAY_CHUNK_MAX_ROWS)),
            )
            live_round["resume_replay_chunk_ids"] = [str(c["id"]) for c in buf_state.get("chunks", [])]
        else:
            buf_state = buf.state_dict()
        ck_obj = {
            "round": r_done,
            "wall_seconds": float(wall_offset + (perf_counter() - wall_start)),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "buf": buf_state,
            "sp_slots": sp_slots,
            "cum_evals": int(cum_evals),
            "train_rows": int(train_rows),
            **flop_ledger.state_dict(),
            "intra_tree_policy": bool(cfg.intra_tree_policy),
            "intra_scale_mode": str(cfg.intra_scale_mode),
            "intra_tree_min_visits": int(cfg.intra_tree_min_visits),
            "n_trajs": int(n_trajs),
            "traj_counter": int(traj_counter), "recent_games": list(recent_games),
            "total_dag_hits": int(total_dag_hits),
            "rgsc_restarts": int(rgsc_restarts),
            "ext_restarts": int(ext_restarts),
            "history": history,
            "migrated_at_evals": int(migrated_at_evals),
            "saved_milestones": sorted(saved_milestones),
            "saved_swa_milestones": sorted(saved_swa_milestones),
            "train_steps": int(train_steps_per_round),
            **({"evals_per_round": int(evals_per_round)} if evals_per_round is not None else {}),
            "latest_loss": float(latest_loss),
            "latest_policy_loss": float(latest_policy_loss),
            "latest_value_loss": float(latest_value_loss),
            "intra_trees_seen": int(intra_trees_seen),
            "intra_valid_trees": int(intra_valid_trees),
            "intra_n1_trees": int(intra_n1_trees),
            "intra_w_sum": float(intra_w_sum),
            "intra_elig_sum": int(intra_elig_sum),
            "field_eff_weight": float(runner.field_eff_weight or 0.0),
            "field_balance_step": int(runner.field_balance_step),
            "grad_ratio_field_to_v": float(grad_ratio_field_to_v),
            "grad_ratio_field_to_main": float(grad_ratio_field_to_main),
            "grad_ratio_intra_to_root": float(grad_ratio_intra_to_root),
            **iface_tracker.state_dict(),
            "planned_rounds": int(lr_horizon),
            "base_lrs": list(base_lrs),
            "opt_group_names": list(opt_group_names),
            "opt_group_param_counts": list(opt_group_param_counts),
            "tau_schedule_evals": int(eff_tau_schedule_evals),
            "last_tau_play": float(cur_tau_play),
            "lr_schedule": str(cfg.lr_schedule),
            "lr_min_ratio": float(cfg.lr_min_ratio),
            "lr_warmup_rounds": int(cfg.lr_warmup_rounds),
            **(
                {
                    "lr_decay_rounds": int(cfg.lr_decay_rounds),
                    "lr_power_alpha": float(cfg.lr_power_alpha),
                }
                if cfg.lr_schedule == "inv_sqrt"
                else {}
            ),
            "decouple_wd_groups": bool(cfg.decouple_wd_groups),
            "adam_beta2": float(cfg.adam_beta2),
            "replay_window_enabled": bool(cfg.replay_window_enabled),
            "replay_window_r0": float(cfg.replay_window_r0),
            "replay_window_c": float(cfg.replay_window_c),
            "replay_window_beta": float(cfg.replay_window_beta),
            "replay_window_min": int(cfg.replay_window_min),
            "gate_lr_mult": float(cfg.gate_lr_mult),
            "gate_weight_decay": float(cfg.gate_weight_decay),
            "gate_min_floor": float(cfg.gate_min_floor),
            "swa_scale": int(cfg.swa_scale),
            "swa_every": int(cfg.swa_every),
            "swa_start_round": int(cfg.swa_start_round),
            "swa_count": int(swa_count) if swa_params is not None else 0,
            "swa_params": [t.detach().cpu() for t in swa_params] if swa_params is not None else None,
            "torch_rng_state": torch.get_rng_state().cpu(),
            "np_global_rng_state": np.random.get_state(),
            "gen_rng_state": rng.bit_generator.state,
            "diag_rng_state": diag_rng.bit_generator.state,
            "loop_depth_rng_state": loop_depth_rng.bit_generator.state,
        }
        if device.type == "cuda":
            ck_obj["cuda_rng_state"] = torch.cuda.get_rng_state(device).cpu()
        if rgsc_pool is not None:
            ck_obj["rgsc_pool"] = rgsc_pool.state_dict()
        if cfg.promote_voluntary_end_fast:
            ck_obj["promote_voluntary_end_fast"] = True
        if int(cfg.n_evals_fast) != 1:
            ck_obj["n_evals_fast"] = int(cfg.n_evals_fast)
        if int(cfg.max_considered_actions) != 16:
            ck_obj["max_considered_actions"] = int(cfg.max_considered_actions)
        if cfg.fast_search_add_gumbel:
            ck_obj["fast_search_add_gumbel"] = True
        if float(cfg.fast_move_temp_early) != 0.0:
            ck_obj["fast_move_temp_early"] = float(cfg.fast_move_temp_early)
        if float(cfg.fast_move_temp_end) != 0.0:
            ck_obj["fast_move_temp_end"] = float(cfg.fast_move_temp_end)
        if float(cfg.fast_move_temp_halflife) != 0.0:
            ck_obj["fast_move_temp_halflife"] = float(cfg.fast_move_temp_halflife)
        if str(cfg.p_full_mode) != "uniform":
            ck_obj["p_full_mode"] = str(cfg.p_full_mode)
        if str(cfg.p_full_mode) in ("uncertainty", "uncertainty_v2"):
            ck_obj["unc_p_min"] = float(cfg.unc_p_min)
            ck_obj["unc_p_max"] = float(cfg.unc_p_max)
            ck_obj["unc_beta"] = float(cfg.unc_beta)
            ck_obj["unc_w_entropy"] = float(cfg.unc_w_entropy)
            ck_obj["unc_w_v_var"] = float(cfg.unc_w_v_var)
            ck_obj["unc_w_td_jump"] = float(cfg.unc_w_td_jump)
        if str(cfg.value_target_mode) != "mix50":
            ck_obj["value_target_mode"] = str(cfg.value_target_mode)
            ck_obj["value_td_lambda"] = float(cfg.value_td_lambda)
        if not math.isclose(float(cfg.tau_play_start), 0.55, rel_tol=1e-9, abs_tol=1e-12):
            ck_obj["tau_play_start"] = float(cfg.tau_play_start)
        if not math.isclose(float(cfg.tau_play_end), 0.12, rel_tol=1e-9, abs_tol=1e-12):
            ck_obj["tau_play_end"] = float(cfg.tau_play_end)
        ck_obj["arch"] = str(cfg.arch)
        ck_obj["edge_dist_k"] = int(cfg.edge_dist_k)
        ck_obj["loop_mid_iters"] = int(cfg.loop_mid_iters)
        ck_obj["loop_train_iters"] = [int(x) for x in cfg.loop_train_iters]
        ck_obj["loop_train_schedule"] = [[int(er), [int(d) for d in ds]] for er, ds in cfg.loop_train_schedule]
        ck_obj["milestone_records"] = dict(milestone_records)
        ck_obj["adaptive_loop_root_iters"] = int(cfg.adaptive_loop_root_iters) if cfg.adaptive_loop_root_iters is not None else None
        ck_obj["adaptive_loop_leaf_iters"] = int(cfg.adaptive_loop_leaf_iters) if cfg.adaptive_loop_leaf_iters is not None else None
        if cfg.arch in _LOOP_ARCHS and cfg.intra_tree_policy:
            ck_obj["loop_intra_dispatch_version"] = int(_LOOP_INTRA_DISPATCH_VERSION)
        if runner.train_steps_by_iters:
            ck_obj["train_steps_by_iters"] = {str(k): int(v) for k, v in runner.train_steps_by_iters.items()}
        if runner.attempted_steps_by_iters:
            ck_obj["attempted_steps_by_iters"] = {str(k): int(v) for k, v in runner.attempted_steps_by_iters.items()}
        if runner.skipped_nonfinite_steps > 0:
            ck_obj["skipped_nonfinite_steps"] = int(runner.skipped_nonfinite_steps)
        ck_obj["train_root_rows"] = int(runner.train_root_rows)
        ck_obj["train_intra_rows"] = int(runner.train_intra_rows)
        ck_obj["value_loss_weight"] = float(cfg.value_loss_weight)
        if float(cfg.target_reuse) > 0.0:
            ck_obj["target_reuse"] = float(cfg.target_reuse)
            ck_obj["local_sample_credit"] = float(local_sample_credit)
        _save_resume_ckpt(save_dir / f"{game.name}_{arm_name}_resume.pt", ck_obj)

    spool_path = Path(actor_spool_dir) if actor_spool_dir is not None else None
    if spool_path is not None:
        from minimax_flow.distributed import ingest_shards_for_round, publish_actor_model, publish_actor_model_file
        from minimax_flow.shard_verification import verifier_self_test
        checking = perf_counter()
        verifier_self_test(game, build_cfg, eval_model, device)
        if live_round is not None:
            live_round["self_check_sec"] = perf_counter() - checking

        existing_start_path = (
            next(
                (
                    p
                    for ext in ("safetensors", "pt")
                    if (p := spool_path / "models" / f"round_{start_round}.{ext}").is_file()
                ),
                None,
            )
            if (resumed and live_round is None)
            else None
        )
        if start_round < end_round:
            if math.isclose(float(cfg.tau_play_start), float(cfg.tau_play_end), rel_tol=1e-9, abs_tol=1e-12):
                init_tau = float(cfg.tau_play_start)
            else:
                init_frac = min(1.0, float(cum_evals) / float(eff_tau_schedule_evals)) if eff_tau_schedule_evals > 0 else (start_round / max(1, rounds - 1))
                init_tau = cfg.tau_play_start * ((cfg.tau_play_end / cfg.tau_play_start) ** init_frac)
                if cfg.tau_play_end <= cfg.tau_play_start and resumed:
                    init_tau = min(cur_tau_play, float(init_tau))
            if existing_start_path is not None:
                publish_actor_model_file(
                    spool_path,
                    model_path=existing_start_path,
                    round_idx=start_round,
                    cum_evals=cum_evals,
                    game=game,
                    arm_name=actor_arm or arm_name,
                    cfg=replace(cfg, n_evals_full=compute_continual_evals_full(cfg, buf.total_rows_added)),
                    tau_play=float(init_tau),
                )
            else:
                use_swa_init = bool(cfg.publish_swa_actor and swa_enabled and swa_params is not None and swa_count > 0)
                publish_actor_model(
                    spool_path,
                    model=model,
                    round_idx=start_round,
                    cum_evals=cum_evals,
                    game_name=game.name,
                    arm_name=actor_arm or arm_name,
                    cfg=replace(cfg, n_evals_full=compute_continual_evals_full(cfg, buf.total_rows_added)),
                    tau_play=float(init_tau),
                    swa_params=swa_params if use_swa_init else None,
                    swa_count=swa_count if use_swa_init else 0,
                )

    def _emit_local_trajectory(traj_data: dict[str, Any]) -> None:
        nonlocal n_trajs, traj_counter
        if spool_path is not None:
            slot = traj_data["slot"]
            rule = game.state_rule(slot["state"]) if game.name == "gomoku15_multirule" else 0
            fingerprint = game_fingerprint(game,rule,slot["start_ply"],slot["moves"])
            if fingerprint in recent_games:
                return
            recent_games[fingerprint] = None
        n_trajs += 1
        traj_counter += 1
        batch = traj_data.get("batch")
        if batch is not None:
            buf.add_batch(**batch, traj_id=traj_counter)

    for r in range(start_round, end_round):
        if live_round is not None:
            if live_round["from_round"] != r:
                raise ValueError(f"expected round {r}, got {live_round['from_round']}")
            if "cfg" in live_round:
                cfg = live_round["cfg"]
                runner.cfg = cfg
                if "auto_grad_checkpoint" in live_round:
                    runner.auto_grad_checkpoint = bool(live_round["auto_grad_checkpoint"])
                buf.window_enabled = bool(cfg.replay_window_enabled)
                buf.window_r0 = float(cfg.replay_window_r0)
                buf.window_c = float(cfg.replay_window_c)
                buf.window_beta = float(cfg.replay_window_beta)
                buf.window_min = int(cfg.replay_window_min)
                buf.configure_capacity(cfg.root_buf_cap)
                swa_enabled = int(cfg.swa_scale) > 0
                swa_scale = int(cfg.swa_scale)
                swa_every = int(cfg.swa_every)
                swa_start = max(1, int(cfg.swa_start_round))
                if not swa_enabled or swa_params is None or swa_count <= 0:
                    swa_params = None
                    swa_count = 0
                    swa_buffer_scale = 0
                elif should_reset_swa_on_scale_change(swa_buffer_scale, swa_scale, swa_count):
                    print(
                        f"[swa] hot-patch swa_scale shrunk {swa_buffer_scale} -> {swa_scale} "
                        f"(swa_count={swa_count}); resetting SWA buffer",
                        flush=True,
                    )
                    swa_params = None
                    swa_count = 0
                    swa_buffer_scale = 0
                else:
                    swa_buffer_scale = swa_scale
            if "train_steps" in live_round:
                train_steps_per_round = int(live_round["train_steps"])
            if "max_model_lag_rounds" in live_round:
                max_model_lag_rounds = int(live_round["max_model_lag_rounds"])
            save_dir,spool_path = live_round["save_dir"],live_round["spool"]
            verify_models,shard_inputs = live_round["models"],live_round["shards"]
            round_callback = live_round["callback"]
        lr_mult = _compute_lr_multiplier(
            r,
            lr_horizon,
            schedule=cfg.lr_schedule,
            min_ratio=cfg.lr_min_ratio,
            warmup_rounds=cfg.lr_warmup_rounds,
            decay_rounds=cfg.lr_decay_rounds,
            power_alpha=cfg.lr_power_alpha,
        )
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult
        cur_lr = float(optimizer.param_groups[0]["lr"])
        if math.isclose(float(cfg.tau_play_start), float(cfg.tau_play_end), rel_tol=1e-9, abs_tol=1e-12):
            tau_play = float(cfg.tau_play_start)
        else:
            frac = min(1.0, float(cum_evals) / float(eff_tau_schedule_evals)) if eff_tau_schedule_evals > 0 else (r / max(1, rounds - 1))
            tau_play = cfg.tau_play_start * ((cfg.tau_play_end / cfg.tau_play_start) ** frac)
            if cfg.tau_play_end <= cfg.tau_play_start and (resumed or r > start_round):
                tau_play = min(cur_tau_play, float(tau_play))
        cur_tau_play = float(tau_play)
        round_evals = pending_init_evals
        round_root_evals = pending_init_evals
        round_leaf_evals = 0
        round_sp_trajs = 0
        round_sp_vol_term = 0
        round_sp_lt60 = 0
        round_sp_end_pieces: list[int] = []
        round_sp_lengths: list[int] = []
        round_sp_steps = 0
        round_sp_fast_steps = 0
        round_sp_vol_promos = 0
        round_sp_vol_promo_pass_kept = 0
        round_sp_vol_promo_evals = 0
        round_sp_vol_promo_sec = 0.0
        round_unc_slots = 0.0
        round_unc_p_sum = 0.0
        round_unc_h_sum = 0.0
        round_unc_var_sum = 0.0
        round_unc_td_sum = 0.0
        ingested_shards = 0
        ingested_evals = 0
        local_sp_evals = pending_init_evals
        pending_init_evals = 0
        use_unc = str(cfg.p_full_mode) in ("uncertainty", "uncertainty_v2")
        t_sp_loop0 = perf_counter()
        if live_round is not None:
            # Everything the Hub task did before this point (beyond session load and self-check) is reported as setup.
            live_round["ingest_started_at"] = t_sp_loop0

        rows_before = buf.total_rows_added
        if spool_path is not None:
            ing = ingest_shards_for_round(
                spool_path,
                buf=buf,
                game_name=game.name,
                cfg=cfg,
                current_round=r,
                target_evals=max(0, (evals_per_round or 0) - round_evals),
                max_model_lag_rounds=int(max_model_lag_rounds),
                traj_counter_start=traj_counter, game=game, device=device, recent=recent_games,
                verify_models=verify_models, shard_inputs=shard_inputs,
                verification_model=live_round["verification_model"] if live_round is not None else None,
                prepared_shards=live_round.get("prepared_shards") if live_round is not None else None,
                shard_cfg_resolver=live_round.get("shard_cfg_resolver") if live_round is not None else None,
                verify_model_digests=live_round.get("verify_model_digests") if live_round is not None else None,
            )
            ingested_shards = int(ing["shards_consumed"])
            ingested_evals = int(ing["ingested_evals"])
            round_evals += ingested_evals
            round_root_evals += int(ing["root_evals"])
            round_leaf_evals += int(ing["leaf_evals"])
            round_sp_trajs += int(ing["n_trajs_added"])
            n_trajs += int(ing["n_trajs_added"])
            traj_counter = int(ing["new_traj_counter"])
            round_sp_vol_term += int(ing["sp_vol_term"])
            round_sp_lt60 += int(ing["sp_lt60"])
            round_sp_end_pieces.extend(ing["sp_end_pieces"])
            round_sp_lengths.extend(ing["sp_lengths"])
            round_sp_steps += int(ing["sp_steps"])
            round_sp_fast_steps += int(ing["sp_fast_steps"])
            round_sp_vol_promos += int(ing.get("sp_vol_promos", 0))
            round_sp_vol_promo_pass_kept += int(ing.get("sp_vol_promo_pass_kept", 0))
            round_sp_vol_promo_evals += int(ing.get("sp_vol_promo_evals", 0))
            round_sp_vol_promo_sec += float(ing.get("sp_vol_promo_sec", 0.0))
            round_unc_slots += float(ing.get("unc_slots", 0.0))
            round_unc_p_sum += float(ing.get("unc_p_sum", 0.0))
            round_unc_h_sum += float(ing.get("unc_h_sum", 0.0))
            round_unc_var_sum += float(ing.get("unc_var_sum", 0.0))
            round_unc_td_sum += float(ing.get("unc_td_sum", 0.0))
            total_dag_hits += int(ing["dag_hits"])
            rgsc_restarts += int(ing["rgsc_restarts"])
            ext_restarts += int(ing["ext_restarts"])
            intra_trees_seen += int(ing["intra_trees_seen"])
            intra_valid_trees += int(ing["intra_valid_trees"])
            intra_n1_trees += int(ing["intra_n1_trees"])
            intra_w_sum += float(ing["intra_w_sum"])
            intra_elig_sum += int(ing["intra_elig_sum"])

        rem_evals = (evals_per_round or 0) - round_evals
        if rem_evals > 0:
            model.eval()
            sp_st = collect_gumbel_selfplay_batch(
                game,
                replace(cfg, n_evals_full=compute_continual_evals_full(cfg, buf.total_rows_added)),
                eval_model,
                device,
                amp_dtype,
                sp_slots,
                target_evals=rem_evals, model_round=r,
                tau_play=tau_play,
                tau_m=tau_m,
                rng=rng,
                emit_trajectory=_emit_local_trajectory,
                external_restart_states=external_restart_states,
                external_restart_prob=external_restart_prob,
                rgsc_pool=rgsc_pool,
            )
            step_sp_evals = int(sp_st["evals"])
            local_sp_evals += step_sp_evals
            round_evals += step_sp_evals
            round_root_evals += int(sp_st["root_evals"])
            round_leaf_evals += int(sp_st["leaf_evals"])
            round_sp_trajs += int(sp_st["sp_trajs"])
            round_sp_vol_term += int(sp_st["sp_vol_term"])
            round_sp_lt60 += int(sp_st["sp_lt60"])
            round_sp_end_pieces.extend(sp_st["sp_end_pieces"])
            round_sp_lengths.extend(sp_st["sp_lengths"])
            round_sp_steps += int(sp_st["sp_steps"])
            round_sp_fast_steps += int(sp_st["sp_fast_steps"])
            round_sp_vol_promos += int(sp_st["sp_vol_promos"])
            round_sp_vol_promo_pass_kept += int(sp_st["sp_vol_promo_pass_kept"])
            round_sp_vol_promo_evals += int(sp_st["sp_vol_promo_evals"])
            round_sp_vol_promo_sec += float(sp_st["sp_vol_promo_sec"])
            round_unc_slots += float(sp_st["unc_slots"])
            round_unc_p_sum += float(sp_st["unc_p_sum"])
            round_unc_h_sum += float(sp_st["unc_h_sum"])
            round_unc_var_sum += float(sp_st["unc_var_sum"])
            round_unc_td_sum += float(sp_st["unc_td_sum"])
            total_dag_hits += int(sp_st["dag_hits"])
            rgsc_restarts += int(sp_st["rgsc_restarts"])
            ext_restarts += int(sp_st["ext_restarts"])
            intra_trees_seen += int(sp_st["intra_trees_seen"])
            intra_valid_trees += int(sp_st["intra_valid_trees"])
            intra_n1_trees += int(sp_st["intra_n1_trees"])
            intra_w_sum += float(sp_st["intra_w_sum"])
            intra_elig_sum += int(sp_st["intra_elig_sum"])

        if spool_path is not None:
            trim_recent_games(recent_games,buf,traj_counter)
        cum_evals += round_evals
        round_sp_loop_sec = float(perf_counter() - t_sp_loop0)
        if cfg.arch in _LOOP_ARCHS and (cfg.adaptive_loop_root_iters is not None or cfg.adaptive_loop_leaf_iters is not None):
            r_it_sp = int(cfg.adaptive_loop_root_iters) if cfg.adaptive_loop_root_iters is not None else int(cfg.loop_mid_iters)
            l_it_sp = int(cfg.adaptive_loop_leaf_iters) if cfg.adaptive_loop_leaf_iters is not None else int(cfg.loop_mid_iters)
            flop_ledger.record_evals(round_root_evals, r_it_sp)
            flop_ledger.record_evals(round_leaf_evals, l_it_sp)
        else:
            flop_ledger.record_evals(round_evals)
        model.train()
        losses = []
        policy_losses: list[float] = []
        value_losses: list[float] = []
        train_started = perf_counter()
        round_steps_applied = 0
        rows_added = buf.total_rows_added - rows_before
        if live_round is None and float(cfg.target_reuse) > 0.0:
            local_sample_credit += float(rows_added) * float(cfg.target_reuse)
        training_metrics: dict[str, float | int] = {}
        # Seconds spent on the fresh and old replay-sample metrics, which are not part of train_seconds.
        metrics_sec = 0.0
        diag_sec = 0.0
        metrics_rng = None
        report_metrics = live_round is not None and live_round.get("report_training_metrics", False)
        fresh_rows = min(rows_added, buf.size) if report_metrics else 0
        credit = live_round["sample_credit"] + rows_added * live_round["reuse"] if live_round is not None else 0
        if buf.size >= (1 if live_round is not None else 16):
            w_eff = buf.active_window_size()
            if live_round is not None:
                eff_train_steps = min(live_round["samples_per_round"], credit) // gumbel_batch_size if r else 0
            else:
                max_steps = int(train_steps_per_round)
                if float(cfg.max_replay_per_round) > 0.0 and float(gumbel_batch_size) > 0.0 and w_eff > 0:
                    eff_bs = min(int(gumbel_batch_size), int(w_eff))
                    max_steps = min(max_steps, int((float(cfg.max_replay_per_round) * float(w_eff)) // float(eff_bs)))
                if float(cfg.target_reuse) > 0.0 and gumbel_batch_size > 0:
                    eff_train_steps = min(max_steps, max(0, int(local_sample_credit // float(gumbel_batch_size))))
                else:
                    eff_train_steps = max_steps
            if live_round is not None and eff_train_steps > 0:
                on_train_start = live_round.get("on_train_start")
                if on_train_start is not None:
                    _notify_train_start(on_train_start, rows_added, eff_train_steps * gumbel_batch_size)
            if fresh_rows and eff_train_steps > 0:
                sampling = perf_counter()
                metrics_rng = np.random.default_rng([seed, r])
                sample_size = min(fresh_rows, gumbel_batch_size, 512)
                fresh_offsets = metrics_rng.choice(fresh_rows, sample_size, replace=False)
                idx = (buf.cursor - fresh_rows + fresh_offsets) % buf.maxlen
                training_metrics.update(_measure_replay_sample(
                    model, cfg, buf, idx, device, amp_dtype, tau_m, fresh=True,
                ))
                sampled = perf_counter() - sampling
                train_started += sampled
                metrics_sec += sampled
            with buf.frozen_sampling_window():
                if device.type == "cuda" and eff_train_steps > 1:
                    batch_iter = _iter_prefetched_train_batches(
                        buf,
                        batch_size=gumbel_batch_size,
                        rng=rng,
                        n_steps=eff_train_steps,
                        d4=d4,
                        cfg=cfg,
                        use_field=use_field,
                        use_two_fold=use_two_fold,
                        exact_size=live_round is not None,
                        pin_memory=True,
                        queue_depth=2,
                    )
                else:
                    batch_iter = (
                        buf.sample(
                            gumbel_batch_size,
                            rng,
                            d4=d4,
                            surprise_frac=cfg.policy_surprise_weight,
                            two_fold_disjoint=use_two_fold,
                            persistent_fold_parity=False,
                            exact_size=live_round is not None,
                        )
                        for _ in range(eff_train_steps)
                    )
                with contextlib.closing(batch_iter):
                    for b in batch_iter:
                        loss_val, step_rows, step_ok = runner.train_step(
                            b, rng, tau_m, round_idx=r, loop_depth_rng=loop_depth_rng,
                        )
                        train_rows += step_rows
                        if step_ok:
                            round_steps_applied += 1
                        losses.append(loss_val)
                        policy_losses.append(runner.last_policy_loss)
                        value_losses.append(runner.last_value_loss)
                if live_round is not None and eff_train_steps > 0 and round_steps_applied == 0:
                    raise RuntimeError(
                        f"All {eff_train_steps} training steps in round {r + 1} skipped due to non-finite gradients"
                    )
        if live_round is None and float(cfg.target_reuse) > 0.0:
            max_carry = max(65536.0, float(max(1, int(train_steps_per_round)) * int(gumbel_batch_size)))
            local_sample_credit = min(
                max_carry,
                max(0.0, local_sample_credit - float(round_steps_applied * gumbel_batch_size)),
            )

        train_seconds = perf_counter() - train_started
        old_rows = buf.size - fresh_rows
        sample_size = int(training_metrics.get("fresh_positions", 0))
        if metrics_rng is not None and round_steps_applied and old_rows and sample_size:
            # Keep the compiled training step unchanged. After the updates, measure policy top-1
            # on an equally sized uniform sample of replay rows that predate this round's intake.
            sampling = perf_counter()
            old_offsets = metrics_rng.choice(old_rows, sample_size, replace=old_rows < sample_size)
            idx = (buf.cursor - buf.size + old_offsets) % buf.maxlen
            training_metrics.update(_measure_replay_sample(
                model, cfg, buf, idx, device, amp_dtype, tau_m, fresh=False,
            ))
            metrics_sec += perf_counter() - sampling
        if losses:
            latest_loss = float(np.mean(losses))
            latest_policy_loss = float(np.mean(policy_losses))
            latest_value_loss = float(np.mean(value_losses))

        round_num = r + 1
        if (
            swa_enabled
            and round_steps_applied > 0
            and round_num >= swa_start
            and ((round_num - swa_start) % swa_every == 0)
        ):
            with torch.no_grad():
                if swa_params is None:
                    swa_count = 0
                swa_count += 1
                alpha = 1.0 / float(min(swa_count, swa_scale))
                swa_buffer_scale = swa_scale
                if swa_params is None:
                    swa_params = [p.detach().float().clone() for p in model.parameters()]
                else:
                    for sp, p in zip(swa_params, model.parameters()):
                        sp.lerp_(p.detach().float(), alpha)

        swa_ready = bool(swa_enabled and swa_params is not None and swa_count > 0)
        use_swa_pub = bool(cfg.publish_swa_actor and swa_ready)

        new_milestone_saved = False
        if save_dir is not None and milestone_evals:
            prev_cum_evals = int(cum_evals) - int(round_evals)
            use_continual_ladder = tuple(int(m) for m in milestone_evals) == CONTINUAL_MILESTONES
            crossed_ms = (
                continual_milestones_crossed(prev_cum_evals, cum_evals)
                if use_continual_ladder
                else sorted({
                    int(ms)
                    for ms in milestone_evals
                    if int(ms) > 0 and prev_cum_evals < int(ms) <= cum_evals
                })
            )
            for ms in crossed_ms:
                if ms not in saved_milestones and int(ms) > migrated_at_evals:
                    saved_milestones.add(ms)
                    _save_ckpt(save_dir / f"{game.name}_{arm_name}_e{ms}.pt", model)
                    ms_swa_fp = save_dir / f"{game.name}_{arm_name}_e{ms}_swa.pt"
                    if swa_ready:
                        _save_state_dict(ms_swa_fp, _build_swa_state_dict(model, swa_params))
                        saved_swa_milestones.add(ms)
                    else:
                        ms_swa_fp.unlink(missing_ok=True)
                    milestone_records[str(int(ms))] = {
                        "milestone": int(ms),
                        "round": int(r + 1),
                        "cum_nn_evals": int(cum_evals),
                        "swa_count": int(swa_count) if swa_ready else 0,
                        "swa_saved": bool(swa_ready),
                    }
                    new_milestone_saved = True

        early_thresh = max(4, int(round(0.375 * int(getattr(game, "max_moves", 0))))) if int(getattr(game, "max_moves", 0)) > 0 else 60
        sp_round_stats = {
            "sp_trajs": int(round_sp_trajs),
            "sp_double_pass_frac": float(round_sp_vol_term / round_sp_trajs) if round_sp_trajs > 0 else 0.0,
            "sp_end_stones_median": float(np.median(round_sp_end_pieces)) if round_sp_end_pieces else 0.0,
            "sp_short_lt60_frac": float(round_sp_lt60 / round_sp_trajs) if round_sp_trajs > 0 else 0.0,
            "sp_len_mean": float(np.mean(round_sp_lengths)) if round_sp_lengths else 0.0,
            "sp_len_p10": float(np.percentile(round_sp_lengths, 10)) if round_sp_lengths else 0.0,
            "sp_len_p50": float(np.percentile(round_sp_lengths, 50)) if round_sp_lengths else 0.0,
            "sp_len_p90": float(np.percentile(round_sp_lengths, 90)) if round_sp_lengths else 0.0,
            "sp_early_end_frac": float(sum(1 for ln in round_sp_lengths if ln < early_thresh) / len(round_sp_lengths)) if round_sp_lengths else 0.0,
        }
        if report_metrics:
            replay_games = ing["replay_games"]
            training_metrics["games"] = len(replay_games)
            if replay_games:
                lengths, results = zip(*replay_games)
                training_metrics.update(first_wins=results.count(1), draws=results.count(0), first_losses=results.count(-1))
                for pct in (10, 50, 90):
                    training_metrics[f"game_length_p{pct}"] = (
                        sp_round_stats[f"sp_len_p{pct}"] if len(lengths) == len(round_sp_lengths)
                        else float(np.percentile(lengths, pct))
                    )
        if live_round is not None and round_steps_applied:
            print(f"[training] round={r+1} checkpoint={model.use_grad_checkpoint} "
                  f"compiled_outer={model._compiled_train_outer is not None} batch={gumbel_batch_size} "
                  f"precision={amp_dtype} steps={round_steps_applied} seconds={train_seconds:.3f}", flush=True)
        if spool_path is not None:
            sp_round_stats.update({
                "ingested_shards": int(ingested_shards),
                "verification_sec": ing["verification_sec"],
                **{k: ing[k] for k in ("verify_forward_sec","verify_tree_sec","verify_research_sec","verify_background_sec","spotcheck_moves","trees_recomputed","verify_root_positions","verify_leaf_positions")},
                "ingested_evals": int(ingested_evals),
                "local_sp_evals": int(local_sp_evals),
                "rows_added": rows_added,
                "samples_trained": round_steps_applied * gumbel_batch_size,
                **(
                    {"sample_credit_after": _sample_credit_after(
                        live_round["samples_per_round"], credit, round_steps_applied * gumbel_batch_size
                    )}
                    if live_round is not None
                    else {}
                ),
                "train_seconds": train_seconds, "grad_norm": runner.last_grad_norm, "replay_window": buf.active_window_size(),
            })
        if cfg.arch in _LOOP_ARCHS:
            sp_round_stats.update({
                "sp_root_evals": int(round_root_evals),
                "sp_leaf_evals": int(round_leaf_evals),
            })
        if cfg.promote_voluntary_end_fast or int(cfg.n_evals_fast) > 1 or use_unc:
            sp_round_stats.update({
                "sp_steps": int(round_sp_steps),
                "sp_fast_steps": int(round_sp_fast_steps),
                "sp_loop_sec": float(round_sp_loop_sec),
            })
        if use_unc and round_unc_slots > 0.0:
            sp_round_stats.update({
                "sp_unc_p_mean": float(round_unc_p_sum / round_unc_slots),
                "sp_unc_entropy_mean": float(round_unc_h_sum / round_unc_slots),
                "sp_unc_v_var_mean": float(round_unc_var_sum / round_unc_slots),
                "sp_unc_td_jump_mean": float(round_unc_td_sum / round_unc_slots),
            })
        if cfg.promote_voluntary_end_fast:
            sp_round_stats.update({
                "sp_vol_promos": int(round_sp_vol_promos),
                "sp_vol_promo_rate": float(round_sp_vol_promos / round_sp_fast_steps) if round_sp_fast_steps > 0 else 0.0,
                "sp_vol_promo_pass_kept": int(round_sp_vol_promo_pass_kept),
                "sp_vol_promo_pass_kept_frac": (
                    float(round_sp_vol_promo_pass_kept / round_sp_vol_promos) if round_sp_vol_promos > 0 else 0.0
                ),
                "sp_vol_promo_evals": int(round_sp_vol_promo_evals),
                "sp_vol_promo_sec": float(round_sp_vol_promo_sec),
                "sp_promo_ms_per_step": float(1000.0 * round_sp_vol_promo_sec / round_sp_steps) if round_sp_steps > 0 else 0.0,
                "sp_promo_ms_per_fast_step": (
                    float(1000.0 * round_sp_vol_promo_sec / round_sp_fast_steps) if round_sp_fast_steps > 0 else 0.0
                ),
                "sp_promo_ms_per_promo": (
                    float(1000.0 * round_sp_vol_promo_sec / round_sp_vol_promos) if round_sp_vol_promos > 0 else 0.0
                ),
            })

        round_entry: dict | None = None
        if (r + 1) % eval_every == 0:
            # Diagnostics: the trunk gradient-ratio probe (an extra eager forward/backward) and the weight norm.
            diagnosing = perf_counter()
            if buf.size >= 16 and ((use_field and not is_iface_mode) or cfg.intra_tree_policy):
                gf_v, gf_m, gi_r = runner.eval_grad_ratios(
                    buf, diag_rng, gumbel_batch_size, d4, use_two_fold, tau_m,
                )
                if gf_v is not None:
                    grad_ratio_field_to_v = gf_v
                if gf_m is not None:
                    grad_ratio_field_to_main = gf_m
                if gi_r is not None:
                    grad_ratio_intra_to_root = gi_r

            elapsed = wall_offset + (perf_counter() - wall_start)
            petaflops = flop_ledger.total_petaflops()
            wnorm = float(sum(float((p.detach().float() ** 2).sum().item()) for p in model.parameters()) ** 0.5)
            diag_sec = perf_counter() - diagnosing
            intra_w_mean = (intra_w_sum / max(1, intra_trees_seen)) if intra_trees_seen > 0 else 0.0
            intra_valid_frac = (intra_valid_trees / max(1, intra_trees_seen)) if intra_trees_seen > 0 else 0.0
            intra_n1_frac = (intra_n1_trees / max(1, intra_valid_trees)) if intra_valid_trees > 0 else 0.0
            intra_elig_mean = (intra_elig_sum / max(1, intra_trees_seen)) if intra_trees_seen > 0 else 0.0
            entry = {
                "round": r + 1,
                "cum_nn_evals": int(cum_evals),
                "train_rows": int(train_rows),
                "total_petaflops": float(petaflops),
                "wall_seconds": float(elapsed),
                "root_buf_size": int(buf.size),
                "buf_rows_added": int(buf.total_rows_added),
                "n_trajs": int(n_trajs),
                "dag_hits": int(total_dag_hits),
                "rgsc_restarts": int(rgsc_restarts),
                "ews_nonzero_grad_frac": 1.0 if cfg.use_ews_flow else 0.0,
                "train_loss": float(latest_loss),
                "train_policy_loss": float(latest_policy_loss),
                "train_value_loss": float(latest_value_loss),
                "wnorm": float(wnorm),
                "lr": float(cur_lr),
                "tau_play": float(cur_tau_play),
                "swa_count": int(swa_count) if swa_ready else 0,
                "intra_w_mean": float(intra_w_mean),
                "intra_valid_frac": float(intra_valid_frac),
                "intra_n1_frac": float(intra_n1_frac),
                "intra_eligible_mean": float(intra_elig_mean),
                "field_eff_weight": float(runner.field_eff_weight or 0.0),
                "grad_ratio_field_to_v": None if is_iface_mode else float(grad_ratio_field_to_v),
                "grad_ratio_field_to_main": None if is_iface_mode else float(grad_ratio_field_to_main),
                "grad_ratio_intra_to_root": float(grad_ratio_intra_to_root),
                **sp_round_stats,
                **iface_tracker.summary(),
            }
            history.append(entry)
            if len(history) > 4096:
                history = history[-2048:]
            round_entry = entry
            swa_tag = f" swa={swa_count if swa_ready else 0}/{swa_scale}({'swa' if use_swa_pub else 'raw'})" if swa_enabled else ""
            gate_lrs = [float(pg["lr"]) for pg in optimizer.param_groups if pg.get("group_name") == "auto_gate_logits"]
            gate_lr_tag = f" lr_g={gate_lrs[0]:.2e}" if gate_lrs else ""
            print(
                f"  [{game.name}|{arm_name}|s{seed}] r={r+1}/{rounds} evals={cum_evals} "
                f"rows={train_rows} PF={petaflops:.4f} roots={buf.size} trajs={n_trajs} "
                f"dag={total_dag_hits} rgsc={rgsc_restarts} loss={latest_loss:.4f} wnorm={wnorm:.1f} lr={cur_lr:.2e}{gate_lr_tag}{swa_tag} t={elapsed:.1f}s",
                flush=True,
            )

        if live_round is not None:
            live_round["metrics_sec"] = metrics_sec
            live_round["diag_sec"] = diag_sec
        publishing = perf_counter()
        if spool_path is not None:
            publish_actor_model(
                spool_path,
                model=model,
                round_idx=r + 1,
                cum_evals=cum_evals,
                game_name=game.name,
                arm_name=actor_arm or arm_name,
                cfg=replace(cfg, n_evals_full=compute_continual_evals_full(cfg, buf.total_rows_added)),
                tau_play=float(cur_tau_play),
                swa_params=swa_params if use_swa_pub else None,
                swa_count=swa_count if use_swa_pub else 0,
            )

        if round_callback is not None:
            if round_entry is not None:
                cb_entry = {
                    **round_entry,
                    "new_milestone": bool(new_milestone_saved),
                    "migrated_at_evals": int(migrated_at_evals),
                    "milestone_records": dict(milestone_records),
                    "ext_restarts": int(ext_restarts),
                    "history": history,
                }
            else:
                cb_entry = {
                    "round": int(r + 1),
                    "cum_nn_evals": int(cum_evals),
                    "train_rows": int(train_rows),
                    "tau_play": float(cur_tau_play),
                    "swa_count": int(swa_count) if swa_ready else 0,
                    "new_milestone": bool(new_milestone_saved),
                    "migrated_at_evals": int(migrated_at_evals),
                    "milestone_records": dict(milestone_records),
                    "ext_restarts": int(ext_restarts),
                    "total_petaflops": float(flop_ledger.total_petaflops()),
                    "wall_seconds": float(wall_offset + (perf_counter() - wall_start)),
                    "history": history,
                }
            round_callback(int(r + 1), model, swa_params if swa_ready else None, buf, cb_entry)

        saved_now = False
        save_checkpoint = (live_round["upload_resume"] if live_round is not None else
                           checkpoint_every > 0 and ((r + 1) % checkpoint_every == 0 or r == end_round - 1))
        if save_dir is not None and save_checkpoint:
            _save_round_resume(r + 1)
            saved_now = True

        if hb_path is not None or save_dir is not None:
            round_record = {
                "round": r + 1,
                "cum_nn_evals": int(cum_evals),
                "wall_seconds": float(wall_offset + (perf_counter() - wall_start)),
                "epoch": time.time(),
                **sp_round_stats,
            }
            round_line = json.dumps(round_record) + "\n"
            if hb_path is not None:
                hb_path.parent.mkdir(parents=True, exist_ok=True)
                with hb_path.open("a", encoding="utf-8") as hb_fh:
                    hb_fh.write(round_line)
                    hb_fh.flush()
            if save_dir is not None:
                sp_rounds_fp = save_dir / f"{game.name}_{arm_name}_sp_rounds.jsonl"
                with sp_rounds_fp.open("a", encoding="utf-8") as sp_fh:
                    sp_fh.write(round_line)
                    sp_fh.flush()

        def _make_post_cb_entry(*, sigterm_checkpoint: bool) -> dict:
            base = (
                dict(round_entry)
                if round_entry is not None
                else {
                    "round": int(r + 1),
                    "cum_nn_evals": int(cum_evals),
                    "train_rows": int(train_rows),
                    "tau_play": float(cur_tau_play),
                    "swa_count": int(swa_count) if swa_ready else 0,
                    "total_petaflops": float(flop_ledger.total_petaflops()),
                    "wall_seconds": float(wall_offset + (perf_counter() - wall_start)),
                }
            )
            base.update({
                "new_milestone": bool(new_milestone_saved),
                "post_checkpoint": True,
                "sigterm_checkpoint": bool(sigterm_checkpoint),
                "migrated_at_evals": int(migrated_at_evals),
                "milestone_records": dict(milestone_records),
                "ext_restarts": int(ext_restarts),
                "history": history,
            })
            return base

        if live_round is None and saved_now and save_dir is not None and round_callback is not None:
            round_callback(int(r + 1), model, swa_params if swa_ready else None, buf, _make_post_cb_entry(sigterm_checkpoint=bool(_stop_requested)))

        if _stop_requested:
            if save_dir is not None and not saved_now:
                _save_round_resume(r + 1)
                if round_callback is not None:
                    round_callback(int(r + 1), model, swa_params if swa_ready else None, buf, _make_post_cb_entry(sigterm_checkpoint=True))
            print(
                f"  [{game.name}|{arm_name}|s{seed}] SIGTERM graceful checkpoint at r={r+1}/{rounds} evals={cum_evals}",
                flush=True,
            )
            if _is_main_thread and _prev_sigterm is not None:
                signal.signal(signal.SIGTERM, _prev_sigterm)
            raise SystemExit(75)

        if live_round is not None:
            history[-1]["publish_seconds"] = perf_counter() - publishing
            cpu_rng = torch.get_rng_state()
            np_rng = np.random.get_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            wall_offset += perf_counter() - wall_start
            live_round = yield {
                "history": history, "completed_rounds": r + 1, "shard_verdicts": ing["shard_verdicts"],
                "training_metrics": training_metrics,
            }
            while True:
                wall_start = perf_counter()
                torch.set_rng_state(cpu_rng)
                np.random.set_state(np_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                if live_round is None or not live_round.get("flush_resume_only"):
                    break
                save_dir = live_round["save_dir"]
                _save_round_resume(r + 1)
                wall_offset += perf_counter() - wall_start
                live_round = yield {"flushed_round": r + 1}

    if _is_main_thread and _prev_sigterm is not None:
        signal.signal(signal.SIGTERM, _prev_sigterm)

    if save_dir is not None:
        _save_ckpt(save_dir / f"{game.name}_{arm_name}.pt", model)
        final_swa_fp = save_dir / f"{game.name}_{arm_name}_swa.pt"
        if swa_enabled and swa_params is not None and swa_count > 0:
            _save_state_dict(final_swa_fp, _build_swa_state_dict(model, swa_params))
        else:
            final_swa_fp.unlink(missing_ok=True)
    return {
        "shard_verdicts": ing["shard_verdicts"] if spool_path is not None and start_round < end_round else [],
        "arm": arm_name,
        "seed": seed,
        "completed_rounds": int(max(start_round, int(end_round))),
        "last_tau_play": float(cur_tau_play),
        "param_count": sum(p.numel() for p in model.parameters()),
        "cum_nn_evals": cum_evals,
        "train_rows": train_rows,
        "online_train_rows": train_rows,
        "train_root_rows": int(runner.train_root_rows),
        "train_intra_rows": int(runner.train_intra_rows),
        "target_fwd_rows": 0,
        "migrated_at_evals": int(migrated_at_evals),
        "milestone_records": dict(milestone_records),
        "loop_intra_dispatch_version": (int(_LOOP_INTRA_DISPATCH_VERSION) if (cfg.arch in _LOOP_ARCHS and cfg.intra_tree_policy) else None),
        "attempted_steps_by_iters": {str(k): int(v) for k, v in sorted(runner.attempted_steps_by_iters.items())} if runner.attempted_steps_by_iters else None,
        "skipped_nonfinite_steps": int(runner.skipped_nonfinite_steps),
        "train_steps_by_iters": {str(k): int(v) for k, v in sorted(runner.train_steps_by_iters.items())} if runner.train_steps_by_iters else None,
        "train_intra_n_iters": runner._resolve_intra_n_iters(None) if (cfg.arch in _LOOP_ARCHS and cfg.adaptive_loop_leaf_iters is not None) else None,
        "eval_root_n_iters": getattr(model, "adaptive_loop_root_iters", None),
        "eval_leaf_n_iters": getattr(model, "adaptive_loop_leaf_iters", None),
        "fwd_flops_by_iters": {str(k): float(v) for k, v in flop_ledger.fwd_flops_by_iters.items()} if flop_ledger.fwd_flops_by_iters else None,
        "compile_train_active": bool(model._compiled_train_outer is not None or runner._compiled_suite is not None),
        "compile_eval_active": bool(compile_eval_active),
        "eval_wrapper_telemetry": (eval_model.telemetry_summary() if isinstance(eval_model, CompiledEvalWrapper) else None),
        **flop_ledger.state_dict(),
        "total_dag_hits": int(total_dag_hits),
        "rgsc_restarts": int(rgsc_restarts),
        "ext_restarts": int(ext_restarts),
        "ews_nonzero_grad_frac": 1.0 if cfg.use_ews_flow else 0.0,
        "intra_w_mean": float((intra_w_sum / max(1, intra_trees_seen)) if intra_trees_seen > 0 else 0.0),
        "intra_valid_frac": float((intra_valid_trees / max(1, intra_trees_seen)) if intra_trees_seen > 0 else 0.0),
        "intra_n1_frac": float((intra_n1_trees / max(1, intra_valid_trees)) if intra_valid_trees > 0 else 0.0),
        "intra_eligible_mean": float((intra_elig_sum / max(1, intra_trees_seen)) if intra_trees_seen > 0 else 0.0),
        "field_eff_weight": float(runner.field_eff_weight or 0.0),
        "grad_ratio_field_to_v": None if is_iface_mode else float(grad_ratio_field_to_v),
        "grad_ratio_field_to_main": None if is_iface_mode else float(grad_ratio_field_to_main),
        "grad_ratio_intra_to_root": float(grad_ratio_intra_to_root),
        **iface_tracker.summary(),
        "base_lrs": list(base_lrs),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "lr_schedule": str(cfg.lr_schedule),
        "lr_min_ratio": float(cfg.lr_min_ratio),
        "lr_warmup_rounds": int(cfg.lr_warmup_rounds),
        "gate_lr_mult": float(cfg.gate_lr_mult),
        "gate_weight_decay": float(cfg.gate_weight_decay),
        "gate_min_floor": float(cfg.gate_min_floor),
        "edge_dist_k": int(cfg.edge_dist_k),
        "swa_scale": int(cfg.swa_scale),
        "swa_every": int(cfg.swa_every),
        "swa_start_round": int(cfg.swa_start_round),
        "swa_count": int(swa_count) if (swa_enabled and swa_params is not None and swa_count > 0) else 0,
        "total_petaflops": flop_ledger.total_petaflops(),
        "estimated_petaflops": flop_ledger.total_petaflops(),
        "wall_seconds": float(wall_offset + (perf_counter() - wall_start)),
        "history": history,
        "model": model,
    }
