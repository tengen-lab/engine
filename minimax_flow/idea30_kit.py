"""Shared SSOT specs, statistics, frozen ridge probing, model IO, calibration, and arena runner for idea-0030."""
from __future__ import annotations

import fcntl
import hashlib
from minimax_flow.actor_weights import load_actor_weights
import json
import math
import re
import os
from pathlib import Path
import tempfile
from typing import Callable

import numpy as np
import torch

from minimax_flow.arena import collect_match_telemetry, play_paired_match
from minimax_flow.games import GAMES, Game
from minimax_flow.go9 import Go9Game
from minimax_flow.model import BoardTransformer
from minimax_flow.pb_bvw import GumbelSearchAgent, estimate_fwd_flops_per_state, select_amp_dtype


BACKBONE_SPECS: dict[str, dict] = {
    "B": {"arch": "hybrid", "d_model": 128, "n_heads": 4, "depth": 6, "pos_mode": "legacy", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U": {"arch": "u_dense", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_dw": {"arch": "u_dwconv", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "R": {"arch": "u_ray", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "R0": {"arch": "u_ray_lti", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "D": {"arch": "u_diff", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_split": {"arch": "u_split", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_dw_ray": {"arch": "u_dw_ray", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "D_r6v2": {"arch": "u_diff", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "p_full_mode": "uncertainty_v2", "unc_p_min": 0.12, "intra_tree_min_visits": 2},
    "U_split_r6v2": {"arch": "u_split", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "p_full_mode": "uncertainty_v2", "unc_p_min": 0.12, "intra_tree_min_visits": 2},
    "U_dw_ray_r6v2": {"arch": "u_dw_ray", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "p_full_mode": "uncertainty_v2", "unc_p_min": 0.12, "intra_tree_min_visits": 2},
    "U_split_ray2_r6v2": {"arch": "u_split_ray2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "p_full_mode": "uncertainty_v2", "unc_p_min": 0.12, "intra_tree_min_visits": 2},
    "U_dw_ray_loop": {"arch": "u_dw_ray_loop", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 2, "loop_train_iters": (1, 2), "adaptive_loop_root_iters": 2, "adaptive_loop_leaf_iters": 1, "intra_tree_min_visits": 2},
    "U_los": {"arch": "u_los", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_dw_los": {"arch": "u_dw_los", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_dw_los_r6v2": {"arch": "u_dw_los", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "p_full_mode": "uncertainty_v2", "unc_p_min": 0.12, "intra_tree_min_visits": 2},
    "U_dw_los_loop_r6v2": {"arch": "u_dw_los_loop", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 2, "loop_train_iters": (1, 2), "adaptive_loop_root_iters": 2, "adaptive_loop_leaf_iters": 1, "p_full_mode": "uncertainty_v2", "unc_p_min": 0.12, "intra_tree_min_visits": 2},
    "U_ray2": {"arch": "u_ray2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_dw_ray2": {"arch": "u_dw_ray2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_split_ray2": {"arch": "u_split_ray2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_split_loop": {"arch": "u_split_loop", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 2, "loop_train_iters": (1, 2), "adaptive_loop_root_iters": 2, "adaptive_loop_leaf_iters": 1, "intra_tree_min_visits": 2},
    "D_bilin": {"arch": "u_diff_bilin", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_db": {"arch": "u_dense_dbilin", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_auto": {"arch": "u_auto_gate", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_auto_v2": {"arch": "u_auto_gate_v2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": ()},
    "U_auto_v21": {"arch": "u_auto_gate_v2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "gate_lr_mult": 2.5, "gate_weight_decay": 0.20, "gate_min_floor": 0.03},
    "U_auto_v22": {"arch": "u_auto_gate_v2", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "gate_lr_mult": 2.5, "gate_weight_decay": 0.0, "gate_min_floor": 0.03},
    "U_auto_v22_fixdiff": {"arch": "u_auto_gate_v2_fixdiff", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "gate_lr_mult": 2.5, "gate_weight_decay": 0.0, "gate_min_floor": 0.03},
    "U_auto_v23a": {"arch": "u_auto_gate_v23a", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "gate_lr_mult": 2.5, "gate_weight_decay": 0.0, "gate_min_floor": 0.03},
    "U_auto_v23b": {"arch": "u_auto_gate_v23b", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "gate_lr_mult": 2.5, "gate_weight_decay": 0.0, "gate_min_floor": 0.03},
    "U_auto_v23": {"arch": "u_auto_gate_v23", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 1, "loop_train_iters": (), "gate_lr_mult": 2.5, "gate_weight_decay": 0.0, "gate_min_floor": 0.03},
    "L": {"arch": "u_loop", "d_model": 192, "n_heads": 3, "depth": 9, "pos_mode": "edge_dist", "loop_mid_iters": 2, "loop_train_iters": (1, 2, 4)},
}

IFACE_MODES: dict[str, dict] = {
    "fixed_0035": {"field_balance_mode": "interface_fixed", "field_grad_target": 0.035, "field_balance_ema": 0.90},
    "rmsnorm_cos_ema": {"field_balance_mode": "rmsnorm_cos_ema", "field_grad_target": 0.25, "field_balance_ema": 0.90},
    "rmsnorm_cos": {"field_balance_mode": "rmsnorm_cos", "field_grad_target": 0.25, "field_balance_ema": 0.90},
}

GATE1_ARMS: dict[str, dict] = {
    **{k: {**spec, **IFACE_MODES["fixed_0035"]} for k, spec in BACKBONE_SPECS.items()},
    "U_rcos": {**BACKBONE_SPECS["U"], **IFACE_MODES["rmsnorm_cos"]},
    "U_rcos_ema": {**BACKBONE_SPECS["U"], **IFACE_MODES["rmsnorm_cos_ema"]},
}


def save_json_atomic(path: Path, obj: object) -> None:
    """Atomically serialize JSON to `path` via same-directory temp replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_hardware_info(device: torch.device, *, allow_fp16: bool = True) -> tuple[str, str]:
    amp_dtype, _ = select_amp_dtype(device, allow_fp16=allow_fp16)
    amp_name = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "float32"
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    return dev_name, amp_name


def wilson_one_sided_lcb(wins_eq: float, n_games: int, z: float = 1.6448536) -> float:
    if n_games <= 0:
        return 0.0
    p = max(0.0, min(1.0, float(wins_eq) / float(n_games)))
    n = float(n_games)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom)


def wilson_clustered(cluster_scores: list[float]) -> float:
    if not cluster_scores:
        return 0.0
    return wilson_one_sided_lcb(2.0 * float(sum(cluster_scores)), 2 * len(cluster_scores))


def paired_ci(scores: list[float]) -> dict[str, float | int | None]:
    n = len(scores)
    if n <= 0:
        return {"n_openings": 0, "mean": None, "paired_se": None, "paired_ci95_low": None, "paired_ci95_high": None}
    arr = np.asarray(scores, dtype=np.float64)
    mean = float(arr.mean())
    if n < 2:
        return {"n_openings": int(n), "mean": mean, "paired_se": None, "paired_ci95_low": None, "paired_ci95_high": None}
    se = float(arr.std(ddof=1) / math.sqrt(n))
    return {
        "n_openings": int(n),
        "mean": mean,
        "paired_se": se,
        "paired_ci95_low": mean - 1.959964 * se,
        "paired_ci95_high": mean + 1.959964 * se,
    }


def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _clopper_pearson_lcb95(successes: float, trials: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson Beta(s, n-s+1) lower bound (exact only for i.i.d. Bernoulli {0, 1} trials)."""
    n = int(trials)
    if n <= 0 or successes <= 0.0:
        return 0.0
    s = min(float(n), float(successes))
    if s >= float(n):
        return float(alpha ** (1.0 / n))
    lo, hi = 0.0, 1.0
    a, b = s, float(n) - s + 1.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _hoeffding_lcb95(
    scores: list[float],
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    alpha: float = 0.05,
) -> float | None:
    """Distribution-free finite-sample one-sided LCB via Hoeffding's inequality for independent bounded scores."""
    n = len(scores)
    if n <= 0:
        return None
    for x in scores:
        fx = float(x)
        if not math.isfinite(fx) or fx < lo - 1e-9 or fx > hi + 1e-9:
            return None
    mean = float(sum(float(x) for x in scores)) / float(n)
    rad = (float(hi) - float(lo)) * math.sqrt(-math.log(float(alpha)) / (2.0 * float(n)))
    return float(max(float(lo), min(float(hi), mean - rad)))


def compute_openings_digest(ops: list) -> str:
    """Deterministic length-prefixed SHA-1 prefix for an ordered opening suite."""
    h = hashlib.sha1()
    for op in ops:
        if isinstance(op, (bytes, bytearray, memoryview)):
            b = bytes(op)
        elif hasattr(op, "tobytes"):
            b = op.tobytes()
        else:
            b = repr(op).encode("utf-8")
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    return h.hexdigest()[:12]


def paired_stats_full(scores: list[float]) -> dict[str, float | int | None]:
    ci = paired_ci(scores)
    mean, se = ci["mean"], ci["paired_se"]
    lcb95 = (float(mean) - 1.6448536 * float(se)) if (mean is not None and se is not None) else None
    cons = _hoeffding_lcb95([float(x) for x in scores])
    return {
        **ci,
        "paired_lcb95": lcb95,
        "paired_lcb95_normal": lcb95,
        "paired_lcb95_conservative": cons,
    }


def build_idea30_model(
    game: Game,
    spec: dict,
    *,
    pass_token_mode: str = "cls",
    value_bins: int = 3,
    loop_mid_iters_override: int | None = None,
    adaptive_loop_root_iters_override: int | None = None,
    adaptive_loop_leaf_iters_override: int | None = None,
    use_grad_checkpoint: bool = False,
) -> BoardTransformer:
    """Instantiate an idea-0030 `BoardTransformer` cleanly from a canonical spec dict."""
    arch = str(spec["arch"])
    kw: dict = dict(
        d_model=int(spec["d_model"]),
        n_heads=int(spec["n_heads"]),
        depth=int(spec["depth"]),
        enable_work_head=False,
        detach_work_head=True,
        arch=arch,
        value_bins=int(value_bins),
        pass_token_mode=str(pass_token_mode),
        use_grad_checkpoint=bool(use_grad_checkpoint),
        rule_cond_modes=int(spec.get("rule_cond_modes", getattr(game, "rule_cond_modes", 0))),
    )
    if arch.startswith(("u_", "h_")):
        kw["pos_mode"] = str(spec["pos_mode"])
        kw["loop_mid_iters"] = int(loop_mid_iters_override or spec["loop_mid_iters"])
        kw["d_outer_override"] = int(spec["d_model"])
        kw["n_heads_override"] = int(spec["n_heads"])
        for opt_k in (
            "n_registers",
            "use_cls_pool",
            "slot2_full_tokens",
            "d_outer_override",
            "d_inner_override",
            "n_heads_override",
            "n_outer_override",
            "ffn_hidden_override",
            "geom_mode",
            "agg_mode",
            "sum_scale",
            "graph_connectivity",
            "flat_zero_init",
            "use_flex_attn",
            "stem_mode",
            "cond_mode",
            "cond_start_layer",
            "cond_norm",
            "gate_min_floor",
            "edge_dist_k",
        ):
            if opt_k in spec and spec[opt_k] is not None:
                val = spec[opt_k]
                if opt_k in ("use_cls_pool", "slot2_full_tokens", "flat_zero_init", "use_flex_attn", "cond_norm"):
                    kw[opt_k] = bool(val)
                elif opt_k in ("geom_mode", "agg_mode", "cond_mode", "stem_mode"):
                    kw[opt_k] = str(val)
                elif opt_k in ("sum_scale", "gate_min_floor"):
                    kw[opt_k] = float(val)
                else:
                    kw[opt_k] = int(val)
    model = BoardTransformer(game, **kw)
    if arch.startswith(("u_", "h_")) and hasattr(model, "adaptive_loop_root_iters"):
        eff_root = (
            adaptive_loop_root_iters_override
            if (loop_mid_iters_override is not None or adaptive_loop_root_iters_override is not None)
            else spec.get("adaptive_loop_root_iters")
        )
        eff_leaf = (
            adaptive_loop_leaf_iters_override
            if (loop_mid_iters_override is not None or adaptive_loop_leaf_iters_override is not None)
            else spec.get("adaptive_loop_leaf_iters")
        )
        model.adaptive_loop_root_iters = int(eff_root) if eff_root is not None else None
        model.adaptive_loop_leaf_iters = int(eff_leaf) if eff_leaf is not None else None
    return model


def build_idea30_model_from_meta(
    meta: dict,
    device: torch.device,
    *,
    loop_mid_iters_override: int | None = None,
    adaptive_loop_root_iters_override: int | None = None,
    adaptive_loop_leaf_iters_override: int | None = None,
) -> BoardTransformer:
    """Instantiate an idea-0030 `BoardTransformer` from an already-validated metadata dict."""
    gname = str(meta.get("game", "go9"))
    game = Go9Game(max_moves=160) if gname == "go9" else GAMES[gname]
    arch = str(meta.get("arch", "hybrid"))
    spec: dict[str, object] = {
        "arch": arch,
        "d_model": int(meta.get("d_model", 128 if arch == "hybrid" else 192)),
        "n_heads": int(meta.get("n_heads", 4 if arch == "hybrid" else 3)),
        "depth": int(meta.get("depth", 6 if arch == "hybrid" else 9)),
        "pos_mode": str(meta.get("pos_mode", "legacy" if arch == "hybrid" else "edge_dist")),
        "loop_mid_iters": int(meta.get("loop_mid_iters", 1)),
    }
    for opt_k in (
        "n_registers",
        "use_cls_pool",
        "slot2_full_tokens",
        "d_outer_override",
        "d_inner_override",
        "n_heads_override",
        "n_outer_override",
        "ffn_hidden_override",
        "geom_mode",
        "agg_mode",
        "sum_scale",
        "graph_connectivity",
        "flat_zero_init",
        "use_flex_attn",
        "stem_mode",
        "cond_mode",
        "cond_start_layer",
        "cond_norm",
        "gate_min_floor",
        "edge_dist_k",
        "adaptive_loop_root_iters",
        "adaptive_loop_leaf_iters",
        "rule_cond_modes",
    ):
        if opt_k in meta and meta[opt_k] is not None:
            spec[opt_k] = meta[opt_k]
    return build_idea30_model(
        game,
        spec,
        pass_token_mode=str(meta.get("pass_token_mode", "cls")),
        value_bins=int(meta.get("value_bins", 3)),
        loop_mid_iters_override=loop_mid_iters_override,
        adaptive_loop_root_iters_override=adaptive_loop_root_iters_override,
        adaptive_loop_leaf_iters_override=adaptive_loop_leaf_iters_override,
    ).to(device)


def state_dicts_equal(sd_a: dict, sd_b: dict) -> bool:
    """Exact bit-for-bit tensor comparison across two PyTorch state_dicts (independent of zip headers)."""
    if set(sd_a.keys()) != set(sd_b.keys()):
        return False
    for k, va in sd_a.items():
        vb = sd_b[k]
        if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
            if va.shape != vb.shape or va.dtype != vb.dtype or not torch.equal(va.detach().cpu(), vb.detach().cpu()):
                return False
        elif va != vb:
            return False
    return True


def read_ckpt_state_dict_with_sha(ckpt_path: Path, device: torch.device) -> tuple[dict, str]:
    """Read checkpoint bytes from disk once, hash them cryptographically, and decode `state_dict`."""
    raw_bytes = ckpt_path.read_bytes()
    sha = sha256_bytes(raw_bytes)
    sd = load_actor_weights(raw_bytes, device)
    return sd, sha


def load_idea30_model_with_sha(
    ckpt_path: Path,
    meta_path: Path,
    device: torch.device,
    *,
    loop_mid_iters_override: int | None = None,
    adaptive_loop_root_iters_override: int | None = None,
    adaptive_loop_leaf_iters_override: int | None = None,
) -> tuple[BoardTransformer, dict, str]:
    """Load checkpoint bytes once, hash them cryptographically, and restore the model."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = build_idea30_model_from_meta(
        meta,
        device,
        loop_mid_iters_override=loop_mid_iters_override,
        adaptive_loop_root_iters_override=adaptive_loop_root_iters_override,
        adaptive_loop_leaf_iters_override=adaptive_loop_leaf_iters_override,
    )
    sd, sha = read_ckpt_state_dict_with_sha(ckpt_path, device)
    model.load_state_dict(sd)
    model.eval()
    return model, meta, sha


def is_recorded_milestone(meta: dict, mv: int) -> bool:
    """Check strictly whether milestone `mv` is recorded in `meta` (`{}` denies all; absent/None uses legacy cum_nn_evals > 0)."""
    m = int(mv)
    if m <= 0:
        return False
    if "milestone_records" in meta and meta["milestone_records"] is not None:
        ms_recs = meta["milestone_records"]
        return isinstance(ms_recs, dict) and (str(m) in ms_recs)
    cum_ev = int(meta.get("cum_nn_evals", 0))
    return cum_ev > 0 and m <= cum_ev


def resolve_milestone_swa_count(meta: dict, milestone: int = 0) -> int:
    """Resolve exact `swa_count` at save time for `milestone` (0 means final checkpoint; <0 raises)."""
    ms = int(milestone)
    if ms < 0:
        raise ValueError(f"milestone must be >= 0, got {ms}")
    if ms == 0:
        return int(meta.get("swa_count", 0))
    if "milestone_records" in meta and meta["milestone_records"] is not None:
        ms_recs = meta["milestone_records"]
        if isinstance(ms_recs, dict) and str(ms) in ms_recs:
            rec = ms_recs[str(ms)]
            if isinstance(rec, dict):
                return int(rec.get("swa_count", 0))
        return 0
    hist = meta.get("history")
    if isinstance(hist, list):
        after = next((h for h in hist if int(h.get("cum_nn_evals", 0)) >= ms), None)
        if after is not None:
            return int(after.get("swa_count", 0))
    return 0


def is_allowed_meta_player(
    meta: dict,
    player_name: str,
    *,
    extra_allowed: set[str] | None = None,
) -> bool:
    """Validate whether a ladder player label corresponds to a recorded raw/SWA milestone or explicit final label."""
    if extra_allowed and player_name in extra_allowed:
        return True
    m = re.match(r"^e([0-9]+)(_swa)?$", str(player_name))
    if not m:
        return False
    mv = int(m.group(1))
    is_swa = bool(m.group(2))
    if not is_recorded_milestone(meta, mv):
        return False
    if is_swa and resolve_milestone_swa_count(meta, mv) <= 0:
        return False
    return True


def select_eval_checkpoint(
    save_dir: Path,
    game_name: str,
    save_tag: str,
    meta: dict,
    eval_weights: str,
    *,
    milestone: int = 0,
) -> tuple[Path, str]:
    """Select verified raw or SWA checkpoint path (no silent fallback when SWA is expected)."""
    ms = int(milestone)
    if ms < 0:
        raise ValueError(f"milestone must be >= 0, got {ms}")
    if ms > 0 and not is_recorded_milestone(meta, ms):
        raise FileNotFoundError(f"Milestone {ms} is not recorded in metadata")
    ms_suf = f"_e{ms}" if ms > 0 else ""
    raw_fp = save_dir / f"{game_name}_{save_tag}{ms_suf}.pt"
    swa_fp = save_dir / f"{game_name}_{save_tag}{ms_suf}_swa.pt"
    swa_cnt = resolve_milestone_swa_count(meta, ms)
    if not raw_fp.exists() and eval_weights != "swa":
        raise FileNotFoundError(f"Missing checkpoint: {raw_fp}")
    if eval_weights == "swa":
        if swa_cnt <= 0 or not swa_fp.exists():
            raise FileNotFoundError(
                f"--eval-weights=swa requested but unavailable (swa_count={swa_cnt}, exists={swa_fp.exists()}): {swa_fp}"
            )
        return swa_fp, "swa"
    if eval_weights == "auto" and swa_cnt > 0:
        if not swa_fp.exists():
            raise FileNotFoundError(f"Metadata reports swa_count={swa_cnt} but missing SWA checkpoint: {swa_fp}")
        return swa_fp, "swa"
    return raw_fp, "raw"


def paths_refer_to_same_target(a: Path, b: Path) -> bool:
    """Detect symlink and case-insensitive aliases between output path `a` and protected ladder path `b`."""
    if a.exists() and b.exists() and os.path.samefile(a, b):
        return True
    ra, rb = a.resolve(), b.resolve()
    if ra == rb:
        return True
    pa = a.parent if a.parent.exists() else None
    pb = b.parent if b.parent.exists() else None
    if pa is not None and pb is not None and os.path.samefile(pa, pb) and a.name.casefold() == b.name.casefold():
        if b.exists() and (pa / a.name).exists() and os.path.samefile(pa / a.name, b):
            return True
        if a.exists() and (pb / b.name).exists() and os.path.samefile(a, pb / b.name):
            return True
        cur = pa.resolve()
        while cur.parent != cur:
            swapped = cur.name.swapcase()
            if swapped != cur.name and (cur.parent / swapped).exists() and os.path.samefile(cur, cur.parent / swapped):
                return True
            cur = cur.parent
    return False


def resolve_eval_identities(
    save_dir: Path,
    game_name: str,
    save_tag: str,
    meta: dict,
    ms: int,
    ckpt_ms_list: list[tuple[int, Path]],
    raw_sd: dict,
    swa_sd: dict | None,
    *,
    reserved_names: set[str] | None = None,
) -> dict:
    """Resolve raw and SWA ladder player names and opponent sets independently without collision or orphan aliasing."""
    ms_i = int(ms)
    if ms_i < 0:
        raise ValueError(f"milestone must be >= 0, got {ms_i}")
    sorted_ms = sorted(ckpt_ms_list, key=lambda x: x[0])
    sorted_map = dict(sorted_ms)
    if ms_i > 0:
        raw_prev = [mv for mv, _ in sorted_ms if mv < ms_i]
        swa_prev = list(raw_prev) if swa_sd is not None else []
        if swa_sd is not None and not swa_prev and not state_dicts_equal(raw_sd, swa_sd) and ms_i in sorted_map:
            swa_prev = [ms_i]
        return {
            "eff_ms": ms_i,
            "cand_raw_name": f"e{ms_i}",
            "raw_prev": raw_prev,
            "cand_swa_name": f"e{ms_i}_swa" if swa_sd is not None else None,
            "swa_prev": swa_prev,
        }

    reserved = set(reserved_names or set())
    raw_matched: int | None = None
    for mv, fp in reversed(sorted_ms):
        sd_h = torch.load(fp, map_location="cpu", weights_only=True)
        if state_dicts_equal(raw_sd, sd_h):
            raw_matched = mv
            break

    cum_ev = int(meta.get("cum_nn_evals", 0))
    if raw_matched is not None:
        eff_ms = raw_matched
        cand_raw_name = f"e{raw_matched}"
        raw_prev = [mv for mv, _ in sorted_ms if mv < raw_matched]
    else:
        eff_ms = cum_ev if cum_ev > 0 else 0
        base_raw = f"e{eff_ms}"
        if is_recorded_milestone(meta, eff_ms) or base_raw in reserved:
            cand_raw_name = f"e{eff_ms}_final"
        else:
            cand_raw_name = base_raw
        raw_prev = [mv for mv, _ in sorted_ms if eff_ms == 0 or mv <= eff_ms]

    cand_swa_name: str | None = None
    swa_prev: list[int] = []
    if swa_sd is not None:
        swa_pat = re.compile(rf"^{re.escape(game_name)}_{re.escape(save_tag)}_e([0-9]+)_swa\.pt$")
        swa_cands: list[tuple[int, Path]] = []
        for p in save_dir.iterdir():
            if not p.is_file():
                continue
            m_sw = swa_pat.match(p.name)
            if m_sw is None:
                continue
            mv_sw = int(m_sw.group(1))
            if is_recorded_milestone(meta, mv_sw) and resolve_milestone_swa_count(meta, mv_sw) > 0:
                swa_cands.append((mv_sw, p))
        swa_cands.sort(key=lambda x: x[0])

        swa_matched: int | None = None
        for mv_sw, h_swa_fp in reversed(swa_cands):
            sd_hs = torch.load(h_swa_fp, map_location="cpu", weights_only=True)
            if state_dicts_equal(swa_sd, sd_hs):
                swa_matched = mv_sw
                break
        if swa_matched is not None:
            cand_swa_name = f"e{swa_matched}_swa"
            swa_prev = [mv for mv, _ in sorted_ms if mv < swa_matched]
            if not swa_prev and swa_matched in sorted_map:
                sd_rm = torch.load(sorted_map[swa_matched], map_location="cpu", weights_only=True)
                if not state_dicts_equal(swa_sd, sd_rm):
                    swa_prev = [swa_matched]
        else:
            swa_num = cum_ev if cum_ev > 0 else eff_ms
            base_swa = f"e{swa_num}_swa"
            if (is_recorded_milestone(meta, swa_num) and resolve_milestone_swa_count(meta, swa_num) > 0) or base_swa in reserved:
                cand_swa_name = f"e{swa_num}_final_swa"
            else:
                cand_swa_name = base_swa
            swa_prev = [mv for mv, _ in sorted_ms if swa_num == 0 or mv <= max(swa_num, eff_ms)]

    return {
        "eff_ms": int(eff_ms),
        "cand_raw_name": cand_raw_name,
        "raw_prev": raw_prev,
        "cand_swa_name": cand_swa_name,
        "swa_prev": swa_prev,
    }


def _r2_score(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    denom = float(((y_true - y_true.mean()) ** 2).sum().item())
    if denom <= 1e-12:
        return 0.0
    num = float(((y_true - y_pred) ** 2).sum().item())
    return float(1.0 - num / denom)


def _solve_ridge(x_fit: torch.Tensor, y_fit: torch.Tensor, x_eval: torch.Tensor, ridge_alpha: float) -> torch.Tensor:
    x_mean = x_fit.mean(dim=0, keepdim=True)
    y_mean = y_fit.mean()
    xf_c = x_fit - x_mean
    d_feat = xf_c.shape[1]
    gram = xf_c.t() @ xf_c + float(ridge_alpha) * torch.eye(d_feat, dtype=torch.float64)
    w = torch.linalg.solve(gram, xf_c.t() @ (y_fit - y_mean))
    return ((x_eval - x_mean) @ w) + y_mean


def fit_eval_ridge_probe(
    model: BoardTransformer,
    tok_arr: np.ndarray,
    msk_arr: np.ndarray,
    y_fit: torch.Tensor,
    y_eval: torch.Tensor,
    *,
    n_fit: int,
    n_eval: int,
    n_cells: int,
    device: torch.device,
    ridge_alpha: float = 1.0,
    pos_true_thresh: float = 3.0,
    pos_pred_thresh: float = 2.5,
    pos_op: str = "ge",
    bucket_values: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> dict:
    """Shared frozen ridge linear probe over `out['h'][:, 1:, :]` cell features."""
    model.eval()
    feats: list[torch.Tensor] = []
    r_it = getattr(model, "adaptive_loop_root_iters", None)
    with torch.no_grad():
        for s0 in range(0, len(tok_arr), 64):
            tb = torch.from_numpy(tok_arr[s0 : s0 + 64]).to(device)
            mb = torch.from_numpy(msk_arr[s0 : s0 + 64]).to(device)
            fwd_kw: dict = {"tau": 1.0, "return_interface": True}
            if r_it is not None:
                fwd_kw["n_iters"] = int(r_it)
            h_cells = model(tb, mb, **fwd_kw)["h"][:, 1:, :].detach().cpu().double()
            feats.append(h_cells.reshape(-1, h_cells.shape[-1]))
    x_all = torch.cat(feats, dim=0)
    split = int(n_fit) * int(n_cells)
    x_fit, x_eval = x_all[:split], x_all[split:]

    pred_all = _solve_ridge(x_fit, y_fit, x_eval, ridge_alpha)
    r2_all = _r2_score(pred_all, y_eval)

    active_fit = y_fit >= 1.0
    active_eval = y_eval >= 1.0
    r2_act, pos_acc, pos_recall, pos_maj, n_pos_eval = 0.0, 0.0, 0.0, 0.0, 0
    if int(active_fit.sum().item()) >= 20 and int(active_eval.sum().item()) >= 5:
        ya_e = y_eval[active_eval]
        pa_e = _solve_ridge(x_fit[active_fit], y_fit[active_fit], x_eval[active_eval], ridge_alpha)
        r2_act = _r2_score(pa_e, ya_e)
        tgt_pos = (ya_e >= pos_true_thresh) if pos_op == "ge" else (ya_e <= pos_true_thresh)
        pred_pos = (pa_e >= pos_pred_thresh) if pos_op == "ge" else (pa_e <= pos_pred_thresh)
        n_pos_eval = int(tgt_pos.sum().item())
        frac = float(tgt_pos.double().mean().item())
        pos_maj = max(frac, 1.0 - frac)
        pos_acc = float((pred_pos == tgt_pos).double().mean().item())
        if n_pos_eval > 0:
            pos_recall = float((pred_pos & tgt_pos).double().sum().item() / float(n_pos_eval))

    act_vals = y_eval[active_eval]
    buckets = {
        str(b): int((act_vals == float(b)).sum().item())
        for b in bucket_values
        if int((act_vals == float(b)).sum().item()) > 0
    }
    return {
        "n_states_fit": int(n_fit),
        "n_states_eval": int(n_eval),
        "n_active_fit": int(active_fit.sum().item()),
        "n_active_eval": int(active_eval.sum().item()),
        "n_pos_eval": n_pos_eval,
        "active_bucket_counts": buckets,
        "all_cells_r2": r2_all,
        "active_cells_r2": r2_act,
        "pos_acc": pos_acc,
        "pos_recall": pos_recall,
        "pos_majority_acc": pos_maj,
    }


def resolve_max_considered_actions(budget: int, mode: int | str = 16) -> int:
    """Resolve root Gumbel candidate breadth: legacy fixed `16` or budget-scaled `auto_scale` (`[16, 64]`)."""
    if isinstance(mode, str):
        s = mode.strip().lower()
        if s == "auto_scale":
            return max(16, min(64, int(budget) // 8))
        return max(2, int(s))
    return max(2, int(mode))


def calibrate_search_wallclock(
    game: Game,
    eval_models: dict[str, tuple[BoardTransformer, int | None]],
    device: torch.device,
    openings: list,
    *,
    budget: int = 16,
    arena_batch_size: int = 64,
    max_considered_actions: int | str = 16,
    n_states: int = 16,
    n_reps: int = 3,
) -> dict[str, dict]:
    """Measure live paired-search wallclock latency per move on `game` and `device`."""
    cal_rng = np.random.default_rng(2039)
    states: list = []
    if openings:
        idx = 0
        while len(states) < n_states and idx < len(openings) * 2:
            st = openings[idx % len(openings)]
            idx += 1
            for _ in range(int(cal_rng.integers(4, 18))):
                if game.terminal_value(st) is not None:
                    break
                acts = game.legal_actions(st)
                if len(acts) <= 1:
                    break
                st = game.step(st, int(acts[int(cal_rng.integers(0, len(acts)))]))
            if game.terminal_value(st) is None and len(game.legal_actions(st)) > 1:
                states.append(st)
    if not states:
        states = [game.initial_state()]
    batch_sz = max(1, int(arena_batch_size))
    k_eff = resolve_max_considered_actions(int(budget), max_considered_actions)
    out: dict[str, dict] = {}
    for label, (model, _) in eval_models.items():
        model.eval()
        ag = GumbelSearchAgent(
            game, model, device,
            budget_evals=budget, max_considered_actions=k_eff,
            c_visit=50.0, c_scale=1.0, use_proof_bounds=True,
        )
        ag.select_actions_batch(states, max_batch=batch_sz)
        times_ms: list[float] = []
        rows_list: list[int] = []
        for _ in range(max(1, int(n_reps))):
            ag._cache.clear()
            ag.reset_stats()
            ag.select_actions_batch(states, max_batch=batch_sz)
            times_ms.append(float(ag.stats_wall_s * 1000.0 / max(1, len(states))))
            rows_list.append(int(ag.stats_nn_rows))
        times_ms.sort()
        out[label] = {
            "ms_per_state": float(times_ms[len(times_ms) // 2]),
            "samples_ms_per_state": times_ms,
            "mean_nn_rows": float(sum(rows_list) / len(rows_list)),
            "n_states": len(states),
            "budget": int(budget),
            "max_considered_actions": int(k_eff),
        }
    return out


def symmetric_budget_pair(cost_cand: float, cost_ref: float, base_m: int = 16) -> tuple[int, int, float]:
    ratio = float(cost_cand) / max(1e-12, float(cost_ref))
    if ratio >= 1.0:
        return int(base_m), max(int(base_m), int(round(float(base_m) * ratio))), ratio
    return max(int(base_m), int(round(float(base_m) / max(1e-12, ratio)))), int(base_m), ratio


def estimate_search_flops_pair_per_state(
    model: BoardTransformer,
    game: Game,
    *,
    n_iters: int | None = None,
) -> tuple[float, float]:
    """Return `(root_flops, leaf_flops)` per evaluated search row matching native depth dispatch."""
    if n_iters is not None:
        f = float(estimate_fwd_flops_per_state(model, game, n_iters=n_iters))
        return f, f
    r_it = getattr(model, "adaptive_loop_root_iters", None)
    l_it = getattr(model, "adaptive_loop_leaf_iters", None)
    return (
        float(estimate_fwd_flops_per_state(model, game, n_iters=r_it)),
        float(estimate_fwd_flops_per_state(model, game, n_iters=l_it)),
    )


def resolve_iso_search_flops_pair(
    cand_root_f: float,
    cand_leaf_f: float,
    ref_root_f: float,
    ref_leaf_f: float,
    base_m: int = 16,
) -> dict:
    """Match total forward FLOPs for one search of `1 root + (m - 1) leaves`."""
    b = max(1, int(base_m))
    c0 = float(cand_root_f) + float(b - 1) * float(cand_leaf_f)
    r0 = float(ref_root_f) + float(b - 1) * float(ref_leaf_f)
    ratio0 = c0 / max(1e-12, r0)
    if c0 >= r0:
        mc = b
        mr = max(b, 1 + int(round((c0 - float(ref_root_f)) / max(1e-12, float(ref_leaf_f)))))
    else:
        mr = b
        mc = max(b, 1 + int(round((r0 - float(cand_root_f)) / max(1e-12, float(cand_leaf_f)))))
    c_tot = float(cand_root_f) + float(mc - 1) * float(cand_leaf_f)
    r_tot = float(ref_root_f) + float(mr - 1) * float(ref_leaf_f)
    return {
        "cand": int(mc),
        "ref": int(mr),
        "ratio": float(ratio0),
        "effective_search_flop_ratio": float(c_tot / max(1e-12, r_tot)),
        "cand_mflops": float(c0 / float(b) / 1e6),
        "ref_mflops": float(r0 / float(b) / 1e6),
        "cand_search_mflops": float(c_tot / 1e6),
        "ref_search_mflops": float(r_tot / 1e6),
    }


def resolve_dual_budgets(
    cand_label: str,
    ref_label: str,
    *,
    base_m: int = 16,
    wall_ms_map: dict[str, float],
    flops_map: dict[str, float],
    search_flops_pair_map: dict[str, tuple[float, float]] | None = None,
) -> dict[str, dict]:
    """Compute M16, iso-wallclock, and iso-FLOP paired search budgets for `cand` vs `ref`."""
    w_c, w_r = float(wall_ms_map[cand_label]), float(wall_ms_map[ref_label])
    mw_c, mw_r, w_ratio = symmetric_budget_pair(w_c, w_r, base_m)
    if (
        search_flops_pair_map is not None
        and cand_label in search_flops_pair_map
        and ref_label in search_flops_pair_map
    ):
        c_rf, c_lf = search_flops_pair_map[cand_label]
        r_rf, r_lf = search_flops_pair_map[ref_label]
        iso_flop_entry = resolve_iso_search_flops_pair(c_rf, c_lf, r_rf, r_lf, base_m=base_m)
    else:
        f_c, f_r = float(flops_map[cand_label]), float(flops_map[ref_label])
        mf_c, mf_r, f_ratio = symmetric_budget_pair(f_c, f_r, base_m)
        iso_flop_entry = {"cand": mf_c, "ref": mf_r, "ratio": f_ratio, "cand_mflops": f_c / 1e6, "ref_mflops": f_r / 1e6}
    return {
        "m16": {"cand": int(base_m), "ref": int(base_m), "ratio": 1.0},
        "iso_wall": {"cand": mw_c, "ref": mw_r, "ratio": w_ratio, "cand_ms": w_c, "ref_ms": w_r},
        "iso_flop": iso_flop_entry,
    }


class Idea30Arena:
    """Manages cached paired matches, opening-key provenance, CIs, and search telemetry."""

    def __init__(
        self,
        game: Game,
        eval_models: dict[str, tuple[BoardTransformer, int | None]],
        device: torch.device,
        *,
        arena_batch_size: int = 64,
        log_prefix: str = "[idea30:arena]",
    ) -> None:
        self.game = game
        self.eval_models = eval_models
        self.device = device
        self.arena_batch_size = max(0, int(arena_batch_size))
        self.use_batched = self.arena_batch_size > 0
        self.log_prefix = log_prefix
        self.results: dict[str, dict] = {}
        self.played_cache: dict[tuple[str, int, int, str, int, int, int, int], str] = {}

    def play_cached(
        self,
        cand_lbl: str,
        m_c: int,
        ref_lbl: str,
        m_r: int,
        ops: list,
        *,
        opening_seed: int,
        max_considered_actions: int | str = 16,
    ) -> tuple[str, dict, bool]:
        k_c = resolve_max_considered_actions(int(m_c), max_considered_actions)
        k_r = resolve_max_considered_actions(int(m_r), max_considered_actions)
        ops_digest = compute_openings_digest(ops)
        ck = (cand_lbl, int(m_c), int(k_c), ref_lbl, int(m_r), int(k_r), int(opening_seed), len(ops), ops_digest)
        suf_c = f"_k{k_c}" if max_considered_actions != 16 else ""
        suf_r = f"_k{k_r}" if max_considered_actions != 16 else ""
        mkey = f"{cand_lbl}@M{int(m_c)}{suf_c}_vs_{ref_lbl}@M{int(m_r)}{suf_r}"
        if ck in self.played_cache:
            orig_k = self.played_cache[ck]
            return orig_k, self.results[orig_k], True
        if mkey in self.results:
            mkey = f"{mkey}_s{int(opening_seed)}_n{len(ops)}_{ops_digest}"
        ag_a = GumbelSearchAgent(
            self.game, self.eval_models[cand_lbl][0], self.device,
            budget_evals=int(m_c), max_considered_actions=int(k_c),
            c_visit=50.0, c_scale=1.0, use_proof_bounds=True,
        )
        ag_b = GumbelSearchAgent(
            self.game, self.eval_models[ref_lbl][0], self.device,
            budget_evals=int(m_r), max_considered_actions=int(k_r),
            c_visit=50.0, c_scale=1.0, use_proof_bounds=True,
        )
        raw_res = play_paired_match(
            self.game, ag_a, ag_b, ops, batched=self.use_batched, max_batch=max(1, self.arena_batch_size),
        )
        telem = collect_match_telemetry(ag_a, ag_b)
        decisions_a = int(getattr(ag_a, "stats_decisions", 0))
        decisions_b = int(getattr(ag_b, "stats_decisions", 0))
        searched_a = int(getattr(ag_a, "stats_searched_decisions", 0))
        searched_b = int(getattr(ag_b, "stats_searched_decisions", 0))
        cache_hits_a = int(getattr(ag_a, "stats_cache_hits", 0))
        cache_hits_b = int(getattr(ag_b, "stats_cache_hits", 0))
        forced_a = int(getattr(ag_a, "stats_forced_moves", 0))
        forced_b = int(getattr(ag_b, "stats_forced_moves", 0))
        call_wall_a = float(getattr(ag_a, "stats_total_call_wall_s", 0.0))
        call_wall_b = float(getattr(ag_b, "stats_total_call_wall_s", 0.0))
        wall_a_s = float(telem.get("wall_s_a") or getattr(ag_a, "stats_wall_s", 0.0))
        wall_b_s = float(telem.get("wall_s_b") or getattr(ag_b, "stats_wall_s", 0.0))
        ms_dec_a = (1000.0 * call_wall_a / float(decisions_a)) if decisions_a > 0 else None
        ms_dec_b = (1000.0 * call_wall_b / float(decisions_b)) if decisions_b > 0 else None
        dec_ratio = (
            (ms_dec_a / ms_dec_b)
            if (ms_dec_a is not None and ms_dec_b is not None and ms_dec_b > 0.0)
            else None
        )
        ms_srch_a = (1000.0 * wall_a_s / float(searched_a)) if searched_a > 0 else None
        ms_srch_b = (1000.0 * wall_b_s / float(searched_b)) if searched_b > 0 else None
        srch_ratio = (
            (ms_srch_a / ms_srch_b)
            if (ms_srch_a is not None and ms_srch_b is not None and ms_srch_b > 0.0)
            else None
        )
        telem.update({
            "decisions_a": decisions_a,
            "decisions_b": decisions_b,
            "searched_decisions_a": searched_a,
            "searched_decisions_b": searched_b,
            "cache_hits_a": cache_hits_a,
            "cache_hits_b": cache_hits_b,
            "forced_moves_a": forced_a,
            "forced_moves_b": forced_b,
            "total_call_wall_s_a": call_wall_a,
            "total_call_wall_s_b": call_wall_b,
            "ms_per_decision_a": ms_dec_a,
            "ms_per_decision_b": ms_dec_b,
            "per_decision_wall_ratio_a_over_b": dec_ratio,
            "ms_per_searched_move_a": ms_srch_a,
            "ms_per_searched_move_b": ms_srch_b,
            "per_searched_move_wall_ratio_a_over_b": srch_ratio,
        })
        wins_eq = float(raw_res["wins_a"]) + 0.5 * float(raw_res["draws"])
        lcb_w = wilson_one_sided_lcb(wins_eq, int(raw_res["games"]))
        p_stats = paired_stats_full([float(x) for x in raw_res.get("opening_scores_a", [])])
        rec = {
            "cand": cand_lbl,
            "ref": ref_lbl,
            "m_cand": int(m_c),
            "m_ref": int(m_r),
            "max_considered_cand": int(k_c),
            "max_considered_ref": int(k_r),
            "opening_seed": int(opening_seed),
            "opening_keys": [f"{int(opening_seed)}:{idx}" for idx in range(len(ops))],
            "ops_digest": ops_digest,
            "wilson_lcb95": lcb_w,
            **p_stats,
            **raw_res,
            **telem,
        }
        self.results[mkey] = rec
        self.played_cache[ck] = mkey
        pl = p_stats["paired_lcb95_conservative"] if len(ops) >= 2 else None
        pl_s = f"{pl * 100:5.1f}%" if pl is not None else "  N/A "
        wr_s = f"{telem['wall_ratio_a_over_b']:.2f}x" if telem.get("wall_ratio_a_over_b") is not None else "N/A"
        print(
            f"{self.log_prefix} {mkey:32s}: {raw_res['score_a'] * 100:5.1f}% "
            f"(pLCB95={pl_s}, wLCB95={lcb_w * 100:5.1f}%, wall_a/b={wr_s}, "
            f"W{raw_res['wins_a']}-D{raw_res['draws']}-L{raw_res['losses_a']}, Elo {raw_res['elo_diff']:+.1f})",
            flush=True,
        )
        return mkey, rec, False


def _parse_milestone_evals(player_name: str) -> int | None:
    m = re.match(r"^e([0-9]+)(?:_.*)?$", str(player_name))
    return int(m.group(1)) if m else None


def fit_bradley_terry_elo(
    matches: list[dict],
    *,
    anchor_player: str | None = None,
    anchor_elo: float = 1000.0,
    prior_games: float = 0.2,
    n_iters: int = 100,
) -> dict[str, dict]:
    """Fit global Bradley-Terry Elo ratings with Newman virtual-anchor regularization and Fisher SE."""
    pg = float(prior_games)
    if pg <= 0.0:
        raise ValueError(f"prior_games must be > 0 for finite regularized Bradley-Terry ratings, got {prior_games}")

    players: list[str] = []
    idx_of: dict[str, int] = {}
    valid_rows: list[tuple[int, int, float, float, float, float]] = []

    def _ensure(name: str) -> int:
        if name not in idx_of:
            idx_of[name] = len(players)
            players.append(name)
        return idx_of[name]

    for row in matches:
        pa = str(row.get("player_a", ""))
        pb = str(row.get("player_b", ""))
        if not pa or not pb or pa == pb:
            continue
        wa = float(row.get("wins_a", 0.0))
        dr = float(row.get("draws", 0.0))
        la = float(row.get("losses_a", 0.0))
        tot = wa + dr + la
        if tot <= 0.0:
            continue
        ia = _ensure(pa)
        ib = _ensure(pb)
        valid_rows.append((ia, ib, wa, dr, la, tot))

    k = len(players)
    if k == 0:
        return {}
    if anchor_player is not None and anchor_player in idx_of:
        anc_idx = idx_of[anchor_player]
    else:
        anc_idx = min(
            range(k),
            key=lambda i: (_parse_milestone_evals(players[i]) is None, _parse_milestone_evals(players[i]) or 0, i),
        )
    if k == 1:
        return {
            players[0]: {
                "elo": float(anchor_elo),
                "elo_se": 0.0,
                "games": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "component": 0,
                "connected_to_anchor": True,
            }
        }

    dim = k + 1
    s_aug = np.zeros((dim, dim), dtype=np.float64)
    n_aug = np.zeros((dim, dim), dtype=np.float64)
    raw_wins = np.zeros(k, dtype=np.float64)
    raw_draws = np.zeros(k, dtype=np.float64)
    raw_losses = np.zeros(k, dtype=np.float64)
    raw_games = np.zeros(k, dtype=np.float64)

    for ia, ib, wa, dr, la, tot in valid_rows:
        sa = wa + 0.5 * dr
        sb = la + 0.5 * dr
        s_aug[ia, ib] += sa
        s_aug[ib, ia] += sb
        n_aug[ia, ib] += tot
        n_aug[ib, ia] += tot
        raw_wins[ia] += wa
        raw_draws[ia] += dr
        raw_losses[ia] += la
        raw_games[ia] += tot
        raw_wins[ib] += la
        raw_draws[ib] += dr
        raw_losses[ib] += wa
        raw_games[ib] += tot

    # Connected components on the real match graph (without virtual anchor)
    comp_of = [-1] * k
    comp_id = 0
    for start in range(k):
        if comp_of[start] != -1:
            continue
        stack = [start]
        comp_of[start] = comp_id
        while stack:
            u = stack.pop()
            for v in range(k):
                if comp_of[v] == -1 and n_aug[u, v] > 0.0:
                    comp_of[v] = comp_id
                    stack.append(v)
        comp_id += 1
    anc_comp = comp_of[anc_idx]

    # Newman virtual-anchor opponent guarantees strong connectivity & dominance monotonicity
    s_aug[:k, k] = 0.5 * pg
    s_aug[k, :k] = 0.5 * pg
    n_aug[:k, k] = pg
    n_aug[k, :k] = pg

    iu_0, iu_1 = np.triu_indices(dim, 1)
    edge_mask = n_aug[iu_0, iu_1] > 0.0
    eu_0 = iu_0[edge_mask]
    eu_1 = iu_1[edge_mask]
    su_ab = s_aug[eu_0, eu_1]
    su_ba = s_aug[eu_1, eu_0]
    free = [i for i in range(dim) if i != anc_idx]
    theta = np.zeros(dim, dtype=np.float64)

    def _eval_obj(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        diff_raw = th[:, None] - th[None, :]
        d_edge = diff_raw[eu_0, eu_1]
        ll = float(np.sum(-su_ab * np.logaddexp(0.0, -d_edge) - su_ba * np.logaddexp(0.0, d_edge)))
        diff = np.clip(diff_raw, -40.0, 40.0)
        p = np.where(diff >= 0.0, 1.0 / (1.0 + np.exp(-diff)), np.exp(diff) / (1.0 + np.exp(diff)))
        grad = np.sum(s_aug - n_aug * p, axis=1)
        w = n_aug * p * (1.0 - p)
        np.fill_diagonal(w, 0.0)
        hess = np.diag(np.sum(w, axis=1)) - w
        return ll, grad, hess

    for _ in range(max(40, int(n_iters))):
        ll, grad, hess = _eval_obj(theta)
        gf = grad[free]
        if gf.size == 0 or float(np.max(np.abs(gf))) < 1e-10:
            break
        hf = hess[np.ix_(free, free)]
        hf[np.diag_indices_from(hf)] += 1e-12
        step = np.linalg.solve(hf, gf)
        max_step = float(np.max(np.abs(step)))
        if max_step > 10.0:
            step = step * (10.0 / max_step)
        alpha = 1.0
        accepted = False
        while alpha >= 1e-7:
            th_new = theta.copy()
            th_new[free] += alpha * step
            ll_new, _, _ = _eval_obj(th_new)
            if ll_new >= ll - 1e-12:
                theta = th_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(alpha * np.max(np.abs(step))) < 1e-11:
            break

    _, _, hess = _eval_obj(theta)
    hf = hess[np.ix_(free, free)]
    hf[np.diag_indices_from(hf)] += 1e-12
    cov = np.linalg.inv(hf)
    free_pos = {node_i: f_i for f_i, node_i in enumerate(free)}
    elo_scale = 400.0 / math.log(10.0)

    out: dict[str, dict] = {}
    for i, name in enumerate(players):
        elo = float(anchor_elo) + elo_scale * float(theta[i] - theta[anc_idx])
        elo_se = 0.0 if i == anc_idx else elo_scale * math.sqrt(max(0.0, float(cov[free_pos[i], free_pos[i]])))
        out[name] = {
            "elo": round(elo, 2),
            "elo_se": round(elo_se, 2),
            "games": int(round(raw_games[i])),
            "wins": int(round(raw_wins[i])),
            "draws": int(round(raw_draws[i])),
            "losses": int(round(raw_losses[i])),
            "component": int(comp_of[i]),
            "connected_to_anchor": bool(comp_of[i] == anc_comp),
        }
    return out


def _pick_resolved_anchor(players: set[str], preferred: str | None) -> str | None:
    if not players:
        return None
    if preferred is not None and preferred in players:
        return preferred
    raw_cands = [p for p in players if _parse_milestone_evals(p) is not None and not p.endswith("_swa")]
    if raw_cands:
        return min(raw_cands, key=lambda p: (_parse_milestone_evals(p) or 0, p))
    return min(players, key=lambda p: (_parse_milestone_evals(p) is None, _parse_milestone_evals(p) or 0, p))


def _load_ladder_json_strict(ladder_fp: Path) -> dict:
    try:
        data = json.loads(ladder_fp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt ladder JSON at {ladder_fp}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ladder JSON root type in {ladder_fp}: {type(data).__name__}")
    if "matches" not in data or not isinstance(data["matches"], list):
        raise ValueError(f"Invalid ladder JSON schema in {ladder_fp}: missing top-level 'matches' list")
    if "archived_matches" in data and not isinstance(data["archived_matches"], list):
        raise ValueError(f"Invalid ladder JSON schema in {ladder_fp}: 'archived_matches' must be a list")
    return data


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a checkpoint file on disk."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_reusable_suite_match(
    row: dict,
    *,
    suite_id: str,
    allowed_player_fn: Callable[[str], bool] | None,
    current_player_shas: dict[str, str] | None,
    is_archived_row: bool,
    prev_active_suite_id: str | None = None,
) -> bool:
    """Verify suite, eligibility, and checkpoint SHA-256 compatibility before reusing a stored match."""
    if not isinstance(row, dict) or row.get("suite_id") != suite_id:
        return False
    pa = str(row.get("player_a", ""))
    pb = str(row.get("player_b", ""))
    if not pa or not pb:
        return False
    if allowed_player_fn is not None and not (allowed_player_fn(pa) and allowed_player_fn(pb)):
        return False
    shas = current_player_shas or {}
    cur_a = shas.get(pa)
    cur_b = shas.get(pb)
    rec_a = row.get("sha_a")
    rec_b = row.get("sha_b")
    if cur_a is not None and rec_a is not None and str(cur_a) != str(rec_a):
        return False
    if cur_b is not None and rec_b is not None and str(cur_b) != str(rec_b):
        return False
    require_both_shas = is_archived_row and (
        row.get("archived_reason") in ("unrecorded_player", "weight_sha_mismatch")
        or (not row.get("archived_reason") and prev_active_suite_id is not None and prev_active_suite_id == suite_id)
    )
    if require_both_shas:
        if not (rec_a and rec_b and cur_a is not None and cur_b is not None and str(cur_a) == str(rec_a) and str(cur_b) == str(rec_b)):
            return False
    return True


def _recompute_row_hoeffding_lcb95(rec: dict, alpha: float = 0.05) -> None:
    """Recompute finite-sample one-sided Hoeffding LCB on W/D/L counts and nested by_rule dicts."""
    wa = float(rec.get("wins_a", 0.0))
    dr = float(rec.get("draws", 0.0))
    la = float(rec.get("losses_a", 0.0))
    tot = wa + dr + la
    n_pairs = 0
    if "pairs" in rec and rec["pairs"] is not None:
        n_pairs = int(rec["pairs"])
    elif isinstance(rec.get("opening_scores_a"), list) and len(rec["opening_scores_a"]) > 0:
        n_pairs = len(rec["opening_scores_a"])
    elif tot > 0.0:
        n_pairs = int(round(tot / 2.0))
    if tot > 0.0 and n_pairs > 0:
        mean_sc = (wa + 0.5 * dr) / tot
        rad = math.sqrt(-math.log(float(alpha)) / (2.0 * float(n_pairs)))
        rec["paired_lcb95_conservative"] = float(max(0.0, min(1.0, mean_sc - rad)))
    if isinstance(rec.get("by_rule"), dict):
        new_br: dict[str, dict] = {}
        for rn, br in rec["by_rule"].items():
            if isinstance(br, dict):
                br_c = dict(br)
                _recompute_row_hoeffding_lcb95(br_c, alpha=alpha)
                new_br[rn] = br_c
            else:
                new_br[rn] = br
        rec["by_rule"] = new_br


def _recover_legacy_suite_anchors_from_reports(ladder_fp: Path, suite_id: str) -> tuple[str | None, dict[str, str]]:
    """Recover recorded global & per-rule anchors for `suite_id` from same-save_tag eval reports only."""
    save_dir = ladder_fp.parent
    if not save_dir.is_dir():
        return None, {}
    save_tag = ladder_fp.stem[len("ladder_"):] if (ladder_fp.name.startswith("ladder_") and ladder_fp.suffix == ".json") else ""
    if not save_tag:
        return None, {}
    cands: list[tuple[int, str, str, dict[str, str]]] = []
    for fp in sorted(save_dir.glob(f"eval_{save_tag}_*.json")):
        if fp.name == f"eval_{save_tag}_m0.json":
            continue
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        if doc.get("milestone") is not None and int(doc["milestone"]) == 0:
            continue
        ckpts = doc.get("ckpts")
        if isinstance(ckpts, dict) and isinstance(ckpts.get("cand_raw"), dict):
            ckpt_name = Path(str(ckpts["cand_raw"].get("ckpt", ""))).name
            if ckpt_name and save_tag not in ckpt_name:
                continue
        lad = doc.get("ladder")
        if not isinstance(lad, dict) or lad.get("suite_id") != suite_id:
            continue
        anc = lad.get("anchor_player") if isinstance(lad.get("anchor_player"), str) else None
        if not anc:
            continue
        r_ancs = {
            str(rn): str(bo["anchor_player"])
            for rn, bo in (lad.get("by_rule") or {}).items()
            if isinstance(bo, dict) and isinstance(bo.get("anchor_player"), str)
        }
        eff_m = int(doc.get("eff_milestone", doc.get("milestone", 0)) or 0)
        cands.append((eff_m, fp.name, anc, r_ancs))
    if not cands:
        return None, {}
    cands.sort(key=lambda x: (x[0], x[1]))
    _, _, best_anc, best_r_ancs = cands[0]
    return best_anc, best_r_ancs


def update_milestone_ladder_file(
    ladder_fp: Path,
    new_matches: list[dict],
    *,
    anchor_player: str | None = None,
    anchor_elo: float = 1000.0,
    suite_id: str | None = None,
    by_rule_names: tuple[str, ...] = (),
    allowed_player_fn: Callable[[str], bool] | None = None,
    ephemeral_players: set[str] | None = None,
    current_player_shas: dict[str, str] | None = None,
    persist: bool = True,
) -> dict:
    """Thread/process-safe transactional merge into `ladder_fp`, refit global + per-rule BT Elos, and save atomically."""
    ladder_fp.parent.mkdir(parents=True, exist_ok=True)
    lock_fp = ladder_fp.with_suffix(ladder_fp.suffix + ".lock")
    with lock_fp.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX if persist else fcntl.LOCK_SH)
        try:
            old_data: dict = {}
            old_active_raw: list[dict] = []
            old_archived_raw: list[dict] = []
            if ladder_fp.exists():
                old_data = _load_ladder_json_strict(ladder_fp)
                old_active_raw = list(old_data.get("matches", []))
                old_archived_raw = list(old_data.get("archived_matches", []))
            old_matches_all = old_active_raw + old_archived_raw

            has_existing_suites = bool(
                old_data.get("suite_id") is not None
                or old_archived_raw
                or any(isinstance(r, dict) and r.get("suite_id") is not None for r in old_matches_all)
            )
            if has_existing_suites and suite_id is None:
                raise ValueError(f"Ladder {ladder_fp} uses suite_id isolation; explicit suite_id is required")

            suite_anchors: dict[str, str] = {
                str(k): str(v)
                for k, v in (old_data.get("suite_anchors") or {}).items()
                if isinstance(k, str) and isinstance(v, str)
            }
            if isinstance(old_data.get("suite_id"), str) and isinstance(old_data.get("anchor_player"), str):
                suite_anchors.setdefault(old_data["suite_id"], old_data["anchor_player"])

            suite_rule_anchors: dict[str, dict[str, str]] = {
                str(k): {str(rk): str(rv) for rk, rv in v.items() if isinstance(rk, str) and isinstance(rv, str)}
                for k, v in (old_data.get("suite_rule_anchors") or {}).items()
                if isinstance(k, str) and isinstance(v, dict)
            }
            if isinstance(old_data.get("suite_id"), str) and isinstance(old_data.get("by_rule"), dict):
                br_anc_map = suite_rule_anchors.setdefault(old_data["suite_id"], {})
                for rn, br_obj in old_data["by_rule"].items():
                    if isinstance(br_obj, dict) and isinstance(br_obj.get("anchor_player"), str):
                        br_anc_map.setdefault(str(rn), str(br_obj["anchor_player"]))

            was_in_legacy_archive = bool(
                suite_id is not None
                and suite_id not in suite_anchors
                and any(isinstance(r, dict) and r.get("suite_id") == suite_id for r in old_archived_raw)
            )
            legacy_archived_players: set[str] = set()
            legacy_archived_rule_players: dict[str, set[str]] = {}
            if was_in_legacy_archive and suite_id is not None:
                for r in old_archived_raw:
                    if isinstance(r, dict) and is_reusable_suite_match(
                        r,
                        suite_id=suite_id,
                        allowed_player_fn=allowed_player_fn,
                        current_player_shas=current_player_shas,
                        is_archived_row=True,
                        prev_active_suite_id=old_data.get("suite_id"),
                    ):
                        pa_r = str(r.get("player_a", ""))
                        pb_r = str(r.get("player_b", ""))
                        if pa_r:
                            legacy_archived_players.add(pa_r)
                        if pb_r:
                            legacy_archived_players.add(pb_r)
                        br_r = r.get("by_rule") or {}
                        if isinstance(br_r, dict):
                            for rn_r, bo_r in br_r.items():
                                if isinstance(bo_r, dict):
                                    s_rp = legacy_archived_rule_players.setdefault(str(rn_r), set())
                                    if pa_r:
                                        s_rp.add(pa_r)
                                    if pb_r:
                                        s_rp.add(pb_r)
                rec_anc, rec_r_ancs = _recover_legacy_suite_anchors_from_reports(ladder_fp, suite_id)
                if rec_anc:
                    suite_anchors[suite_id] = rec_anc
                if rec_r_ancs:
                    suite_rule_anchors.setdefault(suite_id, {}).update(rec_r_ancs)

            shas = current_player_shas or {}
            active_merged: dict[str, dict] = {}
            active_order: list[str] = []
            archived_merged: dict[tuple[str | None, str, str, str], dict] = {}
            archived_order: list[tuple[str | None, str, str, str]] = []

            def _record_key(row: dict) -> str:
                return str(
                    row.get("match_id")
                    or f"{row.get('player_a')}__vs__{row.get('player_b')}__m{row.get('budget', 0)}"
                )

            def _player_ok(pname: str, *, is_new: bool) -> bool:
                if is_new and ephemeral_players is not None and pname in ephemeral_players:
                    return True
                return (allowed_player_fn is None) or allowed_player_fn(pname)

            def _ingest(row: dict, *, is_new: bool, was_archived: bool = False) -> None:
                rec = dict(row)
                mid = _record_key(rec)
                rec["match_id"] = mid
                if is_new and suite_id is not None and "suite_id" not in rec:
                    rec["suite_id"] = suite_id
                pa = str(rec.get("player_a", ""))
                pb = str(rec.get("player_b", ""))
                if is_new and shas:
                    if not rec.get("sha_a") and pa in shas:
                        rec["sha_a"] = shas[pa]
                    if not rec.get("sha_b") and pb in shas:
                        rec["sha_b"] = shas[pb]
                _recompute_row_hoeffding_lcb95(rec)
                row_suite = rec.get("suite_id")
                suite_ok = (suite_id is None) or (row_suite == suite_id)
                players_ok = _player_ok(pa, is_new=is_new) and _player_ok(pb, is_new=is_new)

                sha_ok = True
                if not is_new:
                    cur_a, cur_b = shas.get(pa), shas.get(pb)
                    rec_a, rec_b = rec.get("sha_a"), rec.get("sha_b")
                    if not players_ok:
                        sha_ok = False
                        rec["archived_reason"] = "unrecorded_player"
                    elif (cur_a is not None and rec_a is not None and str(cur_a) != str(rec_a)) or (
                        cur_b is not None and rec_b is not None and str(cur_b) != str(rec_b)
                    ):
                        sha_ok = False
                        rec["archived_reason"] = "weight_sha_mismatch"
                    elif was_archived and (
                        rec.get("archived_reason") in ("unrecorded_player", "weight_sha_mismatch")
                        or (not rec.get("archived_reason") and suite_id is not None and old_data.get("suite_id") == suite_id)
                    ):
                        if rec_a and rec_b and cur_a is not None and cur_b is not None and str(cur_a) == str(rec_a) and str(cur_b) == str(rec_b):
                            sha_ok = True
                            rec.pop("archived_reason", None)
                        else:
                            sha_ok = False
                    elif suite_ok:
                        rec.pop("archived_reason", None)
                else:
                    rec.pop("archived_reason", None)

                if suite_ok and players_ok and sha_ok:
                    if mid not in active_merged:
                        active_order.append(mid)
                    active_merged[mid] = rec
                else:
                    akey = (
                        str(row_suite) if row_suite is not None else None,
                        mid,
                        str(rec.get("sha_a", "")),
                        str(rec.get("sha_b", "")),
                    )
                    if akey not in archived_merged:
                        archived_order.append(akey)
                    archived_merged[akey] = rec

            for r in old_active_raw:
                _ingest(r, is_new=False, was_archived=False)
            for r in old_archived_raw:
                _ingest(r, is_new=False, was_archived=True)
            for r in new_matches:
                _ingest(r, is_new=True, was_archived=False)

            all_matches = [active_merged[mid] for mid in active_order]
            archived_matches = [archived_merged[ak] for ak in archived_order]

            present_players = {
                p
                for r in all_matches
                for p in (str(r.get("player_a", "")), str(r.get("player_b", "")))
                if p
            }
            saved_anchor = suite_anchors.get(suite_id) if suite_id is not None else old_data.get("anchor_player")
            if saved_anchor in present_players:
                preferred_anchor = saved_anchor
            elif was_in_legacy_archive:
                arch_cands = legacy_archived_players & present_players
                preferred_anchor = _pick_resolved_anchor(arch_cands, None) if arch_cands else None
                if not suite_anchors.get(suite_id or "") and present_players:
                    msg_anc = preferred_anchor or _pick_resolved_anchor(present_players, None)
                    print(
                        f"[ladder:notice] Legacy suite {suite_id} restored without saved report; using archive-consistent anchor {msg_anc}",
                        flush=True,
                    )
            else:
                preferred_anchor = anchor_player
            resolved_anchor = _pick_resolved_anchor(present_players, preferred_anchor)

            ratings = fit_bradley_terry_elo(all_matches, anchor_player=resolved_anchor, anchor_elo=anchor_elo)
            actual_anchor = next((p for p, inf in ratings.items() if inf.get("elo_se") == 0.0), resolved_anchor)
            if suite_id is not None and actual_anchor is not None:
                suite_anchors[suite_id] = actual_anchor
            n_components = len({int(inf.get("component", 0)) for inf in ratings.values()}) if ratings else 0

            raw_chain = sorted(
                (p for p in ratings if _parse_milestone_evals(p) is not None and not p.endswith("_swa")),
                key=lambda p: (_parse_milestone_evals(p) or 0, 1 if "_final" in p else 0, p),
            )
            delta_chain: dict[str, float | None] = {}
            for idx, pname in enumerate(raw_chain):
                if idx == 0:
                    delta_chain[pname] = 0.0 if ratings[pname].get("connected_to_anchor", True) else None
                else:
                    prev_p = raw_chain[idx - 1]
                    if ratings[pname].get("component") != ratings[prev_p].get("component"):
                        delta_chain[pname] = None
                    else:
                        delta_chain[pname] = round(float(ratings[pname]["elo"]) - float(ratings[prev_p]["elo"]), 2)

            leaderboard = []
            for pname, info in sorted(
                ratings.items(),
                key=lambda kv: (
                    _parse_milestone_evals(kv[0]) is None,
                    _parse_milestone_evals(kv[0]) or 0,
                    1 if "_final" in kv[0] else 0,
                    1 if kv[0].endswith("_swa") else 0,
                    -float(kv[1]["elo"]),
                ),
            ):
                leaderboard.append(
                    {
                        "player": pname,
                        "milestone_evals": _parse_milestone_evals(pname),
                        "is_swa": pname.endswith("_swa"),
                        "delta_vs_prev": delta_chain.get(pname),
                        **info,
                    }
                )

            payload: dict = {
                "suite_id": suite_id,
                "anchor_player": actual_anchor,
                "anchor_elo": float(anchor_elo),
                "n_components": int(n_components),
                "ratings": ratings,
                "leaderboard": leaderboard,
                "matches": all_matches,
            }
            if suite_anchors:
                payload["suite_anchors"] = suite_anchors
            if archived_matches:
                payload["archived_matches"] = archived_matches

            if by_rule_names:
                by_rule_out: dict[str, dict] = {}
                for rn in by_rule_names:
                    rmatches = []
                    for mrec in all_matches:
                        br = (mrec.get("by_rule") or {}).get(rn)
                        if br:
                            rmatches.append(
                                {
                                    "player_a": mrec["player_a"],
                                    "player_b": mrec["player_b"],
                                    "wins_a": float(br["wins_a"]),
                                    "draws": float(br.get("draws", 0.0)),
                                    "losses_a": float(br["losses_a"]),
                                }
                            )
                    if rmatches:
                        r_present = {
                            p
                            for r in rmatches
                            for p in (str(r.get("player_a", "")), str(r.get("player_b", "")))
                            if p
                        }
                        r_saved = suite_rule_anchors.get(suite_id, {}).get(rn) if suite_id is not None else None
                        if r_saved in r_present:
                            r_pref = r_saved
                        elif was_in_legacy_archive:
                            r_arch_cands = legacy_archived_rule_players.get(rn, set()) & r_present
                            r_pref = _pick_resolved_anchor(r_arch_cands, actual_anchor if actual_anchor in r_arch_cands else None) if r_arch_cands else actual_anchor
                        else:
                            r_pref = actual_anchor
                        r_anc = _pick_resolved_anchor(r_present, r_pref)
                        rratings = fit_bradley_terry_elo(rmatches, anchor_player=r_anc, anchor_elo=anchor_elo)
                        r_actual_anc = next((p for p, inf in rratings.items() if inf.get("elo_se") == 0.0), r_anc)
                        if suite_id is not None and r_actual_anc is not None:
                            suite_rule_anchors.setdefault(suite_id, {})[rn] = r_actual_anc
                        r_n_comp = len({int(inf.get("component", 0)) for inf in rratings.values()}) if rratings else 0
                        by_rule_out[rn] = {
                            "anchor_player": r_actual_anc,
                            "n_components": int(r_n_comp),
                            "ratings": rratings,
                        }
                if by_rule_out:
                    payload["by_rule"] = by_rule_out
            if suite_rule_anchors:
                payload["suite_rule_anchors"] = suite_rule_anchors

            if persist:
                save_json_atomic(ladder_fp, payload)
            return payload
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
