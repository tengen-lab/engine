"""Unified 2D relative-attention board Transformer (fixed-depth & weight-tied implicit equilibrium)
with dual free-energy readout head supporting both placement and movement games.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from minimax_flow.muon import mark_adamw
from minimax_flow.backbone_v2 import (
    AutoGatedUnifiedMixer2D,
    AutoGatedUnifiedMixer2Dv2,
    ContinuousEdgeMLPPosEmb,
    ContinuousEdgePosEmb,
    CoordLinearPosEmb,
    DepthwiseSeparableStem2D,
    EdgeDistancePosEmb,
    GlobalPoolToCLS,
    NestedOuterBlock,
    RMSNorm,
    RowColPosEmb,
    SwiGLU,
    ZeroPosEmb,
    _InnerAttnBlock,
    _Slot2MixerBlock,
)
from minimax_flow.games import Game
from minimax_flow.muon import mark_adamw, mark_muon_trunk
from minimax_flow.self_cond import (
    ContinuousLowRankExperts,
    ManualBucketResidualHead,
    SelfCondAdaMod,
    compute_manual_phase_bucket,
)


def _build_rel_pos_index(rows: int, cols: int) -> tuple[torch.Tensor, int]:
    """Precompute (N+1, N+1) integer index tensor for 2D relative attention bias (+ [CLS] token at 0)."""
    n = rows * cols
    num_cell_buckets = (2 * rows - 1) * (2 * cols - 1)
    # Special buckets for CLS:
    cls_to_cls = num_cell_buckets
    cls_to_cell = num_cell_buckets + 1
    cell_to_cls = num_cell_buckets + 2
    total_buckets = num_cell_buckets + 3

    idx = torch.zeros((n + 1, n + 1), dtype=torch.long)
    idx[0, 0] = cls_to_cls
    idx[0, 1:] = cls_to_cell
    idx[1:, 0] = cell_to_cls

    coords = [(i // cols, i % cols) for i in range(n)]
    stride = 2 * cols - 1
    for i, (ri, ci) in enumerate(coords):
        for j, (rj, cj) in enumerate(coords):
            dr = (ri - rj) + (rows - 1)
            dc = (ci - cj) + (cols - 1)
            idx[i + 1, j + 1] = dr * stride + dc
    return idx, total_buckets


class RelPosAttention2D(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_rel_buckets: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Embedding(num_rel_buckets, n_heads)
        nn.init.zeros_(self.rel_bias.weight)

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = self.rel_bias(rel_idx).permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)  # (1, H, L, L)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.proj(out)


class TransformerBlock2D(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_rel_buckets: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RelPosAttention2D(d_model, n_heads, num_rel_buckets)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rel_idx)
        x = x + self.ffn(self.norm2(x))
        return x


class HybridBlock2D(nn.Module):
    """Zero-heuristic modern 2D hybrid block: RMSNorm + RelPos-SDPA + gated 3x3 depthwise-separable Conv + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_rel_buckets: int,
        rows: int,
        cols: int,
        ffn_mult: int = 2,
        *,
        cond_mode: str = "none",
        n_experts: int = 4,
        lora_rank: int = 8,
        cond_norm: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.cond_mode = str(cond_mode)
        self.cond_norm = bool(cond_norm)
        if self.cond_mode not in ("none", "manual_8bucket", "sc_ada", "sc_clora"):
            raise ValueError(f"Unsupported cond_mode: {cond_mode!r}")
        self.norm1 = RMSNorm(d_model)
        self.attn = RelPosAttention2D(d_model, n_heads, num_rel_buckets)
        self.norm_conv = RMSNorm(d_model)
        self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.pw_conv = nn.Linear(d_model, d_model, bias=False)
        self.conv_gate = nn.Parameter(torch.zeros(1, 1, d_model))
        self.norm2 = RMSNorm(d_model)
        inner = max(d_model, ((int(d_model * ffn_mult * 2) // 3) + 7) // 8 * 8)
        self.ffn = SwiGLU(d_model, inner)
        if self.cond_mode != "none":
            self.cond_mod = SelfCondAdaMod(d_model, normalize_input=self.cond_norm)
            mark_adamw(self.cond_mod)
        if self.cond_mode == "sc_clora":
            self.expert_router = nn.Linear(d_model, int(n_experts))
            mark_adamw(self.expert_router)
            nn.init.zeros_(self.expert_router.weight)
            nn.init.zeros_(self.expert_router.bias)
            self.ffn_experts = ContinuousLowRankExperts(d_model, d_model, n_experts=n_experts, rank=lora_rank)
            mark_adamw(self.ffn_experts)

    def forward(
        self,
        x: torch.Tensor,
        rel_idx: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
        route_out: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.cond_mode == "none":
            x = x + self.attn(self.norm1(x), rel_idx)
            cls_tok = x[:, :1]
            cells_in = self.norm_conv(x[:, 1:])
            b = cells_in.shape[0]
            c_2d = cells_in.transpose(1, 2).reshape(b, -1, self.rows, self.cols)
            c_local = self.pw_conv(self.dw_conv(c_2d).flatten(2).transpose(1, 2))
            cells_out = x[:, 1:] + self.conv_gate * c_local
            x = torch.cat([cls_tok, cells_out], dim=1)
            x = x + self.ffn(self.norm2(x))
            return x

        c = cond_vec if cond_vec is not None else x[:, 0]
        ga, ba, aa, gc, bc, ac, gf, bf, af = self.cond_mod(c)
        x = x + (1.0 + aa) * self.attn(self.norm1(x) * (1.0 + ga) + ba, rel_idx)
        cls_tok = x[:, :1]
        cells_in = self.norm_conv(x[:, 1:]) * (1.0 + gc) + bc
        b = cells_in.shape[0]
        c_2d = cells_in.transpose(1, 2).reshape(b, -1, self.rows, self.cols)
        c_local = self.pw_conv(self.dw_conv(c_2d).flatten(2).transpose(1, 2))
        cells_out = x[:, 1:] + (self.conv_gate + ac) * c_local
        x = torch.cat([cls_tok, cells_out], dim=1)
        ffn_in = self.norm2(x) * (1.0 + gf) + bf
        ffn_out = self.ffn(ffn_in)
        if self.cond_mode == "sc_clora":
            w = torch.softmax(self.expert_router(c).float(), dim=-1)
            if route_out is not None:
                route_out.append(w)
            ffn_out = ffn_out + self.ffn_experts(ffn_in, w)
        x = x + (1.0 + af) * ffn_out
        return x


_V2_ARCH_PRESETS: dict[str, dict[str, object]] = {
    "u_dense": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "dense"},
    "u_flat": {"n_outer": 9, "d_outer": 96, "d_inner": 96, "n_heads": 3, "ffn_13": 256, "ffn_2": 256, "slot2": "dense", "flat": True},
    "u_dwconv": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "dense_dwconv"},
    "u_ray": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "ray"},
    "u_ray_lti": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "ray_lti"},
    "u_diff": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "diff"},
    "u_diff_bilin": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "diff_bilin"},
    "u_dense_dbilin": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "dense_diff_bilin"},
    "u_split": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "split_diff_ray"},
    "u_dw_ray": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "ray", "inner_v_dwconv": True},
    "u_ray2": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "ray2"},
    "u_dw_ray2": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "ray2", "inner_v_dwconv": True},
    "u_split_ray2": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "split_diff_ray2"},
    "u_split_loop": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "split_diff_ray"},
    "u_dw_ray_loop": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "ray", "inner_v_dwconv": True},
    "u_los": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "los_attn"},
    "u_dw_los": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "los_attn", "inner_v_dwconv": True},
    "u_dw_los_loop": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "los_attn", "inner_v_dwconv": True},
    "u_auto_gate": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "auto_gate"},
    "u_auto_gate_v2": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "auto_gate_v2"},
    "u_auto_gate_v2_fixdiff": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "auto_gate_v2_fixdiff"},
    "u_auto_gate_v23a": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "auto_gate_v2_3a"},
    "u_auto_gate_v23b": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "auto_gate_v2_3b"},
    "u_auto_gate_v23": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "auto_gate_v2_3"},
    "u_loop": {"n_outer": 3, "d_outer": 192, "d_inner": 96, "n_heads": 3, "ffn_13": 192, "ffn_2": 208, "slot2": "dense"},
    "h_dense": {"n_outer": 6, "d_outer": 128, "d_inner": 64, "n_heads": 4, "ffn_13": 160, "ffn_2": 160, "slot2": "dense"},
}


class BoardTransformer(nn.Module):
    """Generic 2D board Transformer with dual free-energy readout:
    - V(s) from [CLS]
    - A(s, a) = u(s, a) - tau * logsumexp(u(s, .) / tau) <= 0
    - Q(s, a) = V(s) + A(s, a)
    - pi(a | s) = exp(A(s, a) / tau)
    - sigma(s) calibrated uncertainty from [CLS]
    """

    def __init__(
        self,
        game: Game,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        depth: int = 4,
        weight_tied: bool = False,
        grad_steps: int = 2,
        ffn_mult: int = 2,
        enable_work_head: bool = False,
        detach_work_head: bool = True,
        arch: str = "transformer",
        value_bins: int = 0,
        pass_token_mode: str = "legacy",
        enable_aux_heads: bool = False,
        score_bins: int = 21,
        cond_mode: str = "none",
        cond_start_layer: int = 0,
        cond_norm: bool = False,
        n_experts: int = 4,
        lora_rank: int = 8,
        n_buckets: int = 8,
        pos_mode: str = "edge_dist",
        n_registers: int = 2,
        loop_mid_iters: int = 1,
        edge_dist_k: int = 5,
        use_grad_checkpoint: bool = False,
        use_cls_pool: bool = True,
        slot2_full_tokens: bool = False,
        d_outer_override: int | None = None,
        d_inner_override: int | None = None,
        n_heads_override: int | None = None,
        n_outer_override: int | None = None,
        ffn_hidden_override: int | None = None,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        graph_connectivity: int = 8,
        flat_zero_init: bool = False,
        use_flex_attn: bool = False,
        stem_mode: str = "none",
        gate_min_floor: float = 0.0,
        rule_cond_modes: int | None = None,
    ) -> None:
        super().__init__()
        self.rows = game.rows
        self.cols = game.cols
        self.n_cells = game.n_cells
        self.action_mode = game.action_mode
        self.arch = arch
        self.is_v2_arch = arch in _V2_ARCH_PRESETS
        if self.is_v2_arch:
            preset = _V2_ARCH_PRESETS[arch]
            d_model = int(d_outer_override) if d_outer_override is not None else int(preset["d_outer"])
            n_outer_eff = int(n_outer_override) if n_outer_override is not None else int(preset["n_outer"])
            depth = n_outer_eff if preset.get("flat") else (n_outer_eff * 3)
            n_heads = int(n_heads_override) if n_heads_override is not None else int(preset["n_heads"])
        self.d_model = d_model
        self.depth = depth
        self.weight_tied = weight_tied
        self.grad_steps = grad_steps
        self.detach_work_head = bool(detach_work_head)
        self.value_bins = int(value_bins)
        self.pass_token_mode = str(pass_token_mode)
        self.enable_aux_heads = bool(enable_aux_heads)
        self.score_bins = int(score_bins)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.cond_mode = str(cond_mode)
        self.cond_start_layer = int(cond_start_layer)
        self.cond_norm = bool(cond_norm)
        self.n_experts = int(n_experts)
        self.lora_rank = int(lora_rank)
        self.n_buckets = int(n_buckets)
        self.pos_mode = str(pos_mode)
        self.n_registers = int(n_registers)
        self.loop_mid_iters = int(loop_mid_iters)
        self.use_cls_pool = bool(use_cls_pool)
        self.slot2_full_tokens = bool(slot2_full_tokens)
        self.geom_mode = str(geom_mode)
        self.agg_mode = str(agg_mode)
        self.sum_scale = float(sum_scale)
        self.graph_connectivity = int(graph_connectivity)
        self.flat_zero_init = bool(flat_zero_init)
        self.use_flex_attn = bool(use_flex_attn)
        self.stem_mode = str(stem_mode)
        f_floor = float(gate_min_floor)
        if not (0.0 <= f_floor < (1.0 / 3.0)):
            raise ValueError(f"gate_min_floor must be in [0.0, 1/3), got {gate_min_floor!r}")
        self.gate_min_floor = f_floor
        if self.stem_mode not in ("none", "conv3x3"):
            raise ValueError(f"Unsupported stem_mode: {stem_mode!r}")
        if self.stem_mode != "none" and not self.is_v2_arch:
            raise ValueError(f"stem_mode={stem_mode!r} requires a v2 architecture, got {arch!r}")
        if self.geom_mode not in ("rope_2d", "none", "graph_decay"):
            raise ValueError(f"Unsupported geom_mode: {geom_mode!r}")
        if self.agg_mode not in ("softmax", "zero_sink", "fixed_sum", "sqrt_n_sum"):
            raise ValueError(f"Unsupported agg_mode: {agg_mode!r}")
        if self.sum_scale <= 0.0:
            raise ValueError(f"sum_scale must be positive, got {sum_scale!r}")
        if self.n_registers < 0:
            raise ValueError(f"n_registers must be >= 0, got {n_registers!r}")
        if self.cond_mode not in ("none", "manual_8bucket", "sc_ada", "sc_clora"):
            raise ValueError(f"Unsupported cond_mode: {cond_mode!r}")
        if self.cond_mode != "none":
            if self.cond_mode == "sc_ada" and self.arch in (
                "hybrid",
                "u_dense",
                "u_dwconv",
                "u_ray",
                "u_diff",
                "u_diff_bilin",
                "u_dense_dbilin",
                "u_split",
                "u_dw_ray",
                "u_ray2",
                "u_dw_ray2",
                "u_split_ray2",
                "u_split_loop",
                "u_dw_ray_loop",
                "u_los",
                "u_dw_los",
                "u_dw_los_loop",
                "u_auto_gate",
                "u_auto_gate_v2",
                "u_auto_gate_v2_fixdiff",
                "u_auto_gate_v23a",
                "u_auto_gate_v23b",
                "u_auto_gate_v23",
            ):
                pass
            elif self.arch != "hybrid":
                raise ValueError(f"cond_mode={self.cond_mode!r} requires arch='hybrid'")

        self._compiled_train_outer = None

        self.rule_cond_modes = int(getattr(game, "rule_cond_modes", 0)) if rule_cond_modes is None else int(rule_cond_modes)
        use_cls_pass = self.pass_token_mode == "cls" and self.action_mode == "place_pass"
        if self.rule_cond_modes > 1 and use_cls_pass:
            raise ValueError("rule_cond_modes and pass_cls_emb are mutually exclusive")
        n_tok_types = 6 if use_cls_pass else game.n_piece_types
        self.token_emb = nn.Embedding(n_tok_types, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pass_cls_emb = nn.Parameter(torch.zeros(1, 1, d_model)) if use_cls_pass else None
        if self.rule_cond_modes > 1:
            self.rule_cls_emb: nn.Embedding | None = nn.Embedding(self.rule_cond_modes, d_model)
            nn.init.zeros_(self.rule_cls_emb.weight)
            mark_adamw(self.rule_cls_emb)
        else:
            self.rule_cls_emb = None
        self.cell_stem: DepthwiseSeparableStem2D | None = None

        if self.is_v2_arch:
            preset = _V2_ARCH_PRESETS[arch]
            if self.loop_mid_iters < 1:
                raise ValueError(f"loop_mid_iters must be >= 1, got {loop_mid_iters!r}")
            if self.pos_mode == "edge_dist":
                self.pos_emb = EdgeDistancePosEmb(game.rows, game.cols, d_model, k_max=int(edge_dist_k))
            elif self.pos_mode == "coord_linear":
                self.pos_emb = CoordLinearPosEmb(game.rows, game.cols, d_model)
            elif self.pos_mode == "edge_cont":
                self.pos_emb = ContinuousEdgePosEmb(game.rows, game.cols, d_model)
            elif self.pos_mode == "edge_cont_mlp":
                self.pos_emb = ContinuousEdgeMLPPosEmb(game.rows, game.cols, d_model)
            elif self.pos_mode == "row_col":
                self.pos_emb = RowColPosEmb(game.rows, game.cols, d_model)
            elif self.pos_mode == "none":
                self.pos_emb = ZeroPosEmb(game.rows, game.cols, d_model)
            else:
                raise ValueError(f"Unsupported pos_mode: {pos_mode!r}")
            self.n_outer = int(n_outer_override) if n_outer_override is not None else int(preset["n_outer"])
            self.d_inner = int(d_inner_override) if d_inner_override is not None else int(preset["d_inner"])
            self.v2_n_heads = n_heads
            self.is_flat_v2 = bool(preset.get("flat", False))
            if self.n_outer <= 0 or d_model <= 0 or self.d_inner <= 0:
                raise ValueError(
                    f"v2 dims must be positive, got n_outer={self.n_outer}, d_outer={d_model}, d_inner={self.d_inner}"
                )
            if self.arch in ("u_loop", "u_split_loop", "u_dw_ray_loop", "u_dw_los_loop") and self.n_outer != 3:
                raise ValueError(f"{self.arch} requires n_outer==3, got {self.n_outer}")
            self.adaptive_loop_root_iters: int | None = None
            self.adaptive_loop_leaf_iters: int | None = None
            if self.arch in ("u_split_loop", "u_dw_ray_loop", "u_dw_los_loop"):
                self.loop_h0_proj = nn.Linear(d_model, d_model, bias=False)
                nn.init.zeros_(self.loop_h0_proj.weight)
                mark_adamw(self.loop_h0_proj)
            else:
                self.loop_h0_proj = None
            if self.is_flat_v2 and d_inner_override is not None and int(d_inner_override) != d_model:
                raise ValueError(
                    f"u_flat ignores d_inner_override != d_outer ({d_inner_override} vs {d_model})"
                )
            self.registers = nn.Parameter(torch.randn(1, self.n_registers, d_model) * 0.02) if self.n_registers > 0 else None
            ffn13 = int(ffn_hidden_override) if ffn_hidden_override is not None else int(preset["ffn_13"])
            ffn2 = int(ffn_hidden_override) if ffn_hidden_override is not None else int(preset["ffn_2"])
            if self.is_flat_v2:
                flat_blocks = []
                for li in range(self.n_outer):
                    if not self.slot2_full_tokens and (li % 3 == 1):
                        flat_blocks.append(
                            _Slot2MixerBlock(
                                d_model,
                                self.v2_n_heads,
                                game.rows,
                                game.cols,
                                slot2_kind="dense",
                                ffn_hidden=ffn13,
                                n_prefix=1,
                                n_registers=self.n_registers,
                                slot2_full_tokens=False,
                                geom_mode=self.geom_mode,
                                agg_mode=self.agg_mode,
                                sum_scale=self.sum_scale,
                                graph_connectivity=self.graph_connectivity,
                                use_flex_attn=self.use_flex_attn,
                                zero_init_residual=self.flat_zero_init,
                            )
                        )
                    else:
                        flat_blocks.append(
                            _InnerAttnBlock(
                                d_model,
                                self.v2_n_heads,
                                game.rows,
                                game.cols,
                                ffn13,
                                n_prefix=1,
                                n_suffix=self.n_registers,
                                geom_mode=self.geom_mode,
                                agg_mode=self.agg_mode,
                                sum_scale=self.sum_scale,
                                graph_connectivity=self.graph_connectivity,
                                use_flex_attn=self.use_flex_attn,
                                zero_init_residual=self.flat_zero_init,
                            )
                        )
                self.outer_blocks = nn.ModuleList(flat_blocks)
            else:
                self.outer_blocks = nn.ModuleList([
                    NestedOuterBlock(
                        d_model,
                        self.d_inner,
                        self.v2_n_heads,
                        game.rows,
                        game.cols,
                        slot2_kind=str(preset["slot2"]),
                        ffn_slot13=ffn13,
                        ffn_slot2=ffn2,
                        n_prefix=1,
                        n_registers=self.n_registers,
                        slot2_full_tokens=self.slot2_full_tokens,
                        geom_mode=self.geom_mode,
                        agg_mode=self.agg_mode,
                        sum_scale=self.sum_scale,
                        graph_connectivity=self.graph_connectivity,
                        use_flex_attn=self.use_flex_attn,
                        cond_mode=(self.cond_mode if (self.cond_mode == "sc_ada" and li >= self.cond_start_layer) else "none"),
                        cond_norm=self.cond_norm,
                        gate_min_floor=self.gate_min_floor,
                        inner_v_dwconv=bool(preset.get("inner_v_dwconv", False)),
                    )
                    for li in range(self.n_outer)
                ])
            mark_muon_trunk(self.outer_blocks)
            self.final_norm = RMSNorm(d_model)
            self.cls_pool = GlobalPoolToCLS(d_model) if self.use_cls_pool else None
            self.cell_stem = (
                DepthwiseSeparableStem2D(d_model, game.rows, game.cols)
                if self.stem_mode == "conv3x3"
                else None
            )
        else:
            rel_idx, num_buckets = _build_rel_pos_index(game.rows, game.cols)
            self.register_buffer("rel_idx", rel_idx, persistent=False)
            self.cell_pos_emb = nn.Parameter(torch.randn(1, game.n_cells, d_model) * 0.02)

            def _make_block(layer_idx: int = 0):
                if arch == "hybrid":
                    blk_cond = self.cond_mode if (self.cond_mode != "none" and layer_idx >= self.cond_start_layer) else "none"
                    return HybridBlock2D(
                        d_model, n_heads, num_buckets, game.rows, game.cols, ffn_mult=ffn_mult,
                        cond_mode=blk_cond, n_experts=self.n_experts, lora_rank=self.lora_rank,
                        cond_norm=self.cond_norm,
                    )
                if arch == "transformer":
                    return TransformerBlock2D(d_model, n_heads, num_buckets, ffn_mult=ffn_mult)
                raise ValueError(f"Unsupported BoardTransformer arch: {arch!r}")

            if weight_tied:
                self.shared_block = _make_block(0)
                mark_muon_trunk(self.shared_block)
                self.input_gate = nn.Parameter(torch.full((1, 1, d_model), 0.25))
            else:
                self.blocks = nn.ModuleList([_make_block(li) for li in range(depth)])
                mark_muon_trunk(self.blocks)

            self.final_norm = RMSNorm(d_model) if arch == "hybrid" else nn.LayerNorm(d_model)
        if self.value_bins == 3:
            self.v_head = nn.Linear(d_model, 3)
            self.register_buffer("bin_centers", torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32), persistent=False)
        elif self.value_bins > 0:
            self.v_head = nn.Linear(d_model, self.value_bins)
            bin_edges = torch.linspace(-1.0, 1.0, self.value_bins + 1, dtype=torch.float32)
            self.register_buffer("bin_centers", 0.5 * (bin_edges[:-1] + bin_edges[1:]), persistent=False)
        else:
            self.v_head = nn.Linear(d_model, 1)
        self.sigma_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.v_head.weight)
        nn.init.zeros_(self.v_head.bias)
        nn.init.zeros_(self.sigma_head.weight)
        nn.init.constant_(self.sigma_head.bias, -0.5)

        if self.action_mode in ("place", "place_pass"):
            self.place_head = nn.Linear(d_model, 1)
            nn.init.zeros_(self.place_head.weight)
            nn.init.zeros_(self.place_head.bias)
            if self.action_mode == "place_pass":
                self.pass_head = nn.Linear(d_model, 1)
                nn.init.zeros_(self.pass_head.weight)
                nn.init.zeros_(self.pass_head.bias)
        else:
            self.move_q = nn.Linear(d_model, d_model)
            self.move_k = nn.Linear(d_model, d_model)
            if self.action_mode == "move_table":
                mt_src = getattr(game, "move_table_src", None)
                mt_dst = getattr(game, "move_table_dst", None)
                if mt_src is None or mt_dst is None:
                    raise ValueError("action_mode='move_table' requires game.move_table_src and game.move_table_dst")
                src_idx = torch.as_tensor(mt_src, dtype=torch.long)
                dst_idx = torch.as_tensor(mt_dst, dtype=torch.long)
                self.register_buffer("move_src_idx", src_idx, persistent=False)
                self.register_buffer("move_dst_idx", dst_idx, persistent=False)
                self.register_buffer("move_pair_idx", src_idx * self.n_cells + dst_idx, persistent=False)
            else:
                self.register_buffer("move_src_idx", None, persistent=False)
                self.register_buffer("move_dst_idx", None, persistent=False)
                self.register_buffer("move_pair_idx", None, persistent=False)
        self.field_head = nn.Linear(d_model, 3)
        self.enable_work_head = enable_work_head
        if enable_work_head:
            self.work_head = nn.Linear(d_model, 1)
            nn.init.zeros_(self.work_head.weight)
            nn.init.constant_(self.work_head.bias, 0.5)
        if self.enable_aux_heads:
            self.score_head = nn.Linear(d_model, self.score_bins)
            nn.init.zeros_(self.score_head.weight)
            nn.init.zeros_(self.score_head.bias)
            s_edges = torch.linspace(-1.0, 1.0, self.score_bins + 1, dtype=torch.float32)
            self.register_buffer("score_bin_centers", 0.5 * (s_edges[:-1] + s_edges[1:]), persistent=False)
            self.st_v_head = nn.Linear(d_model, 3)
            nn.init.zeros_(self.st_v_head.weight)
            nn.init.zeros_(self.st_v_head.bias)
            self.register_buffer("wdl_centers", torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32), persistent=False)
            if self.action_mode in ("place", "place_pass"):
                self.opp_place_head = nn.Linear(d_model, 1)
                nn.init.zeros_(self.opp_place_head.weight)
                nn.init.zeros_(self.opp_place_head.bias)
                if self.action_mode == "place_pass":
                    self.opp_pass_head = nn.Linear(d_model, 1)
                    nn.init.zeros_(self.opp_pass_head.weight)
                    nn.init.zeros_(self.opp_pass_head.bias)
            else:
                self.opp_move_q = nn.Linear(d_model, d_model)
                self.opp_move_k = nn.Linear(d_model, d_model)

        v_out_dim = 3 if self.value_bins == 3 else (self.value_bins if self.value_bins > 0 else 1)
        if self.cond_mode == "manual_8bucket":
            self.bucket_emb = nn.Embedding(self.n_buckets, d_model)
            nn.init.zeros_(self.bucket_emb.weight)
            self.bucket_v_head = ManualBucketResidualHead(d_model, v_out_dim, self.n_buckets)
            if self.action_mode in ("place", "place_pass"):
                self.bucket_place_head = ManualBucketResidualHead(d_model, 1, self.n_buckets)
                if self.action_mode == "place_pass":
                    self.bucket_pass_head = ManualBucketResidualHead(d_model, 1, self.n_buckets)
        elif self.cond_mode == "sc_clora":
            self.head_router = nn.Linear(d_model, self.n_experts)
            nn.init.zeros_(self.head_router.weight)
            nn.init.zeros_(self.head_router.bias)
            self.clora_v_head = ContinuousLowRankExperts(
                d_model, v_out_dim, n_experts=self.n_experts, rank=self.lora_rank,
            )
            if self.action_mode in ("place", "place_pass"):
                self.clora_place_head = ContinuousLowRankExperts(
                    d_model, 1, n_experts=self.n_experts, rank=self.lora_rank,
                )
                if self.action_mode == "place_pass":
                    self.clora_pass_head = ContinuousLowRankExperts(
                        d_model, 1, n_experts=self.n_experts, rank=self.lora_rank,
                    )

    @staticmethod
    def _fused_linear_pair_fp32(
        x: torch.Tensor, lin_a: nn.Linear, lin_b: nn.Linear
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_ab = torch.cat([lin_a.weight, lin_b.weight], dim=0)
        b_ab = (
            torch.cat([lin_a.bias, lin_b.bias], dim=0)
            if (lin_a.bias is not None and lin_b.bias is not None)
            else None
        )
        q, k = F.linear(x, w_ab, b_ab).float().chunk(2, dim=-1)
        return q, k

    def _move_table_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Score every move by q[src] · k[dst] in float32.

        Picking moves out of the cell-pair matrix keeps memory at B × cells²; gathering features per move first needs
        B × moves × d_model and dominates learner memory for wide xiangqi networks.
        """
        with torch.autocast(device_type=q.device.type, enabled=False):
            pairs = (q @ k.transpose(-1, -2)).flatten(1)
        pair_idx = (
            self.move_pair_idx
            if self.move_pair_idx is not None
            else (self.move_src_idx * self.n_cells + self.move_dst_idx)
        )
        return pairs.index_select(1, pair_idx) / math.sqrt(self.d_model)

    def _run_block(self, blk: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        """Execute a block with optional activation checkpointing during training."""
        if self.training and self.use_grad_checkpoint:
            return torch_checkpoint(blk, *args, use_reentrant=False)
        return blk(*args)

    def enable_train_outer_compile(self, *, mode: str = "default", backend: str | None = None) -> bool:
        """Compile ONLY `outer_blocks` training forward so `final_norm` hooks & heads remain eager."""
        if (
            not self.is_v2_arch
            or self.arch in ("u_loop", "u_split_loop", "u_dw_ray_loop", "u_dw_los_loop")
            or self.use_grad_checkpoint
            or not hasattr(torch, "compile")
        ):
            return False
        first_p = next(self.parameters(), None)
        if first_p is not None and first_p.is_cuda:
            from minimax_flow.ray_scan_triton import _cuda_triton_sm_ok

            if not _cuda_triton_sm_ok(first_p.device):
                return False
        blocks = self.outer_blocks

        def _outer_stack(x: torch.Tensor) -> torch.Tensor:
            for blk in blocks:
                x = blk(x)
            return x

        kw: dict = {"mode": str(mode), "dynamic": True}
        if backend is not None:
            kw["backend"] = str(backend)
        self._compiled_train_outer = torch.compile(_outer_stack, **kw)
        return True

    def forward_v2_trunk(
        self,
        tokens: torch.Tensor,
        *,
        return_interface: bool = False,
        n_iters: int | None = None,
        use_outer_compile: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run unmasked v2 stem, outer blocks, inline register strip, optional CLS pool, and `final_norm`."""
        bsz = tokens.shape[0]
        pos_emb = self.pos_emb().to(dtype=self.token_emb.weight.dtype)
        if self.pass_cls_emb is not None:
            pass_flag = tokens[:, 0] >= 6
            base_tokens = torch.where(pass_flag.unsqueeze(-1), tokens - 6, tokens).clamp(0, 5)
            cell_emb = self.token_emb(base_tokens) + pos_emb
            cls = self.cls_token.expand(bsz, 1, -1) + pass_flag.to(cell_emb.dtype).view(bsz, 1, 1) * self.pass_cls_emb
        elif self.rule_cls_emb is not None:
            vocab_k = int(self.token_emb.num_embeddings)
            rule_id = (tokens[:, 0].long() // vocab_k).clamp(0, self.rule_cond_modes - 1)
            base_tokens = (tokens % vocab_k).clamp(0, vocab_k - 1)
            cell_emb = self.token_emb(base_tokens) + pos_emb
            cls = self.cls_token.expand(bsz, 1, -1) + self.rule_cls_emb(rule_id).to(dtype=cell_emb.dtype).unsqueeze(1)
        else:
            cell_emb = self.token_emb(tokens) + pos_emb
            cls = self.cls_token.expand(bsz, 1, -1)
        if self.cell_stem is not None:
            cell_emb = self.cell_stem(cell_emb)
        if self.registers is not None:
            regs = self.registers.expand(bsz, -1, -1)
            h = torch.cat([cls, cell_emb, regs], dim=1)
        else:
            h = torch.cat([cls, cell_emb], dim=1)

        if self.arch in ("u_loop", "u_split_loop", "u_dw_ray_loop", "u_dw_los_loop"):
            r_iters = self.loop_mid_iters if n_iters is None else int(n_iters)
            if r_iters < 1:
                raise ValueError(f"{self.arch} n_iters must be >= 1, got {r_iters!r}")
            h0_inj = self.loop_h0_proj(h) if (self.loop_h0_proj is not None and r_iters >= 2) else None
            h = self._run_block(self.outer_blocks[0], h)
            for it_idx in range(r_iters):
                if h0_inj is not None and it_idx >= 1:
                    h = h + h0_inj
                h = self._run_block(self.outer_blocks[1], h)
            h = self._run_block(self.outer_blocks[2], h)
        elif use_outer_compile and self.training and not self.use_grad_checkpoint and self._compiled_train_outer is not None:
            h = self._compiled_train_outer(h)
        else:
            for blk in self.outer_blocks:
                h = self._run_block(blk, h)

        h = h[:, : 1 + self.n_cells, :]
        if self.cls_pool is not None:
            h = self.cls_pool(h)

        h_z: torch.Tensor | None = None
        if return_interface and isinstance(self.final_norm, RMSNorm):
            h, h_z = self.final_norm.forward_with_z(h)
        else:
            h = self.final_norm(h)
        return h, h_z

    def _policy_logits_unmasked(
        self,
        h_cells: torch.Tensor,
        h_cls: torch.Tensor,
        *,
        bucket: torch.Tensor | None = None,
        w_head: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = h_cells.shape[0]
        if self.action_mode == "place":
            u = self.place_head(h_cells).squeeze(-1).float()
            if self.cond_mode == "manual_8bucket" and bucket is not None:
                u = u + self.bucket_place_head(h_cells, bucket).squeeze(-1).float()
            elif self.cond_mode == "sc_clora" and w_head is not None:
                u = u + self.clora_place_head(h_cells, w_head).squeeze(-1).float()
            return u
        if self.action_mode == "place_pass":
            u_cells = self.place_head(h_cells).squeeze(-1).float()
            u_pass = self.pass_head(h_cls).float()
            if self.cond_mode == "manual_8bucket" and bucket is not None:
                u_cells = u_cells + self.bucket_place_head(h_cells, bucket).squeeze(-1).float()
                u_pass = u_pass + self.bucket_pass_head(h_cls, bucket).float()
            elif self.cond_mode == "sc_clora" and w_head is not None:
                u_cells = u_cells + self.clora_place_head(h_cells, w_head).squeeze(-1).float()
                u_pass = u_pass + self.clora_pass_head(h_cls, w_head).float()
            return torch.cat([u_cells, u_pass], dim=-1)
        q_m, k_m = self._fused_linear_pair_fp32(h_cells, self.move_q, self.move_k)
        if self.action_mode == "move_table":
            return self._move_table_scores(q_m, k_m)
        with torch.autocast(device_type=q_m.device.type, enabled=False):
            u = (q_m @ k_m.transpose(-1, -2)) / math.sqrt(self.d_model)
        return u.reshape(bsz, self.n_cells * self.n_cells)

    def forward_train_heads(
        self,
        h: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        tau: float | torch.Tensor = 1.0,
        policy_only: bool = False,
        need_field_logits: bool = False,
        need_work: bool = False,
        need_aux: bool = False,
        bucket: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute only training-active head outputs from normalized `h`, skipping dead inference tensors."""
        bsz = h.shape[0]
        h_cls = h[:, 0]
        h_cells = h[:, 1:]
        w_head = torch.softmax(self.head_router(h_cls).float(), dim=-1) if self.cond_mode == "sc_clora" else None

        u = self._policy_logits_unmasked(h_cells, h_cls, bucket=bucket, w_head=w_head)
        neg_inf = -1e9
        u_masked = u.masked_fill(~legal_mask, neg_inf)
        lse = tau * torch.logsumexp(u_masked / tau, dim=-1, keepdim=True)
        log_pi = ((u_masked - lse) / tau).masked_fill(~legal_mask, neg_inf)
        if policy_only:
            return {"log_pi": log_pi}

        v_raw = self.v_head(h_cls).float()
        if self.cond_mode == "manual_8bucket" and bucket is not None:
            v_raw = v_raw + self.bucket_v_head(h_cls, bucket).float()
        elif self.cond_mode == "sc_clora" and w_head is not None:
            v_raw = v_raw + self.clora_v_head(h_cls, w_head).float()

        out: dict[str, torch.Tensor] = {"log_pi": log_pi, "h_cls": h_cls}
        if self.value_bins > 0:
            out["v_logits"] = v_raw
            out["v"] = (torch.softmax(v_raw, dim=-1) * self.bin_centers).sum(dim=-1)
        else:
            out["v"] = v_raw.squeeze(-1)

        if need_field_logits:
            out["field_logits"] = self.field_head(h_cells).float()
        if need_work and self.enable_work_head:
            h_work = h_cls.detach() if self.detach_work_head else h_cls
            out["log_work"] = F.softplus(self.work_head(h_work).squeeze(-1).float()).clamp(max=8.0)
        if need_aux and self.enable_aux_heads:
            sc_logits = self.score_head(h_cls).float()
            st_logits = self.st_v_head(h_cls).float()
            out["score_logits"] = sc_logits
            out["score_mean"] = (torch.softmax(sc_logits, dim=-1) * self.score_bin_centers).sum(dim=-1)
            out["st_v_logits"] = st_logits
            out["st_v"] = (torch.softmax(st_logits, dim=-1) * self.wdl_centers).sum(dim=-1)
            if self.action_mode == "place":
                opp_logits = self.opp_place_head(h_cells).squeeze(-1).float()
            elif self.action_mode == "place_pass":
                oc = self.opp_place_head(h_cells).squeeze(-1).float()
                op = self.opp_pass_head(h_cls).float()
                opp_logits = torch.cat([oc, op], dim=-1)
            elif self.action_mode == "move_table":
                oq, ok = self._fused_linear_pair_fp32(h_cells, self.opp_move_q, self.opp_move_k)
                opp_logits = self._move_table_scores(oq, ok)
            else:
                oq, ok = self._fused_linear_pair_fp32(h_cells, self.opp_move_q, self.opp_move_k)
                with torch.autocast(device_type=oq.device.type, enabled=False):
                    opp_logits = ((oq @ ok.transpose(-1, -2)) / math.sqrt(self.d_model)).reshape(
                        bsz, self.n_cells * self.n_cells
                    )
            out["opp_pi_logits"] = opp_logits
        return out

    def forward(
        self,
        tokens: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        tau: float = 0.05,
        n_iters: int | None = None,
        return_aux: bool = False,
        return_interface: bool = False,
        valid_cell_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = tokens.shape[0]
        bucket = None
        cond_vec = None
        route_ws: list[torch.Tensor] = []

        m3_cells: torch.Tensor | None = None
        m2_cells: torch.Tensor | None = None
        if valid_cell_mask is not None:
            from minimax_flow.backbone_v2 import _canonical_valid_cell_mask

            m3_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, self.n_cells, tokens.device)
            m2_cells = m3_cells.squeeze(-1)

        h_z: torch.Tensor | None = None
        if self.is_v2_arch and m2_cells is None:
            h, h_z = self.forward_v2_trunk(
                tokens,
                return_interface=return_interface,
                n_iters=n_iters,
                use_outer_compile=True,
            )
        elif self.is_v2_arch:
            pos_emb = self.pos_emb().to(dtype=self.token_emb.weight.dtype)
            tokens_in = tokens if m2_cells is None else torch.where(m2_cells, tokens, tokens.new_zeros(()))
            if self.pass_cls_emb is not None:
                if m2_cells is None:
                    pass_flag = tokens_in[:, 0] >= 6
                else:
                    pass_flag = ((tokens_in >= 6) & m2_cells).any(dim=-1)
                base_tokens = torch.where(pass_flag.unsqueeze(-1), tokens_in - 6, tokens_in).clamp(0, 5)
                cell_emb = self.token_emb(base_tokens) + pos_emb
                cls = self.cls_token.expand(bsz, 1, -1) + pass_flag.to(cell_emb.dtype).view(bsz, 1, 1) * self.pass_cls_emb
            elif self.rule_cls_emb is not None:
                vocab_k = int(self.token_emb.num_embeddings)
                if m2_cells is None:
                    rule_id = (tokens_in[:, 0].long() // vocab_k).clamp(0, self.rule_cond_modes - 1)
                else:
                    rule_id = (
                        (tokens_in.long() // vocab_k)
                        .masked_fill(~m2_cells, 0)
                        .max(dim=-1)
                        .values.clamp(0, self.rule_cond_modes - 1)
                    )
                base_tokens = (tokens_in % vocab_k).clamp(0, vocab_k - 1)
                cell_emb = self.token_emb(base_tokens) + pos_emb
                cls = self.cls_token.expand(bsz, 1, -1) + self.rule_cls_emb(rule_id).to(dtype=cell_emb.dtype).unsqueeze(1)
            else:
                cell_emb = self.token_emb(tokens_in) + pos_emb
                cls = self.cls_token.expand(bsz, 1, -1)
            if m3_cells is not None:
                cell_emb = torch.where(m3_cells, cell_emb, cell_emb.new_zeros(()))
            if self.cell_stem is not None:
                cell_emb = (
                    self.cell_stem(cell_emb)
                    if m3_cells is None
                    else self.cell_stem(cell_emb, valid_cell_mask=m3_cells)
                )
            if self.registers is not None:
                regs = self.registers.expand(bsz, -1, -1)
                h = torch.cat([cls, cell_emb, regs], dim=1)  # (B, 1 + N + R, d_outer)
            else:
                h = torch.cat([cls, cell_emb], dim=1)  # (B, 1 + N, d_outer)
            if self.arch in ("u_loop", "u_split_loop", "u_dw_ray_loop", "u_dw_los_loop"):
                r_iters = self.loop_mid_iters if n_iters is None else int(n_iters)
                if r_iters < 1:
                    raise ValueError(f"{self.arch} n_iters must be >= 1, got {r_iters!r}")
                h0_inj: torch.Tensor | None = None
                if self.loop_h0_proj is not None and r_iters >= 2:
                    h0_inj = self.loop_h0_proj(h)
                    if m3_cells is not None:
                        s0_inj, s1_inj = 1, 1 + self.n_cells
                        c_inj = torch.where(m3_cells, h0_inj[:, s0_inj:s1_inj, :], h0_inj.new_zeros(()))
                        h0_inj = (
                            torch.cat([h0_inj[:, :s0_inj, :], c_inj, h0_inj[:, s1_inj:, :]], dim=1)
                            if h0_inj.shape[1] > s1_inj
                            else torch.cat([h0_inj[:, :s0_inj, :], c_inj], dim=1)
                        )
                if valid_cell_mask is None:
                    h = self._run_block(self.outer_blocks[0], h)
                    for it_idx in range(r_iters):
                        if h0_inj is not None and it_idx >= 1:
                            h = h + h0_inj
                        h = self._run_block(self.outer_blocks[1], h)
                    h = self._run_block(self.outer_blocks[2], h)
                else:
                    h = self.outer_blocks[0](h, valid_cell_mask=valid_cell_mask)
                    for it_idx in range(r_iters):
                        if h0_inj is not None and it_idx >= 1:
                            h = h + h0_inj
                        h = self.outer_blocks[1](h, valid_cell_mask=valid_cell_mask)
                    h = self.outer_blocks[2](h, valid_cell_mask=valid_cell_mask)
            elif self.training and not self.use_grad_checkpoint and self._compiled_train_outer is not None and valid_cell_mask is None:
                h = self._compiled_train_outer(h)
            else:
                for blk in self.outer_blocks:
                    if valid_cell_mask is None:
                        h = self._run_block(blk, h)
                    elif self.is_flat_v2:
                        h = blk(h, valid_cell_mask=valid_cell_mask)
                    else:
                        h = blk(h, None, valid_cell_mask=valid_cell_mask)
            # Strip inline registers strictly before final_norm to preserve exact (B, 1+N, d_outer) st_rcos contract
            h = h[:, : 1 + self.n_cells, :]
            if self.cls_pool is not None:
                h = self.cls_pool(h) if valid_cell_mask is None else self.cls_pool(h, valid_cell_mask=valid_cell_mask)
        else:
            tokens_in = tokens if m2_cells is None else torch.where(m2_cells, tokens, tokens.new_zeros(()))
            bucket_tokens = tokens_in
            if self.pass_cls_emb is not None:
                if m2_cells is None:
                    pass_flag = tokens_in[:, 0] >= 6
                else:
                    pass_flag = ((tokens_in >= 6) & m2_cells).any(dim=-1)
                base_tokens = torch.where(pass_flag.unsqueeze(-1), tokens_in - 6, tokens_in).clamp(0, 5)
                bucket_tokens = base_tokens
                cell_emb = self.token_emb(base_tokens) + self.cell_pos_emb
                cls = self.cls_token.expand(bsz, 1, -1) + pass_flag.to(cell_emb.dtype).view(bsz, 1, 1) * self.pass_cls_emb
            elif self.rule_cls_emb is not None:
                vocab_k = int(self.token_emb.num_embeddings)
                if m2_cells is None:
                    rule_id = (tokens_in[:, 0].long() // vocab_k).clamp(0, self.rule_cond_modes - 1)
                else:
                    rule_id = (
                        (tokens_in.long() // vocab_k)
                        .masked_fill(~m2_cells, 0)
                        .max(dim=-1)
                        .values.clamp(0, self.rule_cond_modes - 1)
                    )
                base_tokens = (tokens_in % vocab_k).clamp(0, vocab_k - 1)
                bucket_tokens = base_tokens
                cell_emb = self.token_emb(base_tokens) + self.cell_pos_emb
                cls = self.cls_token.expand(bsz, 1, -1) + self.rule_cls_emb(rule_id).to(dtype=cell_emb.dtype).unsqueeze(1)
            else:
                cell_emb = self.token_emb(tokens_in) + self.cell_pos_emb
                cls = self.cls_token.expand(bsz, 1, -1)
            z0 = torch.cat([cls, cell_emb], dim=1)  # (B, N+1, D)

            if self.cond_mode == "manual_8bucket":
                bucket = compute_manual_phase_bucket(bucket_tokens, self.n_buckets)
                cond_vec = self.bucket_emb(bucket).to(dtype=z0.dtype)

            if self.weight_tied:
                k = self.depth if n_iters is None else n_iters
                h = z0
                if self.training and 0 < self.grad_steps < k:
                    no_grad_steps = k - self.grad_steps
                    with torch.no_grad():
                        for _ in range(no_grad_steps):
                            if self.cond_mode != "none" and self.arch == "hybrid":
                                h = self.shared_block(h + self.input_gate * z0, self.rel_idx, cond_vec=cond_vec, route_out=route_ws)
                            else:
                                h = self.shared_block(h + self.input_gate * z0, self.rel_idx)
                    h = h.detach()
                    for _ in range(self.grad_steps):
                        if self.cond_mode != "none" and self.arch == "hybrid":
                            h = self.shared_block(h + self.input_gate * z0, self.rel_idx, cond_vec=cond_vec, route_out=route_ws)
                        else:
                            h = self.shared_block(h + self.input_gate * z0, self.rel_idx)
                else:
                    for _ in range(k):
                        if self.cond_mode != "none" and self.arch == "hybrid":
                            h = self.shared_block(h + self.input_gate * z0, self.rel_idx, cond_vec=cond_vec, route_out=route_ws)
                        else:
                            h = self.shared_block(h + self.input_gate * z0, self.rel_idx)
            else:
                h = z0
                for blk in self.blocks:
                    if self.arch == "hybrid" and getattr(blk, "cond_mode", "none") != "none":
                        h = blk(h, self.rel_idx, cond_vec=cond_vec, route_out=route_ws)
                    else:
                        h = self._run_block(blk, h, self.rel_idx)

        if not (self.is_v2_arch and m2_cells is None):
            if return_interface and isinstance(self.final_norm, RMSNorm):
                h, h_z = self.final_norm.forward_with_z(h)
            else:
                h = self.final_norm(h)
        h_cls = h[:, 0]
        h_cells = h[:, 1:]

        if self.cond_mode == "sc_clora":
            w_head = torch.softmax(self.head_router(h_cls).float(), dim=-1)
            route_ws.append(w_head)
        else:
            w_head = None

        v_raw = self.v_head(h_cls).float()
        if self.cond_mode == "manual_8bucket" and bucket is not None:
            v_raw = v_raw + self.bucket_v_head(h_cls, bucket).float()
        elif self.cond_mode == "sc_clora" and w_head is not None:
            v_raw = v_raw + self.clora_v_head(h_cls, w_head).float()

        if self.value_bins > 0:
            v_logits = v_raw
            v = (torch.softmax(v_logits, dim=-1) * self.bin_centers).sum(dim=-1)
        else:
            v_logits = None
            v = v_raw.squeeze(-1)
        sigma = (F.softplus(self.sigma_head(h_cls.detach()).squeeze(-1).float()) + 0.02).clamp(max=2.0)

        u = self._policy_logits_unmasked(h_cells, h_cls, bucket=bucket, w_head=w_head)

        neg_inf = -1e9
        if m2_cells is None:
            u_masked = u.masked_fill(~legal_mask, neg_inf)
            lse = tau * torch.logsumexp(u_masked / tau, dim=-1)
            A = (u_masked - lse.unsqueeze(-1)).masked_fill(~legal_mask, neg_inf)
            Q = (v.unsqueeze(-1) + A).masked_fill(~legal_mask, neg_inf)
            u_max = u_masked.max(dim=-1, keepdim=True).values
            A_hard = (u_masked - u_max).masked_fill(~legal_mask, neg_inf)
            Q_hard = (v.unsqueeze(-1) + A_hard).masked_fill(~legal_mask, neg_inf)
            log_pi = (A / tau).masked_fill(~legal_mask, neg_inf)
            pi = torch.softmax(u_masked / tau, dim=-1)
            field_logits = self.field_head(h_cells).float()
        else:
            if self.action_mode == "place":
                eff_legal = legal_mask & m2_cells
            elif self.action_mode == "place_pass":
                pass_col = m2_cells.any(dim=-1, keepdim=True)
                eff_legal = legal_mask & torch.cat([m2_cells, pass_col], dim=-1)
            elif self.action_mode == "move_table":
                eff_legal = legal_mask & m2_cells[:, self.move_src_idx] & m2_cells[:, self.move_dst_idx]
            else:
                eff_legal = legal_mask & (m2_cells[:, :, None] & m2_cells[:, None, :]).reshape(bsz, -1)
            has_legal = eff_legal.any(dim=-1, keepdim=True)
            safe_legal = torch.where(has_legal, eff_legal, torch.ones_like(eff_legal))
            u_masked = u.masked_fill(~safe_legal, neg_inf)
            lse = tau * torch.logsumexp(u_masked / tau, dim=-1)
            A = (u_masked - lse.unsqueeze(-1)).masked_fill(~eff_legal, neg_inf)
            Q = (v.unsqueeze(-1) + A).masked_fill(~eff_legal, neg_inf)
            u_max = u_masked.max(dim=-1, keepdim=True).values
            A_hard = (u_masked - u_max).masked_fill(~eff_legal, neg_inf)
            Q_hard = (v.unsqueeze(-1) + A_hard).masked_fill(~eff_legal, neg_inf)
            log_pi = (A / tau).masked_fill(~eff_legal, neg_inf)
            pi = torch.where(eff_legal, torch.softmax(u_masked / tau, dim=-1), u.new_zeros(()))
            u_masked = u.masked_fill(~eff_legal, neg_inf)
            field_logits = torch.where(m3_cells, self.field_head(h_cells).float(), h_cells.new_zeros((), dtype=torch.float32))

        out = {
            "v": v,
            "A": A,
            "Q": Q,
            "A_hard": A_hard,
            "Q_hard": Q_hard,
            "log_pi": log_pi,
            "pi": pi,
            "sigma": sigma,
            "u": u_masked,
            "field_logits": field_logits,
            "h_cls": h_cls,
        }
        if return_interface:
            out["h"] = h
            if h_z is not None:
                out["h_z"] = h_z
        if self.enable_work_head:
            h_work = h_cls.detach() if self.detach_work_head else h_cls
            out["log_work"] = F.softplus(self.work_head(h_work).squeeze(-1).float()).clamp(max=8.0)
        if v_logits is not None:
            out["v_logits"] = v_logits
        if self.cond_mode == "sc_clora" and route_ws:
            out["route_weights"] = torch.stack(route_ws, dim=1)
        if self.enable_aux_heads and (self.training or return_aux):
            sc_logits = self.score_head(h_cls).float()
            st_logits = self.st_v_head(h_cls).float()
            out["score_logits"] = sc_logits
            out["score_mean"] = (torch.softmax(sc_logits, dim=-1) * self.score_bin_centers).sum(dim=-1)
            out["st_v_logits"] = st_logits
            out["st_v"] = (torch.softmax(st_logits, dim=-1) * self.wdl_centers).sum(dim=-1)
            opp_valid: torch.Tensor | None = None
            if self.action_mode == "place":
                opp_logits = self.opp_place_head(h_cells).squeeze(-1).float()
                if m2_cells is not None:
                    opp_valid = m2_cells
                    opp_logits = opp_logits.masked_fill(~opp_valid, neg_inf)
            elif self.action_mode == "place_pass":
                oc = self.opp_place_head(h_cells).squeeze(-1).float()
                op = self.opp_pass_head(h_cls).float()
                opp_logits = torch.cat([oc, op], dim=-1)
                if m2_cells is not None:
                    opp_valid = torch.cat([m2_cells, m2_cells.any(dim=-1, keepdim=True)], dim=-1)
                    opp_logits = opp_logits.masked_fill(~opp_valid, neg_inf)
            elif self.action_mode == "move_table":
                oq, ok = self._fused_linear_pair_fp32(h_cells, self.opp_move_q, self.opp_move_k)
                opp_logits = self._move_table_scores(oq, ok)
                if m2_cells is not None:
                    opp_valid = m2_cells[:, self.move_src_idx] & m2_cells[:, self.move_dst_idx]
                    opp_logits = opp_logits.masked_fill(~opp_valid, neg_inf)
            else:
                oq, ok = self._fused_linear_pair_fp32(h_cells, self.opp_move_q, self.opp_move_k)
                with torch.autocast(device_type=oq.device.type, enabled=False):
                    opp_logits = ((oq @ ok.transpose(-1, -2)) / math.sqrt(self.d_model)).reshape(bsz, self.n_cells * self.n_cells)
                if m2_cells is not None:
                    opp_valid = (m2_cells[:, :, None] & m2_cells[:, None, :]).reshape(bsz, -1)
                    opp_logits = opp_logits.masked_fill(~opp_valid, neg_inf)
            out["opp_pi_logits"] = opp_logits
            if opp_valid is not None:
                opp_has_valid = opp_valid.any(dim=-1, keepdim=True)
                opp_safe = torch.where(opp_has_valid, opp_logits, torch.zeros_like(opp_logits))
                out["opp_pi"] = torch.where(opp_valid, torch.softmax(opp_safe, dim=-1), opp_logits.new_zeros(()))
        return out

    @torch.no_grad()
    def export_auto_gate_stats(self) -> list[dict[str, float]]:
        """Summarize learned per-channel `(diff, ray, dense)` gates across `u_auto_gate` outer blocks."""
        stats: list[dict[str, float]] = []
        blocks = getattr(self, "outer_blocks", None)
        if blocks is None:
            return stats
        for li, blk in enumerate(blocks):
            inner1 = getattr(blk, "inner1", None)
            attn = getattr(inner1, "attn", None)
            if isinstance(attn, (AutoGatedUnifiedMixer2D, AutoGatedUnifiedMixer2Dv2)):
                stats.append({"layer": int(li), **attn.gate_summary()})
        return stats


def hl_gauss_loss(
    v_logits: torch.Tensor,
    v_target: torch.Tensor,
    *,
    v_min: float = -1.0,
    v_max: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """HL-Gauss distributional value classification loss (Farebrother et al., ICML 2024)."""
    n_bins = int(v_logits.shape[-1])
    bin_width = (v_max - v_min) / n_bins
    sigma = max(1e-5, sigma_ratio * bin_width)
    edges = torch.linspace(v_min, v_max, n_bins + 1, device=v_logits.device, dtype=torch.float32)
    targets = v_target.float().clamp(v_min, v_max).unsqueeze(-1)
    cdf_diff = 0.5 * (
        torch.special.erf((edges[1:].unsqueeze(0) - targets) / (math.sqrt(2.0) * sigma))
        - torch.special.erf((edges[:-1].unsqueeze(0) - targets) / (math.sqrt(2.0) * sigma))
    )
    probs = cdf_diff.clamp(min=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_p = F.log_softmax(v_logits.float(), dim=-1)
    return -(probs * log_p).sum(dim=-1).mean()


def wdl_value_loss(
    v_logits: torch.Tensor,
    v_target: torch.Tensor,
    draw_prob: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact-mean 3-class Win/Draw/Loss categorical cross-entropy (zero boundary truncation bias)."""
    y = v_target.float().clamp(-1.0, 1.0)
    p_d = torch.zeros_like(y) if draw_prob is None else draw_prob.float().clamp(0.0, 1.0)
    rem = (1.0 - p_d).clamp(min=0.0)
    p_w = (0.5 * (rem + y)).clamp(min=0.0)
    p_l = (0.5 * (rem - y)).clamp(min=0.0)
    probs = torch.stack([p_l, p_d, p_w], dim=-1)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_p = F.log_softmax(v_logits.float(), dim=-1)
    return -(probs * log_p).sum(dim=-1).mean()
