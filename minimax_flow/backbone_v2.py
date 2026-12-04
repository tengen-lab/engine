"""idea-0030 universal board backbone components:
- Zero-init truncated edge-distance table PosEmb (K=5), plus CoordLinear & RowCol probe variants
- Pre-RoPE QK-Norm + Mixed-frequency learnable 2D RoPE Attention (no attn_mask)
- Packed single-tensor O(N*L*d) 8-direction content-gated RayScan2D (+ LTI static control)
- Iso-parameter convex-combination 1-hop NeighborDiffusion2D
- Nested 3x3 wide/narrow outer block with inline registers & zero-init outer projection
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_flow.backbone_triton import (
    fused_dwconv3x3_nlc_add,
    fused_swiglu_gate,
    triton_backbone_available,
)
from minimax_flow.muon import mark_adamw
from minimax_flow.ray_scan_triton import build_ray_meta, ray_scan_triton, triton_ray_scan_available
from minimax_flow.ray_scan2_triton import ray_scan2_ref, ray_scan2_triton
from minimax_flow.los_attn_triton import (
    axial_los_attn_ref,
    axial_los_attn_triton,
    build_los_line_tables,
    triton_los_attn_available,
)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward_with_z(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        zf = xf * torch.rsqrt(var + self.eps)
        z = zf.to(dtype=x.dtype)
        return z * self.weight.to(dtype=x.dtype), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        z = (xf * torch.rsqrt(var + self.eps)).to(dtype=x.dtype)
        return z * self.weight.to(dtype=x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, *, zero_init_w2: bool = False) -> None:
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        if zero_init_w2:
            nn.init.zeros_(self.w2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.w13(x)
        if triton_backbone_available(z):
            return self.w2(fused_swiglu_gate(z))
        u, v = z.chunk(2, dim=-1)
        return self.w2(F.silu(u) * v)


def _in_dispatch_mode() -> bool:
    try:
        return hasattr(torch.utils, "_python_dispatch") and torch.utils._python_dispatch._len_torch_dispatch_stack() > 0
    except Exception:
        return False


def _build_grid_graph_dist(rows: int, cols: int, connectivity: int = 8) -> torch.Tensor:
    """Compute unweighted unit-step shortest-path graph distance matrix `(N, N)` on a grid."""
    r = torch.arange(rows, dtype=torch.long)[:, None].expand(rows, cols).reshape(-1)
    c = torch.arange(cols, dtype=torch.long)[None, :].expand(rows, cols).reshape(-1)
    dr = (r[:, None] - r[None, :]).abs()
    dc = (c[:, None] - c[None, :]).abs()
    if int(connectivity) == 8:
        return torch.maximum(dr, dc).to(torch.float32)
    if int(connectivity) == 4:
        return (dr + dc).to(torch.float32)
    raise ValueError(f"Unsupported graph_connectivity={connectivity!r} (expected 4 or 8)")


def _edge_dist_indices(rows: int, cols: int, k_max: int, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r = torch.arange(rows, dtype=torch.long, device=device)
    c = torch.arange(cols, dtype=torch.long, device=device)
    rr = r[:, None].expand(rows, cols).reshape(-1)
    cc = c[None, :].expand(rows, cols).reshape(-1)
    d_top = torch.clamp(rr, max=k_max)
    d_bot = torch.clamp((rows - 1) - rr, max=k_max)
    d_left = torch.clamp(cc, max=k_max)
    d_right = torch.clamp((cols - 1) - cc, max=k_max)
    return d_top, d_bot, d_left, d_right


class EdgeDistancePosEmb(nn.Module):
    """Zero-initialized boundary-distance lookup tables (K=5 default, zero game priors)."""

    def __init__(self, rows: int, cols: int, d_model: int, k_max: int = 5) -> None:
        super().__init__()
        mark_adamw(self)
        self.rows = int(rows)
        self.cols = int(cols)
        self.d_model = int(d_model)
        self.k_max = int(k_max)
        self.e_top = nn.Embedding(self.k_max + 1, self.d_model)
        self.e_bot = nn.Embedding(self.k_max + 1, self.d_model)
        self.e_left = nn.Embedding(self.k_max + 1, self.d_model)
        self.e_right = nn.Embedding(self.k_max + 1, self.d_model)
        for tbl in (self.e_top, self.e_bot, self.e_left, self.e_right):
            nn.init.zeros_(tbl.weight)
        d_top, d_bot, d_left, d_right = _edge_dist_indices(self.rows, self.cols, self.k_max)
        self.register_buffer("d_top", d_top, persistent=False)
        self.register_buffer("d_bot", d_bot, persistent=False)
        self.register_buffer("d_left", d_left, persistent=False)
        self.register_buffer("d_right", d_right, persistent=False)

    def forward_size(self, rows: int, cols: int) -> torch.Tensor:
        if rows == self.rows and cols == self.cols:
            d_top, d_bot, d_left, d_right = self.d_top, self.d_bot, self.d_left, self.d_right
        else:
            d_top, d_bot, d_left, d_right = _edge_dist_indices(rows, cols, self.k_max, self.e_top.weight.device)
        pe = self.e_top(d_top) + self.e_bot(d_bot) + self.e_left(d_left) + self.e_right(d_right)
        return pe.unsqueeze(0)

    def forward(self) -> torch.Tensor:
        return self.forward_size(self.rows, self.cols)


def _norm_coords(rows: int, cols: int, device: torch.device | None = None) -> torch.Tensor:
    r = torch.linspace(-1.0, 1.0, rows, dtype=torch.float32, device=device) if rows > 1 else torch.zeros(1, dtype=torch.float32, device=device)
    c = torch.linspace(-1.0, 1.0, cols, dtype=torch.float32, device=device) if cols > 1 else torch.zeros(1, dtype=torch.float32, device=device)
    rr = r[:, None].expand(rows, cols).reshape(-1)
    cc = c[None, :].expand(rows, cols).reshape(-1)
    return torch.stack([rr, cc], dim=-1)


class CoordLinearPosEmb(nn.Module):
    """Zero-initialized continuous normalized coordinate linear projection (2 -> d_model)."""

    def __init__(self, rows: int, cols: int, d_model: int) -> None:
        super().__init__()
        mark_adamw(self)
        self.rows = int(rows)
        self.cols = int(cols)
        self.d_model = int(d_model)
        self.coord_proj = nn.Linear(2, self.d_model, bias=False)
        nn.init.zeros_(self.coord_proj.weight)
        self.register_buffer("coords", _norm_coords(self.rows, self.cols), persistent=False)

    def forward_size(self, rows: int, cols: int) -> torch.Tensor:
        coords = self.coords if (rows == self.rows and cols == self.cols) else _norm_coords(rows, cols, self.coord_proj.weight.device)
        return self.coord_proj(coords.to(dtype=self.coord_proj.weight.dtype)).unsqueeze(0)

    def forward(self) -> torch.Tensor:
        return self.forward_size(self.rows, self.cols)


def _cont_edge_features(rows: int, cols: int, device: torch.device | None = None) -> torch.Tensor:
    """Cutoff-free 8D continuous edge features: log1p(exact_steps) + normalized [0,1] edge distances."""
    r = torch.arange(rows, dtype=torch.float32, device=device)
    c = torch.arange(cols, dtype=torch.float32, device=device)
    rr = r[:, None].expand(rows, cols).reshape(-1)
    cc = c[None, :].expand(rows, cols).reshape(-1)
    dt = rr
    db = float(rows - 1) - rr
    dl = cc
    dr = float(cols - 1) - cc
    hr = float(max(1, rows - 1))
    hc = float(max(1, cols - 1))
    return torch.stack(
        [
            torch.log1p(dt),
            torch.log1p(db),
            torch.log1p(dl),
            torch.log1p(dr),
            dt / hr,
            db / hr,
            dl / hc,
            dr / hc,
        ],
        dim=-1,
    )


class ContinuousEdgePosEmb(nn.Module):
    """Zero-initialized cutoff-free continuous boundary-distance projection (8 -> d_model)."""

    def __init__(self, rows: int, cols: int, d_model: int) -> None:
        super().__init__()
        mark_adamw(self)
        self.rows = int(rows)
        self.cols = int(cols)
        self.d_model = int(d_model)
        self.edge_proj = nn.Linear(8, self.d_model, bias=False)
        nn.init.zeros_(self.edge_proj.weight)
        self.register_buffer("edge_feats", _cont_edge_features(self.rows, self.cols), persistent=False)

    def forward_size(self, rows: int, cols: int) -> torch.Tensor:
        feats = self.edge_feats if (rows == self.rows and cols == self.cols) else _cont_edge_features(rows, cols, self.edge_proj.weight.device)
        return self.edge_proj(feats.to(dtype=self.edge_proj.weight.dtype)).unsqueeze(0)

    def forward(self) -> torch.Tensor:
        return self.forward_size(self.rows, self.cols)


class ContinuousEdgeMLPPosEmb(nn.Module):
    """Cutoff-free 2-layer MLP over 8D continuous edge features (zero-init output, captures corner interactions)."""

    def __init__(self, rows: int, cols: int, d_model: int, hidden_dim: int = 32) -> None:
        super().__init__()
        mark_adamw(self)
        self.rows = int(rows)
        self.cols = int(cols)
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.edge_fc1 = nn.Linear(8, self.hidden_dim, bias=True)
        nn.init.zeros_(self.edge_fc1.bias)
        self.edge_proj = nn.Linear(self.hidden_dim, self.d_model, bias=False)
        nn.init.zeros_(self.edge_proj.weight)
        self.register_buffer("edge_feats", _cont_edge_features(self.rows, self.cols), persistent=False)

    def forward_size(self, rows: int, cols: int) -> torch.Tensor:
        feats = self.edge_feats if (rows == self.rows and cols == self.cols) else _cont_edge_features(rows, cols, self.edge_proj.weight.device)
        h = F.silu(self.edge_fc1(feats.to(dtype=self.edge_fc1.weight.dtype)))
        return self.edge_proj(h).unsqueeze(0)

    def forward(self) -> torch.Tensor:
        return self.forward_size(self.rows, self.cols)


class ZeroPosEmb(nn.Module):
    """Parameter-free zero positional embedding for pure relative-geometry ablations."""

    def __init__(self, rows: int, cols: int, d_model: int) -> None:
        super().__init__()
        mark_adamw(self)
        self.rows = int(rows)
        self.cols = int(cols)
        self.d_model = int(d_model)
        self.register_buffer("_dev_anchor", torch.zeros(1), persistent=False)

    def forward_size(self, rows: int, cols: int) -> torch.Tensor:
        return torch.zeros((1, int(rows) * int(cols), self.d_model), device=self._dev_anchor.device, dtype=self._dev_anchor.dtype)

    def forward(self) -> torch.Tensor:
        return self.forward_size(self.rows, self.cols)


class RowColPosEmb(nn.Module):
    """Zero-initialized factorized row + column lookup embeddings."""

    def __init__(self, rows: int, cols: int, d_model: int) -> None:
        super().__init__()
        mark_adamw(self)
        self.rows = int(rows)
        self.cols = int(cols)
        self.d_model = int(d_model)
        self.e_row = nn.Embedding(self.rows, self.d_model)
        self.e_col = nn.Embedding(self.cols, self.d_model)
        nn.init.zeros_(self.e_row.weight)
        nn.init.zeros_(self.e_col.weight)
        r = torch.arange(self.rows, dtype=torch.long)[:, None].expand(self.rows, self.cols).reshape(-1)
        c = torch.arange(self.cols, dtype=torch.long)[None, :].expand(self.rows, self.cols).reshape(-1)
        self.register_buffer("r_idx", r, persistent=False)
        self.register_buffer("c_idx", c, persistent=False)

    def forward_size(self, rows: int, cols: int) -> torch.Tensor:
        if rows > self.rows or cols > self.cols:
            raise ValueError(f"RowColPosEmb trained on {self.rows}x{self.cols} cannot evaluate on {rows}x{cols}")
        dev = self.e_row.weight.device
        r = torch.arange(rows, dtype=torch.long, device=dev)[:, None].expand(rows, cols).reshape(-1)
        c = torch.arange(cols, dtype=torch.long, device=dev)[None, :].expand(rows, cols).reshape(-1)
        return (self.e_row(r) + self.e_col(c)).unsqueeze(0)

    def forward(self) -> torch.Tensor:
        return (self.e_row(self.r_idx) + self.e_col(self.c_idx)).unsqueeze(0)


class Mixed2DRoPEAttention(nn.Module):
    """Pre-RoPE QK-Norm attention supporting 2D RoPE / no-RoPE / graph-decay geometry and softmax / sink / additive counting kernels."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rows: int,
        cols: int,
        *,
        n_prefix: int = 1,
        n_suffix: int = 2,
        use_v_dwconv: bool = False,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        zero_init_proj: bool = False,
        graph_connectivity: int = 8,
        graph_dist: torch.Tensor | None = None,
        use_flex_attn: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        d_head = d_model // n_heads
        if d_head % 2 != 0:
            raise ValueError(f"d_head={d_head} must be even for 2D RoPE")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.n_pairs = self.d_head // 2
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_cells = self.rows * self.cols
        self.n_prefix = int(n_prefix)
        self.n_suffix = int(n_suffix)
        self.geom_mode = str(geom_mode)
        self.agg_mode = str(agg_mode)
        self.sum_scale = float(sum_scale)
        self.use_flex_attn = bool(use_flex_attn)
        self.last_max_score = 0.0
        self.last_cap_frac = 0.0
        if self.geom_mode not in ("rope_2d", "none", "graph_decay"):
            raise ValueError(f"Unsupported geom_mode: {geom_mode!r}")
        if self.agg_mode not in ("softmax", "zero_sink", "fixed_sum", "sqrt_n_sum"):
            raise ValueError(f"Unsupported agg_mode: {agg_mode!r}")
        if self.sum_scale <= 0.0:
            raise ValueError(f"sum_scale must be positive, got {sum_scale!r}")

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        if zero_init_proj:
            nn.init.zeros_(self.proj.weight)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.v_dwconv = (
            nn.Conv2d(self.d_model, self.d_model, kernel_size=3, padding=1, groups=self.d_model, bias=False)
            if use_v_dwconv
            else None
        )
        if self.v_dwconv is not None:
            nn.init.zeros_(self.v_dwconv.weight)

        if self.geom_mode == "rope_2d":
            freqs = torch.empty((self.n_heads, self.n_pairs, 2), dtype=torch.float32)
            mags = torch.exp(torch.linspace(math.log(0.25), math.log(math.pi), self.n_pairs, dtype=torch.float32))
            golden = math.pi * 0.6180339887498949
            pair_ids = torch.arange(self.n_pairs, dtype=torch.float32)
            for h in range(self.n_heads):
                thetas = (h * (math.pi / self.n_heads) + pair_ids * golden) % math.pi
                freqs[h, :, 0] = mags * torch.cos(thetas)
                freqs[h, :, 1] = mags * torch.sin(thetas)
            self.freqs = nn.Parameter(freqs)
            rr = (torch.arange(self.rows, dtype=torch.float32) - 0.5 * (self.rows - 1))[:, None].expand(self.rows, self.cols).reshape(-1)
            cc = (torch.arange(self.cols, dtype=torch.float32) - 0.5 * (self.cols - 1))[None, :].expand(self.rows, self.cols).reshape(-1)
            self.register_buffer("cell_coords", torch.stack([rr, cc], dim=-1), persistent=False)
        else:
            self.freqs = None

        if self.geom_mode == "graph_decay":
            self.graph_slope = nn.Parameter(torch.full((self.n_heads,), -2.5, dtype=torch.float32))
            if graph_dist is not None:
                if tuple(graph_dist.shape) != (self.n_cells, self.n_cells):
                    raise ValueError(f"Expected graph_dist shape {(self.n_cells, self.n_cells)}, got {tuple(graph_dist.shape)}")
                cell_dist = graph_dist.float().clone()
            else:
                cell_dist = _build_grid_graph_dist(self.rows, self.cols, connectivity=int(graph_connectivity))
            self.register_buffer("graph_dist_cells", cell_dist, persistent=False)

    def _rotate_slice(
        self,
        q_blhd: torch.Tensor,
        k_blhd: torch.Tensor,
        start: int,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(q_blhd.shape[1])
        phases = torch.einsum("nd,hpd->nhp", self.cell_coords.float(), self.freqs.float())
        cos_c = phases.cos().to(dtype=q_blhd.dtype)
        sin_c = phases.sin().to(dtype=q_blhd.dtype)
        n_suf = seq_len - int(end)
        if start > 0 or n_suf > 0:
            cos_c = F.pad(cos_c, (0, 0, 0, 0, int(start), n_suf), value=1.0)
            sin_c = F.pad(sin_c, (0, 0, 0, 0, int(start), n_suf), value=0.0)
        cos = cos_c.unsqueeze(0)
        sin = sin_c.unsqueeze(0)
        q1, q2 = q_blhd.chunk(2, dim=-1)
        k1, k2 = k_blhd.chunk(2, dim=-1)
        q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
        k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
        return q_rot, k_rot

    def forward(self, x: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if seq_len == self.n_cells:
            cell_start, cell_end = 0, self.n_cells
        elif seq_len == self.n_prefix + self.n_cells + self.n_suffix:
            cell_start, cell_end = self.n_prefix, self.n_prefix + self.n_cells
        else:
            raise ValueError(
                f"Mixed2DRoPEAttention unexpected seq_len={seq_len} for {self.rows}x{self.cols} "
                f"(expected {self.n_cells} or {self.n_prefix + self.n_cells + self.n_suffix})"
            )

        mask_cells: torch.Tensor | None = None
        safe_key_valid: torch.Tensor | None = None
        x_in = x
        if valid_cell_mask is not None:
            mask_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, self.n_cells, x.device)
            cell_mask_2d = mask_cells.squeeze(-1)
            x_cells = torch.where(mask_cells, x[:, cell_start:cell_end, :], x.new_zeros(()))
            if cell_start > 0 or cell_end < seq_len:
                parts_in = []
                if cell_start > 0:
                    parts_in.append(x[:, :cell_start, :])
                parts_in.append(x_cells)
                if cell_end < seq_len:
                    parts_in.append(x[:, cell_end:, :])
                x_in = torch.cat(parts_in, dim=1)
                seq_valid_parts = []
                if cell_start > 0:
                    seq_valid_parts.append(torch.ones((bsz, cell_start), device=x.device, dtype=torch.bool))
                seq_valid_parts.append(cell_mask_2d)
                if cell_end < seq_len:
                    seq_valid_parts.append(torch.ones((bsz, seq_len - cell_end), device=x.device, dtype=torch.bool))
                seq_valid = torch.cat(seq_valid_parts, dim=1)
            else:
                x_in = x_cells
                seq_valid = cell_mask_2d
            key_valid = seq_valid[:, None, None, :]
            has_any_valid = key_valid.any(dim=-1, keepdim=True)
            safe_key_valid = key_valid | (~has_any_valid)

        q_raw, k_raw, v_raw = self.qkv(x_in).chunk(3, dim=-1)
        # Keep Q, K, V in contiguous BLHD storage so FlashAttention-2 executes natively without BHLD transposes
        # and v_seq feeds NLC depthwise conv zero-copy.
        q_blhd = self.q_norm(q_raw.view(bsz, seq_len, self.n_heads, self.d_head))
        k_blhd = self.k_norm(k_raw.view(bsz, seq_len, self.n_heads, self.d_head))
        v_seq = v_raw.contiguous() if (self.v_dwconv is not None or (self.agg_mode == "softmax" and x.is_cuda)) else v_raw
        if self.geom_mode == "rope_2d":
            q_blhd, k_blhd = self._rotate_slice(q_blhd, k_blhd, cell_start, cell_end)
        q = q_blhd.transpose(1, 2)
        k = k_blhd.transpose(1, 2)
        v = v_seq.reshape(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        alpha_f32: torch.Tensor | None = None
        safe_dist: torch.Tensor | None = None
        finite_mask: torch.Tensor | None = None
        use_flex_path = False
        if self.geom_mode == "graph_decay":
            dist_full = self.graph_dist_cells.new_zeros((seq_len, seq_len), dtype=torch.float32)
            dist_full[cell_start:cell_end, cell_start:cell_end] = self.graph_dist_cells
            finite_mask = torch.isfinite(dist_full)
            safe_dist = torch.where(finite_mask, dist_full, dist_full.new_zeros(()))
            alpha_f32 = F.softplus(self.graph_slope.float())
            use_flex_path = bool(
                self.agg_mode == "softmax"
                and self.use_flex_attn
                and safe_key_valid is None
                and q.is_cuda
                and not _in_dispatch_mode()
            )

        if self.agg_mode == "softmax":
            if self.geom_mode == "graph_decay":
                assert alpha_f32 is not None and safe_dist is not None and finite_mask is not None
                if use_flex_path:
                    from torch.nn.attention.flex_attention import flex_attention

                    a_dev = alpha_f32.to(dtype=q.dtype)
                    d_dev = safe_dist.to(dtype=q.dtype)
                    f_dev = finite_mask
                    neg_inf_t = q.new_tensor(float("-inf"))

                    def _graph_score_mod(score, _b, h, q_idx, kv_idx):
                        return torch.where(f_dev[q_idx, kv_idx], score - a_dev[h] * d_dev[q_idx, kv_idx], neg_inf_t)

                    out = flex_attention(q, k, v, score_mod=_graph_score_mod)
                else:
                    bias = -(alpha_f32.view(1, self.n_heads, 1, 1) * safe_dist.view(1, 1, seq_len, seq_len))
                    eff_mask = finite_mask.view(1, 1, seq_len, seq_len)
                    if safe_key_valid is not None:
                        eff_mask = eff_mask & safe_key_valid
                    if not bool(eff_mask.all().item()):
                        bias = bias.masked_fill(~eff_mask, float("-inf"))
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(dtype=q.dtype))
            else:
                attn_mask = None
                if safe_key_valid is not None:
                    attn_mask = torch.zeros((bsz, 1, 1, seq_len), device=q.device, dtype=q.dtype).masked_fill(
                        ~safe_key_valid, float("-inf")
                    )
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            scale = 1.0 / math.sqrt(float(self.d_head))
            bias = None
            if self.geom_mode == "graph_decay":
                assert alpha_f32 is not None and safe_dist is not None and finite_mask is not None
                bias = -(alpha_f32.view(1, self.n_heads, 1, 1) * safe_dist.view(1, 1, seq_len, seq_len))
                if not bool(finite_mask.all().item()):
                    bias = bias.masked_fill(~finite_mask.view(1, 1, seq_len, seq_len), float("-inf"))
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
                if bias is not None:
                    scores = scores + bias
                if safe_key_valid is not None:
                    scores = scores.masked_fill(~safe_key_valid, float("-inf"))
                if self.agg_mode == "zero_sink":
                    row_max = torch.maximum(scores.detach().amax(dim=-1, keepdim=True), scores.new_zeros(()))
                    w = torch.exp(scores - row_max)
                    denom = torch.exp(-row_max) + w.sum(dim=-1, keepdim=True)
                    out = torch.matmul(w / denom, v.float()).to(dtype=v.dtype)
                else:
                    with torch.no_grad():
                        self.last_max_score = float(scores.max().item())
                        self.last_cap_frac = float((scores > 15.0).float().mean().item())
                    w = torch.exp(scores.clamp(max=15.0))
                    if safe_key_valid is not None:
                        w = w.masked_fill(~safe_key_valid, 0.0)
                    denom = float(self.sum_scale) if self.agg_mode == "fixed_sum" else math.sqrt(float(seq_len))
                    out = (torch.matmul(w, v.float()) / denom).to(dtype=v.dtype)

        out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        if self.v_dwconv is not None:
            if mask_cells is None and triton_backbone_available(out):
                out = fused_dwconv3x3_nlc_add(
                    v_seq,
                    self.v_dwconv.weight,
                    out,
                    rows=self.rows,
                    cols=self.cols,
                    cell_start=cell_start,
                )
            else:
                v_cells_seq = v_seq.reshape(bsz, seq_len, self.d_model)[:, cell_start:cell_end, :]
                if mask_cells is not None:
                    v_cells_seq = torch.where(mask_cells, v_cells_seq, v_cells_seq.new_zeros(()))
                v_cells = (
                    v_cells_seq
                    .transpose(1, 2)
                    .contiguous()
                    .view(bsz, self.d_model, self.rows, self.cols)
                )
                dw_cells = self.v_dwconv(v_cells).flatten(2).transpose(1, 2).to(dtype=out.dtype)
                if mask_cells is None:
                    n_suf = seq_len - cell_end
                    if cell_start > 0 or n_suf > 0:
                        dw_cells = F.pad(dw_cells, (0, 0, cell_start, n_suf))
                    out = out + dw_cells
                else:
                    out_cells = out[:, cell_start:cell_end, :] + dw_cells
                    if cell_start > 0 or cell_end < seq_len:
                        out = torch.cat([out[:, :cell_start, :], out_cells, out[:, cell_end:, :]], dim=1)
                    else:
                        out = out_cells
        out = self.proj(out)
        if mask_cells is not None:
            out_cells = torch.where(mask_cells, out[:, cell_start:cell_end, :], out.new_zeros(()))
            if cell_start > 0 or cell_end < seq_len:
                parts_out = []
                if cell_start > 0:
                    parts_out.append(out[:, :cell_start, :])
                parts_out.append(out_cells)
                if cell_end < seq_len:
                    parts_out.append(out[:, cell_end:, :])
                out = torch.cat(parts_out, dim=1)
            else:
                out = out_cells
        return out


def _build_ray_tables(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Precompute packed 4-axis line gather/scatter tables, masks, and LTI distance matrices."""
    lines: list[tuple[int, list[int]]] = []
    for r in range(rows):
        lines.append((0, [r * cols + c for c in range(cols)]))
    for c in range(cols):
        lines.append((1, [r * cols + c for r in range(rows)]))
    for diff in range(-(cols - 1), rows):
        cells = [r * cols + (r - diff) for r in range(rows) if 0 <= (r - diff) < cols]
        lines.append((2, cells))
    for s in range(rows + cols - 1):
        cells = [r * cols + (s - r) for r in range(rows) if 0 <= (s - r) < cols]
        lines.append((3, cells))

    n_cells = rows * cols
    n_lines = len(lines)
    max_len = max(rows, cols)

    gather_flat = torch.full((n_lines, max_len), 4 * n_cells, dtype=torch.long)
    valid_mask = torch.zeros((n_lines, max_len), dtype=torch.bool)
    scatter_idx = torch.full((4, n_cells), -1, dtype=torch.long)
    line_axis = torch.empty((n_lines,), dtype=torch.long)

    for m, (ax, cells) in enumerate(lines):
        line_axis[m] = ax
        for l_idx, sq in enumerate(cells):
            gather_flat[m, l_idx] = ax * n_cells + sq
            valid_mask[m, l_idx] = True
            scatter_idx[ax, sq] = m * max_len + l_idx

    if not bool((scatter_idx >= 0).all().item()):
        raise RuntimeError(f"Bijection failed building packed ray tables for {rows}x{cols}")

    idx = torch.arange(max_len, dtype=torch.long)
    s_lt_t = idx[None, :] < idx[:, None]  # [t, s] with s < t (forward)
    s_gt_t = idx[None, :] > idx[:, None]  # [t, s] with s > t (backward)
    valid_pair = valid_mask[:, :, None] & valid_mask[:, None, :]
    strict_lower = valid_pair & s_lt_t.unsqueeze(0)
    strict_upper = valid_pair & s_gt_t.unsqueeze(0)
    dist_f = (idx[:, None] - idx[None, :] - 1).clamp(min=0).to(torch.float32)
    dist_b = (idx[None, :] - idx[:, None] - 1).clamp(min=0).to(torch.float32)
    return gather_flat, scatter_idx, strict_lower, strict_upper, line_axis, dist_f, dist_b, n_lines, max_len


def _ray_scan_core(
    v_lin: torch.Tensor,
    x_eff: torch.Tensor,
    w_a: nn.Linear | None,
    a_bias: torch.Tensor | None,
    ray_meta: torch.Tensor,
    ray_dir_ids: torch.Tensor,
    gather_flat_idx: torch.Tensor,
    scatter_idx: torch.Tensor,
    strict_lower: torch.Tensor,
    strict_upper: torch.Tensor,
    line_axis: torch.Tensor,
    dist_f: torch.Tensor,
    dist_b: torch.Tensor,
    *,
    rows: int,
    cols: int,
    n_gate_groups: int,
    c_per_group: int,
    n_lines: int,
    max_len: int,
    static_decay: bool,
    use_triton: bool | None,
    mask_cells: torch.Tensor | None,
    precomputed_gate_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shared 8-direction RayScan execution (Triton CUDA fast path + FP32/FP64 fallback)."""
    bsz, n_cells, d_model = v_lin.shape
    g = int(n_gate_groups)
    c_g = int(c_per_group)
    if mask_cells is not None:
        v_lin = torch.where(mask_cells, v_lin, v_lin.new_zeros(()))

    run_triton = (
        False
        if mask_cells is not None
        else (
            (bool(use_triton) and triton_ray_scan_available(v_lin, c_g))
            if use_triton is not None
            else triton_ray_scan_available(v_lin, c_g)
        )
    )
    gate_logits = (
        None
        if static_decay
        else (precomputed_gate_logits if precomputed_gate_logits is not None else w_a(x_eff))
    )
    if run_triton:
        if static_decay:
            assert a_bias is not None
            a = torch.sigmoid(a_bias.float()).view(8, g)
        else:
            assert w_a is not None
            a = torch.sigmoid(gate_logits.float()).view(bsz, rows, cols, 8, g)
        y_cells = ray_scan_triton(
            v_lin,
            a,
            ray_meta,
            ray_dir_ids,
            rows=rows,
            cols=cols,
            n_gate_groups=g,
            c_per_group=c_g,
            static_decay=static_decay,
        )
        return y_cells.to(dtype=v_lin.dtype)

    v = v_lin.view(bsz, n_cells, 4, 2, g, c_g)
    v_flat = v.transpose(1, 2).contiguous().view(bsz, 4 * n_cells, 2, g, c_g)
    v_pad = torch.cat([v_flat, v_flat.new_zeros((bsz, 1, 2, g, c_g))], dim=1)
    v_lines = v_pad[:, gather_flat_idx]  # (B, M, L, 2, G, c_g)

    mask_pair_eff: torch.Tensor | None = None
    m_lines: torch.Tensor | None = None
    if mask_cells is not None:
        m_cells_2d = mask_cells.squeeze(-1)  # (B, N)
        m_flat = m_cells_2d.unsqueeze(1).expand(bsz, 4, n_cells).contiguous().view(bsz, 4 * n_cells)
        m_pad = torch.cat([m_flat, m_flat.new_zeros((bsz, 1))], dim=1)
        m_lines = m_pad[:, gather_flat_idx]  # (B, M, L)
        mask_pair_eff = m_lines[:, :, :, None] & m_lines[:, :, None, :]

    work_dtype = torch.float64 if v_lin.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=v_lin.device.type, enabled=False):
        if static_decay:
            assert a_bias is not None
            log_a = F.logsigmoid(a_bias.to(work_dtype)).view(4, 2, g)
            la_l = log_a[line_axis]  # (M, 2, G)
            if mask_pair_eff is None:
                w_f = torch.exp(
                    (la_l[:, 0, :, None, None] * dist_f.to(work_dtype)).masked_fill(
                        ~strict_lower[:, None, :, :], float("-inf")
                    )
                )
                w_b = torch.exp(
                    (la_l[:, 1, :, None, None] * dist_b.to(work_dtype)).masked_fill(
                        ~strict_upper[:, None, :, :], float("-inf")
                    )
                )
                w_both = torch.stack([w_f, w_b], dim=1).unsqueeze(0)  # (1, M, 2, G, L, L)
            else:
                assert m_lines is not None
                strict_l = strict_lower.unsqueeze(0) & mask_pair_eff
                strict_u = strict_upper.unsqueeze(0) & mask_pair_eff
                m_line_f = m_lines.to(work_dtype)
                cs = torch.cumsum(m_line_f, dim=2)
                dist_eff_f = (cs[:, :, :, None] - cs[:, :, None, :] - 1.0).clamp(min=0.0)
                dist_eff_b = (cs[:, :, None, :] - cs[:, :, :, None] - 1.0).clamp(min=0.0)
                w_f = torch.exp(
                    (la_l[None, :, 0, :, None, None] * dist_eff_f[:, :, None, :, :]).masked_fill(
                        ~strict_l[:, :, None, :, :], float("-inf")
                    )
                )
                w_b = torch.exp(
                    (la_l[None, :, 1, :, None, None] * dist_eff_b[:, :, None, :, :]).masked_fill(
                        ~strict_u[:, :, None, :, :], float("-inf")
                    )
                )
                w_both = torch.stack([w_f, w_b], dim=2)  # (B, M, 2, G, L, L)
        else:
            assert w_a is not None
            z = gate_logits.view(bsz, n_cells, 4, 2, g)
            log_a = F.logsigmoid(z.to(work_dtype))
            if mask_cells is not None:
                log_a = torch.where(mask_cells.view(bsz, n_cells, 1, 1, 1), log_a, log_a.new_zeros(()))
            la_flat = log_a.transpose(1, 2).contiguous().view(bsz, 4 * n_cells, 2, g)
            la_pad = torch.cat([la_flat, la_flat.new_zeros((bsz, 1, 2, g))], dim=1)
            la_lines = la_pad[:, gather_flat_idx]  # (B, M, L, 2, G)

            if mask_pair_eff is None:
                sl_mask = strict_lower.unsqueeze(0).unsqueeze(-1)
                su_mask = strict_upper.unsqueeze(0).unsqueeze(-1)
            else:
                sl_mask = (strict_lower.unsqueeze(0) & mask_pair_eff).unsqueeze(-1)
                su_mask = (strict_upper.unsqueeze(0) & mask_pair_eff).unsqueeze(-1)

            la_f = la_lines[..., 0, :]
            p_f = torch.cumsum(la_f, dim=2)
            p_f_prev = F.pad(p_f[:, :, :-1, :], (0, 0, 1, 0))
            diff_f = p_f_prev[:, :, :, None, :] - p_f[:, :, None, :, :]
            w_f = torch.exp(diff_f.masked_fill(~sl_mask, float("-inf"))).permute(0, 1, 4, 2, 3)

            la_b = la_lines[..., 1, :]
            p_b = torch.cumsum(la_b, dim=2)
            p_b_prev = F.pad(p_b[:, :, :-1, :], (0, 0, 1, 0))
            diff_b = p_b_prev[:, :, None, :, :] - p_b[:, :, :, None, :]
            w_b = torch.exp(diff_b.masked_fill(~su_mask, float("-inf"))).permute(0, 1, 4, 2, 3)

            w_both = torch.stack([w_f, w_b], dim=2)  # (B, M, 2, G, L, L)

        v_perm = v_lines.to(work_dtype).permute(0, 1, 3, 4, 2, 5)  # (B, M, 2, G, L, c_g)
        y_lines = torch.matmul(w_both, v_perm)  # (B, M, 2, G, L, c_g)

        y_flat = y_lines.permute(0, 1, 4, 2, 3, 5).contiguous().view(bsz, n_lines * max_len, 2, g, c_g)
        y_cells = y_flat[:, scatter_idx].transpose(1, 2).contiguous().view(bsz, n_cells, d_model)
    return y_cells.to(dtype=v_lin.dtype)


def _build_neighbor_tables(
    rows: int,
    cols: int,
    dirs: tuple[tuple[int, int], ...],
    opp: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute 8-neighbor gather indices `(8, N)`, validity `(N, 8)`, and opposite direction map."""
    n_cells = int(rows) * int(cols)
    nbr_idx = torch.empty((8, n_cells), dtype=torch.long)
    nbr_valid = torch.zeros((8, n_cells), dtype=torch.bool)
    for d_idx, (dr, dc) in enumerate(dirs):
        for r in range(rows):
            for c in range(cols):
                sq = r * cols + c
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    nbr_idx[d_idx, sq] = nr * cols + nc
                    nbr_valid[d_idx, sq] = True
                else:
                    nbr_idx[d_idx, sq] = sq
    return nbr_idx, nbr_valid.t(), torch.tensor(opp, dtype=torch.long)


def _neighbor_diffuse_core(
    v_lin: torch.Tensor,
    x_eff: torch.Tensor,
    w_a: nn.Linear,
    nbr_idx: torch.Tensor,
    nbr_valid: torch.Tensor,
    opp_idx: torch.Tensor,
    *,
    n_gate_groups: int,
    c_per_group: int,
    mask_cells: torch.Tensor | None,
    w_q: nn.Linear | None = None,
    gate_mode: str = "additive",
    gate_rank: int = 4,
) -> torch.Tensor:
    """Shared symmetric 8-neighbor 1-hop diffusion step."""
    bsz, n_cells, d_model = v_lin.shape
    g = int(n_gate_groups)
    c_g = int(c_per_group)
    work_dtype = torch.float64 if x_eff.dtype == torch.float64 else torch.float32
    v = v_lin.view(bsz, n_cells, 8, g, c_g)
    z = w_a(x_eff).view(bsz, n_cells, 8, g).to(dtype=work_dtype)

    v_dir = v.permute(0, 2, 1, 3, 4)  # (B, 8, N, G, c_g)
    d_arange = torch.arange(8, device=v_lin.device)[:, None]
    v_nbr = v_dir[:, d_arange, nbr_idx].permute(0, 2, 1, 3, 4)

    z_opp = z[:, :, opp_idx, :].permute(0, 2, 1, 3)
    z_nbr = z_opp[:, d_arange, nbr_idx].permute(0, 2, 1, 3)
    logits = z + z_nbr
    if gate_mode == "bilinear":
        assert w_q is not None
        r = int(gate_rank)
        q = w_q(x_eff).view(bsz, n_cells, 8, g, r).to(dtype=work_dtype)
        q_opp = q[:, :, opp_idx, :, :].permute(0, 2, 1, 3, 4)
        q_nbr = q_opp[:, d_arange, nbr_idx].permute(0, 2, 1, 3, 4)
        logits = logits + (q * q_nbr).sum(dim=-1) * (1.0 / math.sqrt(float(r)))

    if mask_cells is None:
        p = torch.sigmoid(logits) * nbr_valid.to(dtype=work_dtype).unsqueeze(0).unsqueeze(-1)
    else:
        m2 = mask_cells.squeeze(-1)
        eff_valid = nbr_valid.unsqueeze(0) & m2.unsqueeze(-1) & m2[:, nbr_idx].transpose(1, 2)
        p = torch.sigmoid(logits) * eff_valid.to(dtype=work_dtype).unsqueeze(-1)
    p5 = p.unsqueeze(-1).to(dtype=v.dtype)
    return ((1.0 - p5) * v + p5 * v_nbr).reshape(bsz, n_cells, d_model)


class AxialLoSAttention2D(nn.Module):
    """Hardware-aligned 4-axis 1D Line-of-Sight + single-screen resonance attention (zero [N,N] HBM).

    Combines Pre-RoPE QK-Norm + 2D RoPE along the 4 board axes (`H, V, Diag, AntiDiag`) with:
      - Directional log-transmittance decay `dE` (`logsigmoid` accumulation along intermediate cells),
      - Single-screen resonance `gamma * O * exp(-O)` (`occ in (0, 1)`, zero-init `gamma`),
      - Zero-init 1-hop neighbor bias `nu` and learnable per-head axis weights `softmax(axis_logits)`.
    At initialization (`w_gate=theta_ell=gamma=nu=0`), LoS biases are identically zero.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rows: int,
        cols: int,
        *,
        geom_mode: str = "rope_2d",
        use_triton: bool | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        d_head = d_model // n_heads
        if d_head % 2 != 0:
            raise ValueError(f"d_head={d_head} must be even for 2D RoPE")
        if geom_mode not in ("rope_2d", "none"):
            geom_mode = "rope_2d"
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.n_pairs = self.d_head // 2
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_cells = self.rows * self.cols
        self.geom_mode = str(geom_mode)
        self.use_triton = use_triton

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

        if self.geom_mode == "rope_2d":
            freqs = torch.empty((self.n_heads, self.n_pairs, 2), dtype=torch.float32)
            mags = torch.exp(torch.linspace(math.log(0.25), math.log(math.pi), self.n_pairs, dtype=torch.float32))
            golden = math.pi * 0.6180339887498949
            pair_ids = torch.arange(self.n_pairs, dtype=torch.float32)
            for h in range(self.n_heads):
                thetas = (h * (math.pi / self.n_heads) + pair_ids * golden) % math.pi
                freqs[h, :, 0] = mags * torch.cos(thetas)
                freqs[h, :, 1] = mags * torch.sin(thetas)
            self.freqs = nn.Parameter(freqs)
            rr = (torch.arange(self.rows, dtype=torch.float32) - 0.5 * (self.rows - 1))[:, None].expand(self.rows, self.cols).reshape(-1)
            cc = (torch.arange(self.cols, dtype=torch.float32) - 0.5 * (self.cols - 1))[None, :].expand(self.rows, self.cols).reshape(-1)
            self.register_buffer("cell_coords", torch.stack([rr, cc], dim=-1), persistent=False)
        else:
            self.freqs = None

        self.w_gate = nn.Linear(self.d_model, self.n_heads * 16, bias=False)
        nn.init.zeros_(self.w_gate.weight)
        mark_adamw(self.w_gate)

        self.theta_ell = nn.Parameter(torch.zeros((self.n_heads, 4, 2), dtype=torch.float32))
        self.theta_occ = nn.Parameter(torch.zeros((self.n_heads, 4, 2), dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros((self.n_heads, 4, 2), dtype=torch.float32))
        self.nu = nn.Parameter(torch.zeros((self.n_heads, 4, 2), dtype=torch.float32))
        self.axis_logits = nn.Parameter(torch.zeros((self.n_heads, 4), dtype=torch.float32))

        line_cells, line_lens, line_axis = build_los_line_tables(self.rows, self.cols)
        self.max_len = int(line_cells.shape[1])
        self.register_buffer("line_cells", line_cells, persistent=False)
        self.register_buffer("line_lens", line_lens, persistent=False)
        self.register_buffer("line_axis", line_axis, persistent=False)

    def _rotate_cells(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phases = torch.einsum("nd,hpd->hnp", self.cell_coords.float(), self.freqs.float())
        cos = phases.cos().to(dtype=q.dtype).unsqueeze(0)
        sin = phases.sin().to(dtype=q.dtype).unsqueeze(0)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        return (
            torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1),
            torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1),
        )

    def forward(self, x: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_cells, _ = x.shape
        if n_cells != self.n_cells:
            raise ValueError(f"AxialLoSAttention2D expected n_cells={self.n_cells}, got {n_cells}")
        mask_cells: torch.Tensor | None = None
        x_in = x
        if valid_cell_mask is not None:
            mask_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, n_cells, x.device)
            x_in = torch.where(mask_cells, x, x.new_zeros(()))

        qkv = self.qkv(x_in).view(bsz, n_cells, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q.transpose(1, 2))
        k = self.k_norm(k.transpose(1, 2))
        v = v.transpose(1, 2)
        if self.freqs is not None:
            q, k = self._rotate_cells(q, k)

        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        g = (
            self.w_gate(x_in)
            .to(dtype=work_dt)
            .view(bsz, n_cells, self.n_heads, 2, 4, 2)
            .permute(0, 2, 1, 3, 4, 5)
        )
        raw_ell, raw_occ = g.unbind(dim=3)
        t0 = math.log(9.0)
        base_logsig = math.log(0.9)
        ell = F.logsigmoid(t0 + self.theta_ell.to(dtype=work_dt)[None, :, None, :, :] + raw_ell) - base_logsig
        occ = torch.sigmoid(-2.0 + self.theta_occ.to(dtype=work_dt)[None, :, None, :, :] + raw_occ)
        gam = self.gamma.to(dtype=work_dt)
        nu = self.nu.to(dtype=work_dt)

        if self.use_triton is None:
            want_triton = triton_los_attn_available(q, self.max_len, self.d_head) and (mask_cells is None)
        else:
            want_triton = bool(self.use_triton) and triton_los_attn_available(q, self.max_len, self.d_head) and (mask_cells is None)

        if want_triton:
            o_axes = axial_los_attn_triton(
                q, k, v, ell, occ, gam, nu,
                self.line_cells, self.line_lens, self.line_axis,
            )
        else:
            o_axes = axial_los_attn_ref(
                q, k, v, ell, occ, gam, nu,
                self.line_cells, self.line_lens, self.line_axis,
                mask_cells=(mask_cells.squeeze(-1) if mask_cells is not None else None),
            )

        w_ax = torch.softmax(self.axis_logits.to(dtype=o_axes.dtype), dim=-1)
        o = (o_axes * w_ax.t().view(1, 4, self.n_heads, 1, 1)).sum(dim=1)
        out = self.proj(o.transpose(1, 2).contiguous().view(bsz, n_cells, self.d_model))
        if mask_cells is not None:
            out = torch.where(mask_cells, out, out.new_zeros(()))
        return out


class PackedRayScan2D(nn.Module):
    """Packed O(N*L*d) 8-direction content-gated (or static LTI) ray scan with CUDA Triton fast path."""

    def __init__(
        self,
        d_model: int,
        rows: int,
        cols: int,
        *,
        n_gate_groups: int = 2,
        static_decay: bool = False,
        use_triton: bool | None = None,
    ) -> None:
        super().__init__()
        divisor = 8 * int(n_gate_groups)
        if d_model % divisor != 0:
            raise ValueError(f"d_model={d_model} must be divisible by 8 * n_gate_groups={divisor}")
        self.d_model = int(d_model)
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_cells = self.rows * self.cols
        self.n_gate_groups = int(n_gate_groups)
        self.c_per_group = self.d_model // divisor
        self.static_decay = bool(static_decay)
        self.use_triton = use_triton

        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        init_bias = math.log(0.9 / 0.1)
        if self.static_decay:
            self.a_bias = nn.Parameter(torch.full((divisor,), init_bias))
        else:
            self.w_a = nn.Linear(self.d_model, divisor, bias=True)
            mark_adamw(self.w_a)
            nn.init.zeros_(self.w_a.weight)
            nn.init.constant_(self.w_a.bias, init_bias)

        gather_flat, scatter_idx, strict_lower, strict_upper, line_axis, dist_f, dist_b, n_lines, max_len = _build_ray_tables(self.rows, self.cols)
        ray_meta, ray_dir_ids = build_ray_meta(self.rows, self.cols)
        self.n_lines = n_lines
        self.max_len = max_len
        self.register_buffer("gather_flat_idx", gather_flat, persistent=False)
        self.register_buffer("scatter_idx", scatter_idx, persistent=False)
        self.register_buffer("strict_lower", strict_lower, persistent=False)
        self.register_buffer("strict_upper", strict_upper, persistent=False)
        self.register_buffer("line_axis", line_axis, persistent=False)
        self.register_buffer("dist_f", dist_f, persistent=False)
        self.register_buffer("dist_b", dist_b, persistent=False)
        self.register_buffer("ray_meta", ray_meta, persistent=False)
        self.register_buffer("ray_dir_ids", ray_dir_ids, persistent=False)

    def forward(self, x: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_cells, d_model = x.shape
        if n_cells != self.n_cells or d_model != self.d_model:
            raise ValueError(f"PackedRayScan2D expected (*, {self.n_cells}, {self.d_model}), got {tuple(x.shape)}")

        mask_cells: torch.Tensor | None = None
        x_eff = x
        if valid_cell_mask is not None:
            mask_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, n_cells, x.device)
            x_eff = torch.where(mask_cells, x, x.new_zeros(()))

        v_lin = self.v_proj(x_eff)
        g_lin = self.out_gate(x_eff)
        gate_logits = None if (self.static_decay or mask_cells is not None) else self.w_a(x_eff)

        y_cells = _ray_scan_core(
            v_lin,
            x_eff,
            None if self.static_decay else self.w_a,
            self.a_bias if self.static_decay else None,
            self.ray_meta,
            self.ray_dir_ids,
            self.gather_flat_idx,
            self.scatter_idx,
            self.strict_lower,
            self.strict_upper,
            self.line_axis,
            self.dist_f,
            self.dist_b,
            rows=self.rows,
            cols=self.cols,
            n_gate_groups=self.n_gate_groups,
            c_per_group=self.c_per_group,
            n_lines=self.n_lines,
            max_len=self.max_len,
            static_decay=self.static_decay,
            use_triton=self.use_triton,
            mask_cells=mask_cells,
            precomputed_gate_logits=gate_logits,
        )
        out = self.o_proj(y_cells.to(dtype=x.dtype) * F.silu(g_lin))
        if mask_cells is not None:
            out = torch.where(mask_cells, out, out.new_zeros(()))
        return out


def _ray_scan2_core(
    v_lin: torch.Tensor,
    x_eff: torch.Tensor,
    w_gates: nn.Linear,
    ray_meta: torch.Tensor,
    *,
    rows: int,
    cols: int,
    n_gate_groups: int,
    c_per_group: int,
    use_triton: bool | None = None,
    mask_cells: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shared O(N*L*d) 2-state 8-direction scan over split half-channels (v0, v1)."""
    bsz, n_cells, d_tot = v_lin.shape
    c_half = 8 * int(n_gate_groups) * int(c_per_group)
    if d_tot != 2 * c_half:
        raise ValueError(f"_ray_scan2_core expected v_lin last dim {2 * c_half}, got {d_tot}")
    v0, v1 = v_lin.view(bsz, n_cells, 2, c_half).unbind(dim=2)
    gates_dtype = torch.float64 if v_lin.dtype == torch.float64 else torch.float32
    # Evaluate gate linear + sigmoid in FP32/FP64 so large initial logit biases do not quantize small deltas in BF16.
    with torch.amp.autocast(device_type=v_lin.device.type, enabled=False):
        w_g = w_gates.weight.to(dtype=gates_dtype)
        b_g = w_gates.bias.to(dtype=gates_dtype) if w_gates.bias is not None else None
        gate_logits = F.linear(x_eff.to(dtype=gates_dtype), w_g, b_g)
        gates = torch.sigmoid(gate_logits).view(bsz, n_cells, 3, 8 * int(n_gate_groups))
    a0, a1, gam = gates.unbind(dim=2)
    if mask_cells is not None:
        m_cell_b = mask_cells
        v0 = torch.where(m_cell_b, v0, v0.new_zeros(()))
        v1 = torch.where(m_cell_b, v1, v1.new_zeros(()))
        a0 = torch.where(m_cell_b, a0, a0.new_zeros(()))
        a1 = torch.where(m_cell_b, a1, a1.new_zeros(()))
        gam = torch.where(m_cell_b, gam, gam.new_zeros(()))
    if use_triton is None:
        want_triton = triton_ray_scan_available(v0, c_per_group)
    else:
        want_triton = bool(use_triton) and triton_ray_scan_available(v0, c_per_group)
    if want_triton:
        y0, y1 = ray_scan2_triton(
            v0,
            v1,
            a0,
            a1,
            gam,
            ray_meta,
            rows=rows,
            cols=cols,
            n_gate_groups=n_gate_groups,
            c_per_group=c_per_group,
        )
    else:
        y0, y1 = ray_scan2_ref(
            v0,
            v1,
            a0,
            a1,
            gam,
            ray_meta,
            rows=rows,
            cols=cols,
            n_gate_groups=n_gate_groups,
            c_per_group=c_per_group,
        )
    return torch.cat([y0, y1], dim=-1)


class PackedTwoStateRayScan2D(nn.Module):
    """Gate-free O(N*L*d) 2-state 8-direction scan unifying 1-hop diffusion, ray LOS, and single-screen jump."""

    def __init__(
        self,
        d_model: int,
        rows: int,
        cols: int,
        *,
        n_gate_groups: int = 2,
        use_triton: bool | None = None,
    ) -> None:
        super().__init__()
        if int(d_model) % 16 != 0:
            raise ValueError(f"PackedTwoStateRayScan2D requires d_model divisible by 16, got {d_model}")
        c_half = int(d_model) // 2
        eff_groups = int(n_gate_groups)
        if eff_groups < 1:
            raise ValueError(f"n_gate_groups must be >= 1, got {n_gate_groups}")
        divisor = 8 * eff_groups
        if int(d_model) % (2 * divisor) != 0:
            raise ValueError(
                f"PackedTwoStateRayScan2D requires d_model divisible by {2 * divisor} "
                f"(2 * 8 * n_gate_groups={eff_groups}), got d_model={d_model}"
            )
        self.d_model = int(d_model)
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_cells = self.rows * self.cols
        self.n_gate_groups = eff_groups
        self.c_per_group = c_half // divisor
        self.use_triton = use_triton

        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.w_gates = nn.Linear(self.d_model, 3 * 8 * self.n_gate_groups, bias=True)
        mark_adamw(self.w_gates)
        nn.init.zeros_(self.w_gates.weight)
        with torch.no_grad():
            b = self.w_gates.bias.view(3, 8, self.n_gate_groups)
            if self.n_gate_groups >= 2:
                b[0, :, 0].fill_(math.log(0.05 / 0.95))
                b[0, :, 1:].fill_(math.log(0.90 / 0.10))
            else:
                b[0].fill_(math.log(0.85 / 0.15))
            b[1].fill_(math.log(0.90 / 0.10))
            b[2].zero_()

        ray_meta, _ = build_ray_meta(self.rows, self.cols)
        self.register_buffer("ray_meta", ray_meta, persistent=False)

    def forward(self, x: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_cells, _ = x.shape
        mask_cells: torch.Tensor | None = None
        x_eff = x
        if valid_cell_mask is not None:
            mask_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, n_cells, x.device)
            x_eff = torch.where(mask_cells, x, x.new_zeros(()))
        if mask_cells is None:
            v_lin, g_raw = F.linear(
                x_eff, torch.cat([self.v_proj.weight, self.out_gate.weight], dim=0),
            ).chunk(2, dim=-1)
        else:
            v_lin = self.v_proj(x_eff)
            g_raw = self.out_gate(x_eff)
        y = _ray_scan2_core(
            v_lin,
            x_eff,
            self.w_gates,
            self.ray_meta,
            rows=self.rows,
            cols=self.cols,
            n_gate_groups=self.n_gate_groups,
            c_per_group=self.c_per_group,
            use_triton=self.use_triton,
            mask_cells=mask_cells,
        )
        g_out = F.silu(g_raw)
        out = self.o_proj(y.to(dtype=g_out.dtype) * g_out)
        if mask_cells is not None:
            out = torch.where(mask_cells, out, out.new_zeros(()))
        return out


class NeighborDiffusion2D(nn.Module):
    """Iso-parameter (additive or symmetric bilinear) 8-neighbor diffusion: p=sig(gate), (1-p)v_i+p*v_j."""

    _DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))
    _OPP = (1, 0, 3, 2, 5, 4, 7, 6)

    def __init__(
        self,
        d_model: int,
        rows: int,
        cols: int,
        *,
        n_gate_groups: int = 2,
        gate_mode: str = "additive",
        gate_rank: int = 4,
        zero_init_out: bool = False,
    ) -> None:
        super().__init__()
        divisor = 8 * int(n_gate_groups)
        if d_model % divisor != 0:
            raise ValueError(f"d_model={d_model} must be divisible by 8 * n_gate_groups={divisor}")
        if gate_mode not in ("additive", "bilinear"):
            raise ValueError(f"Unsupported NeighborDiffusion2D gate_mode={gate_mode!r}")
        if int(gate_rank) < 1:
            raise ValueError(f"gate_rank must be >= 1, got {gate_rank!r}")
        self.d_model = int(d_model)
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_cells = self.rows * self.cols
        self.n_gate_groups = int(n_gate_groups)
        self.c_per_group = self.d_model // divisor
        self.gate_mode = str(gate_mode)
        self.gate_rank = int(gate_rank)

        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        if bool(zero_init_out):
            nn.init.zeros_(self.o_proj.weight)
        self.w_a = nn.Linear(self.d_model, divisor, bias=True)
        mark_adamw(self.w_a)
        nn.init.zeros_(self.w_a.weight)
        nn.init.zeros_(self.w_a.bias)
        if self.gate_mode == "bilinear":
            self.w_q = nn.Linear(self.d_model, divisor * self.gate_rank, bias=False)
            mark_adamw(self.w_q)
            nn.init.normal_(self.w_q.weight, std=0.1 / math.sqrt(float(self.d_model)))

        nbr_idx, nbr_valid_t, opp_idx = _build_neighbor_tables(self.rows, self.cols, self._DIRS, self._OPP)
        self.register_buffer("nbr_idx", nbr_idx, persistent=False)  # (8, N)
        self.register_buffer("nbr_valid", nbr_valid_t, persistent=False)  # (N, 8)
        self.register_buffer("opp_idx", opp_idx, persistent=False)

    def forward(self, x: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_cells, _ = x.shape
        mask_cells: torch.Tensor | None = None
        x_eff = x
        if valid_cell_mask is not None:
            mask_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, n_cells, x.device)
            x_eff = torch.where(mask_cells, x, x.new_zeros(()))

        if mask_cells is None:
            v_lin, g_raw = F.linear(
                x_eff, torch.cat([self.v_proj.weight, self.out_gate.weight], dim=0),
            ).chunk(2, dim=-1)
        else:
            v_lin = self.v_proj(x_eff)
            g_raw = self.out_gate(x_eff)
        y = _neighbor_diffuse_core(
            v_lin,
            x_eff,
            self.w_a,
            self.nbr_idx,
            self.nbr_valid,
            self.opp_idx,
            n_gate_groups=self.n_gate_groups,
            c_per_group=self.c_per_group,
            mask_cells=mask_cells,
            w_q=(self.w_q if self.gate_mode == "bilinear" else None),
            gate_mode=self.gate_mode,
            gate_rank=self.gate_rank,
        )
        g_out = F.silu(g_raw)
        out = self.o_proj(y.to(dtype=g_out.dtype) * g_out)
        if mask_cells is not None:
            out = torch.where(mask_cells, out, out.new_zeros(()))
        return out


class ChannelSplitDiffRay2D(nn.Module):
    """Gate-free head/channel-split unified spatial mixer: half 1-hop diffusion + half 1-state or 2-state RayScan."""

    def __init__(
        self,
        d_model: int,
        rows: int,
        cols: int,
        *,
        ray_two_state: bool = False,
        use_triton: bool | None = None,
    ) -> None:
        super().__init__()
        if int(d_model) < 16 or int(d_model) % 8 != 0:
            raise ValueError(f"ChannelSplitDiffRay2D requires d_model >= 16 and divisible by 8, got {d_model}")
        self.d_model = int(d_model)
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_cells = self.rows * self.cols
        self.ray_two_state = bool(ray_two_state)
        d_diff = (self.d_model // 16) * 8
        d_ray = self.d_model - d_diff
        if d_diff <= 0 or d_ray <= 0 or (d_ray % 8) != 0:
            raise ValueError(f"Invalid split dimensions for d_model={d_model}: d_diff={d_diff}, d_ray={d_ray}")
        if self.ray_two_state and (d_ray % 16) != 0:
            raise ValueError(f"ChannelSplitDiffRay2D(ray_two_state=True) requires d_ray divisible by 16 (32 for 2 gate groups), got {d_ray}")
        self.d_diff = d_diff
        self.d_ray = d_ray
        self.n_gate_groups_diff = 2 if (d_diff % 16 == 0) else 1
        if self.ray_two_state:
            c_half_ray = d_ray // 2
            self.n_gate_groups_ray = 2 if (c_half_ray % 16 == 0) else 1
            self.c_per_group_ray = c_half_ray // (8 * self.n_gate_groups_ray)
        else:
            self.n_gate_groups_ray = 2 if (d_ray % 16 == 0) else 1
            self.c_per_group_ray = d_ray // (8 * self.n_gate_groups_ray)
        self.c_per_group_diff = d_diff // (8 * self.n_gate_groups_diff)
        self.use_triton = use_triton

        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.w_a_diff = nn.Linear(self.d_model, 8 * self.n_gate_groups_diff, bias=True)
        mark_adamw(self.w_a_diff)
        nn.init.zeros_(self.w_a_diff.weight)
        nn.init.zeros_(self.w_a_diff.bias)

        if self.ray_two_state:
            self.w_a_ray = None
            self.w_gates_ray2 = nn.Linear(self.d_model, 3 * 8 * self.n_gate_groups_ray, bias=True)
            mark_adamw(self.w_gates_ray2)
            nn.init.zeros_(self.w_gates_ray2.weight)
            with torch.no_grad():
                b = self.w_gates_ray2.bias.view(3, 8, self.n_gate_groups_ray)
                b[0].fill_(math.log(0.90 / 0.10))
                b[1].fill_(math.log(0.90 / 0.10))
                b[2].zero_()
        else:
            self.w_gates_ray2 = None
            self.w_a_ray = nn.Linear(self.d_model, 8 * self.n_gate_groups_ray, bias=True)
            mark_adamw(self.w_a_ray)
            nn.init.zeros_(self.w_a_ray.weight)
            nn.init.constant_(self.w_a_ray.bias, math.log(0.9 / 0.1))

        nbr_idx, nbr_valid_t, opp_idx = _build_neighbor_tables(
            self.rows, self.cols, NeighborDiffusion2D._DIRS, NeighborDiffusion2D._OPP
        )
        self.register_buffer("nbr_idx", nbr_idx, persistent=False)
        self.register_buffer("nbr_valid", nbr_valid_t, persistent=False)
        self.register_buffer("opp_idx", opp_idx, persistent=False)

        gather_flat, scatter_idx, strict_lower, strict_upper, line_axis, dist_f, dist_b, n_lines, max_len = _build_ray_tables(self.rows, self.cols)
        ray_meta, ray_dir_ids = build_ray_meta(self.rows, self.cols)
        self.n_lines = n_lines
        self.max_len = max_len
        self.register_buffer("gather_flat_idx", gather_flat, persistent=False)
        self.register_buffer("scatter_idx", scatter_idx, persistent=False)
        self.register_buffer("strict_lower", strict_lower, persistent=False)
        self.register_buffer("strict_upper", strict_upper, persistent=False)
        self.register_buffer("line_axis", line_axis, persistent=False)
        self.register_buffer("dist_f", dist_f, persistent=False)
        self.register_buffer("dist_b", dist_b, persistent=False)
        self.register_buffer("ray_meta", ray_meta, persistent=False)
        self.register_buffer("ray_dir_ids", ray_dir_ids, persistent=False)

    def forward(self, x: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_cells, d_model = x.shape
        if n_cells != self.n_cells or d_model != self.d_model:
            raise ValueError(f"ChannelSplitDiffRay2D expected (*, {self.n_cells}, {self.d_model}), got {tuple(x.shape)}")
        mask_cells: torch.Tensor | None = None
        x_eff = x
        if valid_cell_mask is not None:
            mask_cells = _canonical_valid_cell_mask(valid_cell_mask, bsz, n_cells, x.device)
            x_eff = torch.where(mask_cells, x, x.new_zeros(()))

        v_lin = self.v_proj(x_eff)
        v_diff, v_ray = v_lin.split([self.d_diff, self.d_ray], dim=-1)
        y_diff = _neighbor_diffuse_core(
            v_diff,
            x_eff,
            self.w_a_diff,
            self.nbr_idx,
            self.nbr_valid,
            self.opp_idx,
            n_gate_groups=self.n_gate_groups_diff,
            c_per_group=self.c_per_group_diff,
            mask_cells=mask_cells,
        )
        if self.ray_two_state:
            assert self.w_gates_ray2 is not None
            y_ray = _ray_scan2_core(
                v_ray,
                x_eff,
                self.w_gates_ray2,
                self.ray_meta,
                rows=self.rows,
                cols=self.cols,
                n_gate_groups=self.n_gate_groups_ray,
                c_per_group=self.c_per_group_ray,
                use_triton=self.use_triton,
                mask_cells=mask_cells,
            )
        else:
            assert self.w_a_ray is not None
            y_ray = _ray_scan_core(
                v_ray,
                x_eff,
                self.w_a_ray,
                None,
                self.ray_meta,
                self.ray_dir_ids,
                self.gather_flat_idx,
                self.scatter_idx,
                self.strict_lower,
                self.strict_upper,
                self.line_axis,
                self.dist_f,
                self.dist_b,
                rows=self.rows,
                cols=self.cols,
                n_gate_groups=self.n_gate_groups_ray,
                c_per_group=self.c_per_group_ray,
                n_lines=self.n_lines,
                max_len=self.max_len,
                static_decay=False,
                use_triton=self.use_triton,
                mask_cells=mask_cells,
            )
        y_both = torch.cat([y_diff, y_ray], dim=-1)
        g_out = F.silu(self.out_gate(x_eff))
        out = self.o_proj(y_both.to(dtype=g_out.dtype) * g_out)
        if mask_cells is not None:
            out = torch.where(mask_cells, out, out.new_zeros(()))
        return out


class DepthwiseSeparableStem2D(nn.Module):
    """Generic 2D 3x3 depthwise-separable cell stem (zero-init out proj, zero game priors)."""

    def __init__(self, d_model: int, rows: int, cols: int) -> None:
        super().__init__()
        mark_adamw(self)
        self.d_model = int(d_model)
        self.rows = int(rows)
        self.cols = int(cols)
        self.norm = RMSNorm(self.d_model)
        self.dw = nn.Conv2d(
            self.d_model,
            self.d_model,
            kernel_size=3,
            padding=1,
            groups=self.d_model,
            bias=False,
        )
        self.pw = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.zeros_(self.pw.weight)

    def forward(self, cells: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_cells, d_model = cells.shape
        if n_cells != self.rows * self.cols or d_model != self.d_model:
            raise ValueError(
                f"DepthwiseSeparableStem2D expected (*, {self.rows * self.cols}, {self.d_model}), got {tuple(cells.shape)}"
            )
        if valid_cell_mask is None:
            h = self.norm(cells).transpose(1, 2).contiguous().view(bsz, d_model, self.rows, self.cols)
            h = F.silu(self.dw(h)).view(bsz, d_model, n_cells).transpose(1, 2)
            return cells + self.pw(h)
        m3 = _canonical_valid_cell_mask(valid_cell_mask, bsz, n_cells, cells.device)
        cells_eff = torch.where(m3, cells, cells.new_zeros(()))
        h = self.norm(cells_eff).transpose(1, 2).contiguous().view(bsz, d_model, self.rows, self.cols)
        h = F.silu(self.dw(h)).view(bsz, d_model, n_cells).transpose(1, 2)
        h = torch.where(m3, h, h.new_zeros(()))
        out = cells_eff + self.pw(h)
        return torch.where(m3, out, out.new_zeros(()))


class _AutoGateParam(nn.Module):
    """Isolated AdamW-only container holding per-channel `(diff, ray, dense)` gate logits."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mark_adamw(self)
        self.logits = nn.Parameter(torch.zeros(3, int(d_model)))


def _rms_norm_no_affine(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Non-affine FP32 unit-RMS normalization removing per-branch output scale redundancy."""
    xf = x.float()
    if hasattr(F, "rms_norm"):
        return F.rms_norm(xf, (int(xf.shape[-1]),), weight=None, eps=float(eps))
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))


def _canonical_valid_cell_mask(
    valid_cell_mask: torch.Tensor,
    bsz: int,
    n_cells: int,
    device: torch.device,
) -> torch.Tensor:
    """Validate and canonicalize a 1D/2D/3D valid-cell mask into `(bsz, n_cells, 1)` bool on `device`."""
    if not isinstance(valid_cell_mask, torch.Tensor):
        raise TypeError(f"valid_cell_mask must be a torch.Tensor, got {type(valid_cell_mask)!r}")
    if valid_cell_mask.dtype != torch.bool:
        if valid_cell_mask.is_floating_point() and not bool(torch.isfinite(valid_cell_mask).all().item()):
            raise ValueError("valid_cell_mask must be finite when floating-point")
        if not bool(((valid_cell_mask == 0) | (valid_cell_mask == 1)).all().item()):
            raise ValueError("valid_cell_mask must be bool or binary {0, 1}")
    m = valid_cell_mask.to(device=device, dtype=torch.bool)
    if m.ndim == 1 and m.shape[0] == n_cells:
        m = m.view(1, n_cells, 1)
    elif m.ndim == 2 and m.shape[1] == n_cells and m.shape[0] in (1, bsz):
        m = m.unsqueeze(-1)
    elif m.ndim == 3 and m.shape[2] == 1 and m.shape[1] == n_cells and m.shape[0] in (1, bsz):
        pass
    else:
        raise ValueError(
            f"valid_cell_mask shape {tuple(valid_cell_mask.shape)} incompatible with (bsz={bsz}, n_cells={n_cells})"
        )
    return m.expand(bsz, n_cells, 1)


def _board_rms_norm_no_affine(
    x: torch.Tensor,
    valid_cell_mask: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Per-sample FP32 whole-board RMSNorm over `(cells, channels)` preserving spatial contrast."""
    if x.ndim < 3:
        raise ValueError(f"_board_rms_norm_no_affine expected >=3D tensor (..., cells, channels), got {tuple(x.shape)}")
    xf = x.float()
    if valid_cell_mask is None:
        var = xf.pow(2).mean(dim=(-2, -1), keepdim=True)
        return xf * torch.rsqrt(var + float(eps))
    if xf.ndim != 3:
        raise ValueError(
            f"valid_cell_mask requires 3D tensor (bsz, cells, channels), got {tuple(x.shape)}"
        )
    mask_3d = _canonical_valid_cell_mask(valid_cell_mask, int(xf.shape[0]), int(xf.shape[1]), xf.device)
    xf_valid = torch.where(mask_3d, xf, xf.new_zeros(()))
    n_valid_cells = mask_3d.to(dtype=torch.float32).sum(dim=-2, keepdim=True)
    denom = (n_valid_cells * float(xf.shape[-1])).clamp_min(1.0)
    var = xf_valid.pow(2).sum(dim=(-2, -1), keepdim=True) / denom
    return xf_valid * torch.rsqrt(var + float(eps))


class _AutoGateV2Param(nn.Module):
    """Isolated AdamW gate-logit container (dedicated high-LR, WD=0 group) for simplex routing."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mark_adamw(self)
        setattr(self, "_optimizer_subrole", "auto_gate_logits")
        self.scalar_logits = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.channel_logits = nn.Parameter(torch.zeros(3, int(d_model), dtype=torch.float32))


class AutoGatedUnifiedMixer2D(nn.Module):
    """Unified zero-prior spatial mixer: learned per-channel sigmoid gating over (diff, ray, dense)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rows: int,
        cols: int,
        *,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        graph_connectivity: int = 8,
        use_flex_attn: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        n_gate_groups = 2 if (self.d_model % 16 == 0) else 1
        self.diff = NeighborDiffusion2D(
            self.d_model,
            rows,
            cols,
            n_gate_groups=n_gate_groups,
            gate_mode="additive",
        )
        self.ray = PackedRayScan2D(
            self.d_model,
            rows,
            cols,
            n_gate_groups=n_gate_groups,
            static_decay=False,
        )
        self.dense = Mixed2DRoPEAttention(
            self.d_model,
            n_heads,
            rows,
            cols,
            n_prefix=0,
            n_suffix=0,
            geom_mode=geom_mode,
            agg_mode=agg_mode,
            sum_scale=sum_scale,
            zero_init_proj=False,
            graph_connectivity=graph_connectivity,
            use_flex_attn=use_flex_attn,
        )
        self.gate = _AutoGateParam(self.d_model)

    def forward(self, cells: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate.logits).to(dtype=cells.dtype)
        return gates[0] * self.diff(cells) + gates[1] * self.ray(cells) + gates[2] * self.dense(cells)

    @torch.no_grad()
    def gate_summary(self) -> dict[str, float]:
        g = torch.sigmoid(self.gate.logits.detach().float())
        names = ("diff", "ray", "dense")
        out: dict[str, float] = {}
        for idx, nm in enumerate(names):
            row = g[idx]
            out[f"{nm}_mean"] = float(row.mean().item())
            out[f"{nm}_std"] = float(row.std(unbiased=False).item())
            out[f"{nm}_p50"] = float(row.median().item())
        return out


class AutoGatedUnifiedMixer2Dv2(nn.Module):
    """Unified zero-prior spatial mixer v2/v2.3: non-affine RMSNorm (`cell` or `board`) + simplex softmax + gain."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rows: int,
        cols: int,
        *,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        graph_connectivity: int = 8,
        use_flex_attn: bool = False,
        gate_min_floor: float = 0.0,
        fixed_branch: str | None = None,
        norm_mode: str = "cell",
        out_gain_init: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        f = float(gate_min_floor)
        if not (0.0 <= f < (1.0 / 3.0)):
            raise ValueError(f"gate_min_floor must be in [0.0, 1/3), got {gate_min_floor!r}")
        self.gate_min_floor = f
        if fixed_branch is not None and fixed_branch not in ("diff", "ray", "dense"):
            raise ValueError(f"fixed_branch must be None or one of ('diff', 'ray', 'dense'), got {fixed_branch!r}")
        self.fixed_branch = fixed_branch
        if norm_mode not in ("cell", "board"):
            raise ValueError(f"Unsupported norm_mode: {norm_mode!r}; expected 'cell' or 'board'")
        self.norm_mode = str(norm_mode)
        gain_init = float(out_gain_init)
        if not math.isfinite(gain_init) or gain_init <= 0.0:
            raise ValueError(f"out_gain_init must be finite and > 0, got {out_gain_init!r}")
        self.out_gain_init = gain_init
        n_gate_groups = 2 if (self.d_model % 16 == 0) else 1
        self.diff = NeighborDiffusion2D(
            self.d_model,
            rows,
            cols,
            n_gate_groups=n_gate_groups,
            gate_mode="additive",
        )
        self.ray = PackedRayScan2D(
            self.d_model,
            rows,
            cols,
            n_gate_groups=n_gate_groups,
            static_decay=False,
        )
        self.dense = Mixed2DRoPEAttention(
            self.d_model,
            n_heads,
            rows,
            cols,
            n_prefix=0,
            n_suffix=0,
            geom_mode=geom_mode,
            agg_mode=agg_mode,
            sum_scale=sum_scale,
            zero_init_proj=False,
            graph_connectivity=graph_connectivity,
            use_flex_attn=use_flex_attn,
        )
        self.gate = _AutoGateV2Param(self.d_model)
        # v2.3 uses out_gain_init=1.0 (multiplicative identity init), avoiding arbitrary attenuation priors;
        # v2/v2.1/v2.2 and the v2.3a ablation preserve out_gain_init=0.25 for exact backward isolation.
        self.out_gain = nn.Parameter(torch.tensor(self.out_gain_init, dtype=torch.float32))
        if self.fixed_branch is not None:
            self.gate.requires_grad_(False)
            for bname in ("diff", "ray", "dense"):
                if bname != self.fixed_branch:
                    getattr(self, bname).requires_grad_(False)

    def effective_logits(self) -> torch.Tensor:
        c = self.gate.channel_logits.float()
        c_centered = c - c.mean(dim=1, keepdim=True)
        return self.gate.scalar_logits.float().unsqueeze(1) + c_centered

    def effective_weights(self) -> torch.Tensor:
        """Simplex branch weights with optional affine minimum floor preventing branch starvation."""
        if self.fixed_branch is not None:
            w = torch.zeros((3, self.d_model), device=self.out_gain.device, dtype=torch.float32)
            idx = ("diff", "ray", "dense").index(self.fixed_branch)
            w[idx].fill_(1.0)
            return w
        w = torch.softmax(self.effective_logits(), dim=0)
        if self.gate_min_floor > 0.0:
            f = self.gate_min_floor
            w = (1.0 - 3.0 * f) * w + f
        return w

    def normalize_branch_output(
        self,
        branch_out: torch.Tensor,
        valid_cell_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply non-affine branch equalization (`cell` per-token or `board` per-sample whole-board)."""
        if self.norm_mode == "board":
            return _board_rms_norm_no_affine(branch_out, valid_cell_mask=valid_cell_mask, eps=1e-5)
        z = _rms_norm_no_affine(branch_out, eps=1e-5)
        if valid_cell_mask is not None:
            m3 = _canonical_valid_cell_mask(valid_cell_mask, int(z.shape[0]), int(z.shape[1]), z.device)
            z = torch.where(m3, z, z.new_zeros(()))
        return z

    def forward(self, cells: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.fixed_branch is not None:
            branch_mod = getattr(self, self.fixed_branch)
            y = branch_mod(cells) if valid_cell_mask is None else branch_mod(cells, valid_cell_mask=valid_cell_mask)
            z = self.normalize_branch_output(y, valid_cell_mask=valid_cell_mask)
            return (self.out_gain.float() * z).to(dtype=cells.dtype)
        if valid_cell_mask is None:
            z_diff = self.normalize_branch_output(self.diff(cells))
            z_ray = self.normalize_branch_output(self.ray(cells))
            z_dense = self.normalize_branch_output(self.dense(cells))
        else:
            z_diff = self.normalize_branch_output(self.diff(cells, valid_cell_mask=valid_cell_mask), valid_cell_mask=valid_cell_mask)
            z_ray = self.normalize_branch_output(self.ray(cells, valid_cell_mask=valid_cell_mask), valid_cell_mask=valid_cell_mask)
            z_dense = self.normalize_branch_output(self.dense(cells, valid_cell_mask=valid_cell_mask), valid_cell_mask=valid_cell_mask)
        w = self.effective_weights()
        mix = w[0] * z_diff + w[1] * z_ray + w[2] * z_dense
        return (self.out_gain.float() * mix).to(dtype=cells.dtype)

    @torch.no_grad()
    def gate_summary(self) -> dict[str, float]:
        w = self.effective_weights().detach().float()
        if self.fixed_branch is not None:
            sw = torch.zeros((3,), device=w.device, dtype=torch.float32)
            sw[("diff", "ray", "dense").index(self.fixed_branch)] = 1.0
        else:
            sw = torch.softmax(self.gate.scalar_logits.detach().float(), dim=0)
            if self.gate_min_floor > 0.0:
                f = self.gate_min_floor
                sw = (1.0 - 3.0 * f) * sw + f
        c = self.gate.channel_logits.detach().float()
        c_cent = c - c.mean(dim=1, keepdim=True)
        eff_logits = self.gate.scalar_logits.detach().float().unsqueeze(1) + c_cent
        logit_span_max = (
            0.0
            if self.fixed_branch is not None
            else float((eff_logits.max(dim=0).values - eff_logits.min(dim=0).values).max().item())
        )
        near_floor = (w < (float(self.gate_min_floor) + 0.005)).float()
        ent = -(w * w.clamp_min(1e-12).log()).sum(dim=0)
        sat90 = (w.max(dim=0).values > 0.90).float()
        names = ("diff", "ray", "dense")
        out: dict[str, float] = {
            "out_gain": float(self.out_gain.detach().float().item()),
            "out_gain_init": float(self.out_gain_init),
            "board_rms_mode": 1.0 if self.norm_mode == "board" else 0.0,
            "gate_min_floor": float(self.gate_min_floor),
            "fixed_branch_idx": (
                -1.0 if self.fixed_branch is None else float(names.index(self.fixed_branch))
            ),
            "entropy_mean": float(ent.mean().item()),
            "sat90_frac": float(sat90.mean().item()),
            "near_floor_frac": float(near_floor.mean().item()),
            "logit_span_max": logit_span_max,
            "channel_logit_std": 0.0 if self.fixed_branch is not None else float(c_cent.std(unbiased=False).item()),
        }
        q_pts = torch.tensor([0.10, 0.50, 0.90], device=w.device, dtype=w.dtype)
        for idx, nm in enumerate(names):
            row = w[idx]
            q10, q50, q90 = torch.quantile(row, q_pts)
            out[f"{nm}_mean"] = float(row.mean().item())
            out[f"{nm}_std"] = float(row.std(unbiased=False).item())
            out[f"{nm}_p10"] = float(q10.item())
            out[f"{nm}_p50"] = float(q50.item())
            out[f"{nm}_p90"] = float(q90.item())
            out[f"{nm}_scalar_w"] = float(sw[idx].item())
        return out


class _InnerAttnBlock(nn.Module):
    def __init__(
        self,
        d_inner: int,
        n_heads: int,
        rows: int,
        cols: int,
        ffn_hidden: int,
        n_prefix: int,
        n_suffix: int,
        *,
        use_v_dwconv: bool = False,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        graph_connectivity: int = 8,
        use_flex_attn: bool = False,
        zero_init_residual: bool = False,
        gate_min_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_prefix = int(n_prefix)
        self.n_cells = int(rows * cols)
        self.norm1 = RMSNorm(d_inner)
        self.attn = Mixed2DRoPEAttention(
            d_inner, n_heads, rows, cols,
            n_prefix=n_prefix, n_suffix=n_suffix,
            use_v_dwconv=bool(use_v_dwconv),
            geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
            zero_init_proj=zero_init_residual, graph_connectivity=graph_connectivity,
            use_flex_attn=use_flex_attn,
        )
        self.norm2 = RMSNorm(d_inner)
        self.ffn = SwiGLU(d_inner, ffn_hidden, zero_init_w2=zero_init_residual)

    def forward(self, u: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        if valid_cell_mask is None:
            u = u + self.attn(self.norm1(u))
            u = u + self.ffn(self.norm2(u))
            return u
        m3 = _canonical_valid_cell_mask(valid_cell_mask, int(u.shape[0]), self.n_cells, u.device)
        s0 = self.n_prefix
        s1 = s0 + self.n_cells
        cells_eff = torch.where(m3, u[:, s0:s1, :], u.new_zeros(()))
        if u.shape[1] > s1:
            u = torch.cat([u[:, :s0, :], cells_eff, u[:, s1:, :]], dim=1)
        elif s0 > 0:
            u = torch.cat([u[:, :s0, :], cells_eff], dim=1)
        else:
            u = cells_eff
        u = u + self.attn(self.norm1(u), valid_cell_mask=valid_cell_mask)
        u = u + self.ffn(self.norm2(u))
        cells_clean = torch.where(m3, u[:, s0:s1, :], u.new_zeros(()))
        if u.shape[1] > s1:
            return torch.cat([u[:, :s0, :], cells_clean, u[:, s1:, :]], dim=1)
        if s0 > 0:
            return torch.cat([u[:, :s0, :], cells_clean], dim=1)
        return cells_clean


class _Slot2MixerBlock(nn.Module):
    """Slot-2 spatial mixer applied to board cell tokens (or full tokens when `slot2_full_tokens=True`)."""

    def __init__(
        self,
        d_inner: int,
        n_heads: int,
        rows: int,
        cols: int,
        *,
        slot2_kind: str,
        ffn_hidden: int,
        n_prefix: int,
        n_registers: int = 2,
        slot2_full_tokens: bool = False,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        graph_connectivity: int = 8,
        use_flex_attn: bool = False,
        zero_init_residual: bool = False,
        gate_min_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_prefix = int(n_prefix)
        self.n_cells = int(rows * cols)
        self.slot2_full_tokens = bool(slot2_full_tokens)
        if self.slot2_full_tokens and slot2_kind not in ("dense", "dense_dwconv", "dense_diff_bilin"):
            raise ValueError(
                f"slot2_full_tokens=True requires dense/dense_dwconv/dense_diff_bilin slot2_kind, got {slot2_kind!r}"
            )
        self.norm1 = RMSNorm(d_inner)
        self.cell_diff: NeighborDiffusion2D | None = None
        if slot2_kind == "dense":
            self.attn = Mixed2DRoPEAttention(
                d_inner, n_heads, rows, cols,
                n_prefix=(n_prefix if self.slot2_full_tokens else 0),
                n_suffix=(n_registers if self.slot2_full_tokens else 0),
                geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
                zero_init_proj=zero_init_residual, graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
            )
        elif slot2_kind == "dense_dwconv":
            self.attn = Mixed2DRoPEAttention(
                d_inner, n_heads, rows, cols,
                n_prefix=(n_prefix if self.slot2_full_tokens else 0),
                n_suffix=(n_registers if self.slot2_full_tokens else 0),
                use_v_dwconv=True,
                geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
                zero_init_proj=zero_init_residual, graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
            )
        elif slot2_kind == "dense_diff_bilin":
            self.attn = Mixed2DRoPEAttention(
                d_inner, n_heads, rows, cols,
                n_prefix=(n_prefix if self.slot2_full_tokens else 0),
                n_suffix=(n_registers if self.slot2_full_tokens else 0),
                geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
                zero_init_proj=zero_init_residual, graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
            )
            self.cell_diff = NeighborDiffusion2D(d_inner, rows, cols, gate_mode="bilinear", zero_init_out=True)
        elif slot2_kind == "los_attn":
            self.attn = AxialLoSAttention2D(d_inner, n_heads, rows, cols, geom_mode=geom_mode)
        elif slot2_kind == "ray":
            self.attn = PackedRayScan2D(d_inner, rows, cols, static_decay=False)
        elif slot2_kind == "ray_lti":
            self.attn = PackedRayScan2D(d_inner, rows, cols, static_decay=True)
        elif slot2_kind == "diff":
            self.attn = NeighborDiffusion2D(d_inner, rows, cols)
        elif slot2_kind == "diff_bilin":
            self.attn = NeighborDiffusion2D(d_inner, rows, cols, gate_mode="bilinear")
        elif slot2_kind == "ray2":
            self.attn = PackedTwoStateRayScan2D(d_inner, rows, cols)
        elif slot2_kind == "split_diff_ray":
            self.attn = ChannelSplitDiffRay2D(d_inner, rows, cols)
        elif slot2_kind == "split_diff_ray2":
            self.attn = ChannelSplitDiffRay2D(d_inner, rows, cols, ray_two_state=True)
        elif slot2_kind == "auto_gate":
            self.attn = AutoGatedUnifiedMixer2D(
                d_inner,
                n_heads,
                rows,
                cols,
                geom_mode=geom_mode,
                agg_mode=agg_mode,
                sum_scale=sum_scale,
                graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
            )
        elif slot2_kind == "auto_gate_v2":
            self.attn = AutoGatedUnifiedMixer2Dv2(
                d_inner,
                n_heads,
                rows,
                cols,
                geom_mode=geom_mode,
                agg_mode=agg_mode,
                sum_scale=sum_scale,
                graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
                gate_min_floor=gate_min_floor,
            )
        elif slot2_kind == "auto_gate_v2_fixdiff":
            self.attn = AutoGatedUnifiedMixer2Dv2(
                d_inner,
                n_heads,
                rows,
                cols,
                geom_mode=geom_mode,
                agg_mode=agg_mode,
                sum_scale=sum_scale,
                graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
                gate_min_floor=gate_min_floor,
                fixed_branch="diff",
            )
        elif slot2_kind == "auto_gate_v2_3a":
            self.attn = AutoGatedUnifiedMixer2Dv2(
                d_inner,
                n_heads,
                rows,
                cols,
                geom_mode=geom_mode,
                agg_mode=agg_mode,
                sum_scale=sum_scale,
                graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
                gate_min_floor=gate_min_floor,
                norm_mode="board",
                out_gain_init=0.25,
            )
        elif slot2_kind == "auto_gate_v2_3b":
            self.attn = AutoGatedUnifiedMixer2Dv2(
                d_inner,
                n_heads,
                rows,
                cols,
                geom_mode=geom_mode,
                agg_mode=agg_mode,
                sum_scale=sum_scale,
                graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
                gate_min_floor=gate_min_floor,
                norm_mode="cell",
                out_gain_init=1.0,
            )
        elif slot2_kind == "auto_gate_v2_3":
            self.attn = AutoGatedUnifiedMixer2Dv2(
                d_inner,
                n_heads,
                rows,
                cols,
                geom_mode=geom_mode,
                agg_mode=agg_mode,
                sum_scale=sum_scale,
                graph_connectivity=graph_connectivity,
                use_flex_attn=use_flex_attn,
                gate_min_floor=gate_min_floor,
                norm_mode="board",
                out_gain_init=1.0,
            )
        else:
            raise ValueError(f"Unsupported slot2_kind: {slot2_kind!r}")
        self.norm2 = RMSNorm(d_inner)
        self.ffn = SwiGLU(d_inner, ffn_hidden, zero_init_w2=zero_init_residual)

    def forward(self, u: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        if valid_cell_mask is not None:
            m3 = _canonical_valid_cell_mask(valid_cell_mask, int(u.shape[0]), self.n_cells, u.device)
            s0 = self.n_prefix
            s1 = s0 + self.n_cells
            cells_in = torch.where(m3, u[:, s0:s1, :], u.new_zeros(()))
            if u.shape[1] > s1:
                u = torch.cat([u[:, :s0, :], cells_in, u[:, s1:, :]], dim=1)
            else:
                u = torch.cat([u[:, :s0, :], cells_in], dim=1)
        u_norm = self.norm1(u)
        if self.slot2_full_tokens:
            u_attn = self.attn(u_norm) if valid_cell_mask is None else self.attn(u_norm, valid_cell_mask=valid_cell_mask)
            if self.cell_diff is not None:
                s0 = self.n_prefix
                s1 = s0 + self.n_cells
                diff_cells = (
                    self.cell_diff(u_norm[:, s0:s1, :])
                    if valid_cell_mask is None
                    else self.cell_diff(u_norm[:, s0:s1, :], valid_cell_mask=valid_cell_mask)
                )
                u = u + u_attn
                parts = (
                    ([u[:, :s0, :]] if s0 > 0 else [])
                    + [u[:, s0:s1, :] + diff_cells]
                    + ([u[:, s1:, :]] if u.shape[1] > s1 else [])
                )
                u = torch.cat(parts, dim=1)
            else:
                u = u + u_attn
        else:
            s0 = self.n_prefix
            s1 = s0 + self.n_cells
            cells_norm = u_norm[:, s0:s1, :]
            if valid_cell_mask is None:
                cells_mixed = self.attn(cells_norm)
                if self.cell_diff is not None:
                    cells_mixed = cells_mixed + self.cell_diff(cells_norm)
                n_suf = int(u.shape[1]) - s1
                if s0 > 0 or n_suf > 0:
                    cells_mixed = F.pad(cells_mixed, (0, 0, s0, n_suf))
                u = u + cells_mixed
            else:
                cells_mixed = self.attn(cells_norm, valid_cell_mask=valid_cell_mask)
                if self.cell_diff is not None:
                    cells_mixed = cells_mixed + self.cell_diff(cells_norm, valid_cell_mask=valid_cell_mask)
                cells_out = u[:, s0:s1, :] + cells_mixed
                m3 = _canonical_valid_cell_mask(valid_cell_mask, int(u.shape[0]), self.n_cells, u.device)
                cells_out = torch.where(m3, cells_out, cells_out.new_zeros(()))
                if u.shape[1] > s1:
                    u = torch.cat([u[:, :s0, :], cells_out, u[:, s1:, :]], dim=1)
                else:
                    u = torch.cat([u[:, :s0, :], cells_out], dim=1)
        u = u + self.ffn(self.norm2(u))
        if valid_cell_mask is not None:
            m3 = _canonical_valid_cell_mask(valid_cell_mask, int(u.shape[0]), self.n_cells, u.device)
            s0 = self.n_prefix
            s1 = s0 + self.n_cells
            cells_clean = torch.where(m3, u[:, s0:s1, :], u.new_zeros(()))
            if u.shape[1] > s1:
                u = torch.cat([u[:, :s0, :], cells_clean, u[:, s1:, :]], dim=1)
            else:
                u = torch.cat([u[:, :s0, :], cells_clean], dim=1)
        return u


class NestedAdaMod(nn.Module):
    """Zero-init CLS conditioning modulator producing exact 3*d_outer `(g_pre, b_pre, a_post)`."""

    def __init__(self, d_model: int, *, d_cond: int | None = None, normalize_input: bool = False) -> None:
        super().__init__()
        mark_adamw(self)
        in_dim = int(d_cond) if d_cond is not None else int(d_model)
        hid = max(32, min(int(d_model) // 2, 128))
        self.norm = RMSNorm(in_dim) if normalize_input else None
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, 3 * int(d_model))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.norm is not None:
            c = self.norm(c)
        h = F.silu(self.fc1(c))
        g, b, a = self.fc2(h).chunk(3, dim=-1)
        return g.unsqueeze(1), b.unsqueeze(1), a.unsqueeze(1)


class NestedOuterBlock(nn.Module):
    """3-inner NestedBottleneck block (wide d_outer <-> narrow d_inner) with zero-init up projection."""

    def __init__(
        self,
        d_outer: int,
        d_inner: int,
        n_heads: int,
        rows: int,
        cols: int,
        *,
        slot2_kind: str = "dense",
        ffn_slot13: int = 192,
        ffn_slot2: int = 208,
        n_prefix: int = 1,
        n_registers: int = 2,
        slot2_full_tokens: bool = False,
        geom_mode: str = "rope_2d",
        agg_mode: str = "softmax",
        sum_scale: float = 64.0,
        graph_connectivity: int = 8,
        use_flex_attn: bool = False,
        cond_mode: str = "none",
        cond_norm: bool = False,
        gate_min_floor: float = 0.0,
        inner_v_dwconv: bool = False,
    ) -> None:
        super().__init__()
        self.cond_mode = str(cond_mode)
        self.pre_norm = RMSNorm(d_outer)
        self.down_proj = nn.Linear(d_outer, d_inner, bias=False)
        self.inner0 = _InnerAttnBlock(
            d_inner, n_heads, rows, cols, ffn_slot13,
            n_prefix=n_prefix, n_suffix=n_registers,
            use_v_dwconv=bool(inner_v_dwconv),
            geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
            graph_connectivity=graph_connectivity, use_flex_attn=use_flex_attn,
        )
        self.inner1 = _Slot2MixerBlock(
            d_inner, n_heads, rows, cols,
            slot2_kind=slot2_kind, ffn_hidden=ffn_slot2, n_prefix=n_prefix,
            n_registers=n_registers, slot2_full_tokens=slot2_full_tokens,
            geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
            graph_connectivity=graph_connectivity, use_flex_attn=use_flex_attn,
            gate_min_floor=gate_min_floor,
        )
        self.inner2 = _InnerAttnBlock(
            d_inner, n_heads, rows, cols, ffn_slot13,
            n_prefix=n_prefix, n_suffix=n_registers,
            use_v_dwconv=bool(inner_v_dwconv),
            geom_mode=geom_mode, agg_mode=agg_mode, sum_scale=sum_scale,
            graph_connectivity=graph_connectivity, use_flex_attn=use_flex_attn,
        )
        self.post_norm = RMSNorm(d_inner)
        self.up_proj = nn.Linear(d_inner, d_outer, bias=False)
        nn.init.zeros_(self.up_proj.weight)
        self.cond_mod = NestedAdaMod(d_outer, normalize_input=cond_norm) if self.cond_mode == "sc_ada" else None

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
        valid_cell_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_cell_mask is None:
            if self.cond_mod is None:
                u = self.down_proj(self.pre_norm(x))
                u = self.inner0(u)
                u = self.inner1(u)
                u = self.inner2(u)
                return x + self.up_proj(self.post_norm(u))
            c = cond_vec if cond_vec is not None else x[:, 0]
            g_pre, b_pre, a_post = self.cond_mod(c)
            u = self.down_proj(self.pre_norm(x) * (1.0 + g_pre) + b_pre)
            u = self.inner0(u)
            u = self.inner1(u)
            u = self.inner2(u)
            return x + (1.0 + a_post) * self.up_proj(self.post_norm(u))

        s0 = self.inner1.n_prefix
        s1 = s0 + self.inner1.n_cells
        m3 = _canonical_valid_cell_mask(valid_cell_mask, int(x.shape[0]), self.inner1.n_cells, x.device)
        cells_x = torch.where(m3, x[:, s0:s1, :], x.new_zeros(()))
        if x.shape[1] > s1:
            x_eff = torch.cat([x[:, :s0, :], cells_x, x[:, s1:, :]], dim=1)
        else:
            x_eff = torch.cat([x[:, :s0, :], cells_x], dim=1)

        if self.cond_mod is None:
            u = self.down_proj(self.pre_norm(x_eff))
            u = self.inner0(u, valid_cell_mask=valid_cell_mask)
            u = self.inner1(u, valid_cell_mask=valid_cell_mask)
            u = self.inner2(u, valid_cell_mask=valid_cell_mask)
            out = x_eff + self.up_proj(self.post_norm(u))
        else:
            c = cond_vec if cond_vec is not None else x_eff[:, 0]
            g_pre, b_pre, a_post = self.cond_mod(c)
            u = self.down_proj(self.pre_norm(x_eff) * (1.0 + g_pre) + b_pre)
            u = self.inner0(u, valid_cell_mask=valid_cell_mask)
            u = self.inner1(u, valid_cell_mask=valid_cell_mask)
            u = self.inner2(u, valid_cell_mask=valid_cell_mask)
            out = x_eff + (1.0 + a_post) * self.up_proj(self.post_norm(u))
        cells_out = torch.where(m3, out[:, s0:s1, :], out.new_zeros(()))
        if out.shape[1] > s1:
            return torch.cat([out[:, :s0, :], cells_out, out[:, s1:, :]], dim=1)
        return torch.cat([out[:, :s0, :], cells_out], dim=1)


class GlobalPoolToCLS(nn.Module):
    """Zero-init global Mean/Max cell pooling residual write-back into `[CLS]`."""

    def __init__(self, d_model: int, d_pool: int | None = None) -> None:
        super().__init__()
        mark_adamw(self)
        hid = int(d_pool) if d_pool is not None else max(16, int(d_model) // 4)
        self.norm = RMSNorm(2 * int(d_model))
        self.down = nn.Linear(2 * int(d_model), hid, bias=False)
        self.up = nn.Linear(hid, int(d_model), bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor, valid_cell_mask: torch.Tensor | None = None) -> torch.Tensor:
        if valid_cell_mask is None:
            cells_fp32 = h[:, 1:, :].float()
            feat = self.norm(torch.cat([cells_fp32.mean(dim=1), cells_fp32.max(dim=1).values], dim=-1))
            delta = self.up(F.silu(self.down(feat))).to(dtype=h.dtype)
            return torch.cat([h[:, :1, :] + delta.unsqueeze(1), h[:, 1:, :]], dim=1)
        cells_raw = h[:, 1:, :]
        m3 = _canonical_valid_cell_mask(valid_cell_mask, int(h.shape[0]), int(cells_raw.shape[1]), h.device)
        cells_clean = torch.where(m3, cells_raw, cells_raw.new_zeros(()))
        c_valid = cells_clean.float()
        denom = m3.to(dtype=torch.float32).sum(dim=1).clamp_min(1.0)
        c_mean = c_valid.sum(dim=1) / denom
        has_valid = m3.any(dim=1)
        c_max_raw = c_valid.masked_fill(~m3, float("-inf")).max(dim=1).values
        c_max = torch.where(has_valid, c_max_raw, c_max_raw.new_zeros(()))
        feat = self.norm(torch.cat([c_mean, c_max], dim=-1))
        delta = self.up(F.silu(self.down(feat))).to(dtype=h.dtype)
        return torch.cat([h[:, :1, :] + delta.unsqueeze(1), cells_clean], dim=1)
