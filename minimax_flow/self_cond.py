"""Self-conditioned global modulation and board-level continuous low-rank experts (idea-0028).

Provides 100% D4-equivariant, zero-token-fragmentation conditioning blocks:
- `compute_manual_phase_bucket`: handcrafted occupied-cell phase bucketing (baseline control).
- `SelfCondAdaMod`: lightweight MLP generating zero-initialized per-layer AdaRMSNorm-Zero/FiLM modulations.
- `ContinuousLowRankExperts`: two-step dense batched-GEMM mixture of rank-r low-rank experts driven by whole-board weights.
- `ManualBucketResidualHead`: per-bucket residual linear head baseline matching NNUE layer stacks.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def compute_manual_phase_bucket(tokens: torch.Tensor, n_buckets: int = 8) -> torch.Tensor:
    """Compute handcrafted game-phase bucket (0..n_buckets-1) from occupied board cell ratio.

    Uses `tokens % 6` so both standard {0,1,2} boards (Othello/Gomoku) and Go9 CLS pass-offset
    tokens {6..11} map occupied stones accurately to {1, 2}.
    """
    mod_tok = tokens % 6
    occ = ((mod_tok == 1) | (mod_tok == 2)).sum(dim=1)
    n_cells = max(1, int(tokens.shape[1]))
    return torch.clamp((occ * int(n_buckets)) // n_cells, 0, int(n_buckets) - 1)


class SelfCondAdaMod(nn.Module):
    """Per-layer channel modulation (gamma, beta, residual-alpha x 3 sublayers) from a global vector."""

    def __init__(self, d_model: int, hidden: int | None = None, *, normalize_input: bool = False) -> None:
        super().__init__()
        self.normalize_input = bool(normalize_input)
        h = int(hidden) if hidden is not None else max(32, int(d_model) // 2)
        self.mlp = nn.Sequential(
            nn.Linear(int(d_model), h),
            nn.SiLU(),
            nn.Linear(h, 9 * int(d_model)),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # c: (B, D) -> 9 tensors each of shape (B, 1, D)
        if self.normalize_input:
            c = c * torch.rsqrt(c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return self.mlp(c).unsqueeze(1).chunk(9, dim=-1)


class ContinuousLowRankExperts(nn.Module):
    """Zero-fragmentation board-level mixture of K rank-r LoRA experts using two dense GEMMs.

    Computes sum_k w_k(s) * (x @ A_k) @ B_k without loops, scatter/gather, or token dropping.
    Zero-initialized on B so the residual output starts identically at zero.
    """

    def __init__(self, in_dim: int, out_dim: int, n_experts: int = 4, rank: int = 8) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_experts = int(n_experts)
        self.rank = int(rank)
        self.A = nn.Parameter(
            torch.randn(self.n_experts, self.in_dim, self.rank) * (0.02 / math.sqrt(max(1, self.in_dim)))
        )
        self.B = nn.Parameter(torch.zeros(self.n_experts, self.rank, self.out_dim))

    def forward(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        is_2d = x.ndim == 2
        x_in = x.unsqueeze(1) if is_2d else x  # (B, L, in_dim)
        bsz, seq_len, _ = x_in.shape
        dtype = x_in.dtype

        a_flat = self.A.to(dtype=dtype).permute(1, 0, 2).reshape(self.in_dim, self.n_experts * self.rank)
        z = (x_in @ a_flat).view(bsz, seq_len, self.n_experts, self.rank)
        z = z * weights.to(dtype=dtype).view(bsz, 1, self.n_experts, 1)
        b_flat = self.B.to(dtype=dtype).reshape(self.n_experts * self.rank, self.out_dim)
        out = torch.matmul(z.reshape(bsz, seq_len, self.n_experts * self.rank), b_flat)
        return out.squeeze(1) if is_2d else out


class ManualBucketResidualHead(nn.Module):
    """Handcrafted per-bucket residual linear head (zero-initialized NNUE layer-stack analogue)."""

    def __init__(self, in_dim: int, out_dim: int, n_buckets: int = 8) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_buckets = int(n_buckets)
        self.weight = nn.Parameter(torch.zeros(self.n_buckets, self.in_dim, self.out_dim))
        self.bias = nn.Parameter(torch.zeros(self.n_buckets, self.out_dim))

    def forward(self, x: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        is_2d = x.ndim == 2
        x_in = x.unsqueeze(1) if is_2d else x  # (B, L, in_dim)
        dtype = x_in.dtype
        w_sel = self.weight[bucket].to(dtype=dtype)  # (B, in_dim, out_dim)
        b_sel = self.bias[bucket].to(dtype=dtype).unsqueeze(1)  # (B, 1, out_dim)
        out = torch.bmm(x_in, w_sel) + b_sel
        return out.squeeze(1) if is_2d else out
