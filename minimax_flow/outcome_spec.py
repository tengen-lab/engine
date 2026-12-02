"""Game-agnostic ordered outcome distribution specification, proper CE + normalized CRPS loss, and analytic WDL readout."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class OutcomeSpec:
    """Unified declarative specification of ordered discrete game outcomes (WDL or score margins)."""

    atoms: tuple[float, ...]
    unit: str

    def __post_init__(self) -> None:
        if len(self.atoms) < 2:
            raise ValueError(f"OutcomeSpec requires at least 2 atoms, got {len(self.atoms)}")
        for a, b in zip(self.atoms[:-1], self.atoms[1:]):
            if not float(b) > float(a):
                raise ValueError(f"OutcomeSpec atoms must be strictly ascending, got {a} >= {b}")
        if self.unit not in ("wdl", "margin"):
            raise ValueError(f"Unsupported OutcomeSpec unit={self.unit!r}")

    @classmethod
    def wdl_spec(cls) -> "OutcomeSpec":
        """Canonical 3-atom Win/Draw/Loss outcome support for sudden-death or draw games."""
        return cls(atoms=(-1.0, 0.0, 1.0), unit="wdl")

    @classmethod
    def integer_margin_spec(cls, lo: int, hi: int) -> "OutcomeSpec":
        """Exact consecutive integer margin support `[lo, lo+1, ..., hi]` before rule threshold shifts."""
        if int(lo) >= int(hi):
            raise ValueError(f"Expected lo < hi for integer_margin_spec, got lo={lo}, hi={hi}")
        return cls(atoms=tuple(float(v) for v in range(int(lo), int(hi) + 1)), unit="margin")

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    def atoms_tensor(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.tensor(self.atoms, device=device, dtype=dtype)

    def value_to_index(self, x: torch.Tensor) -> torch.Tensor:
        """Map scalar outcome values to exact nearest atom indices with zero game-specific branching."""
        if x.numel() == 0:
            return torch.empty(x.shape, device=x.device, dtype=torch.long)
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("OutcomeSpec.value_to_index received non-finite values")
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        a = self.atoms_tensor(device=x.device, dtype=work_dtype)
        view_shape = (1,) * x.ndim + (self.n_atoms,)
        return (x.to(dtype=work_dtype).unsqueeze(-1) - a.view(*view_shape)).abs().argmin(dim=-1)


def normalized_discrete_crps(
    probs: torch.Tensor,
    target_idx: torch.Tensor,
    atoms: torch.Tensor,
) -> torch.Tensor:
    """Compute interval-normalized discrete CRPS in `[0, 1]` over strictly ordered `atoms` in FP32/FP64."""
    k_dim = int(probs.shape[-1])
    if k_dim < 2:
        raise ValueError(f"CRPS requires at least 2 atoms, got {k_dim}")
    if int(atoms.numel()) != k_dim:
        raise ValueError(f"Atom length mismatch: atoms={atoms.numel()} vs probs[-1]={k_dim}")
    if tuple(target_idx.shape) != tuple(probs.shape[:-1]):
        raise ValueError(f"target_idx shape {tuple(target_idx.shape)} != probs batch shape {tuple(probs.shape[:-1])}")
    work_dtype = torch.float64 if (probs.dtype == torch.float64 or atoms.dtype == torch.float64) else torch.float32
    probs_w = probs.to(dtype=work_dtype)
    a = atoms.to(device=probs.device, dtype=work_dtype)
    span = (a[-1] - a[0]).clamp(min=1e-8)
    deltas = (a[1:] - a[:-1]) / span  # (K - 1,)
    cdf = probs_w.cumsum(dim=-1)[..., :-1]  # (..., K - 1)
    idx_shape = (1,) * (probs_w.ndim - 1) + (k_dim - 1,)
    idx_grid = torch.arange(k_dim - 1, device=probs.device).view(*idx_shape)
    step_h = (target_idx.unsqueeze(-1) <= idx_grid).to(dtype=work_dtype)
    return ((cdf - step_h).pow(2) * deltas).sum(dim=-1)


def outcome_loss(
    logits: torch.Tensor,
    target_idx: torch.Tensor,
    atoms: torch.Tensor,
    *,
    crps_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Proper scoring objective: categorical CE (final atom axis) + interval-normalized discrete CRPS."""
    if logits.numel() == 0:
        raise ValueError("outcome_loss received empty logits")
    if tuple(target_idx.shape) != tuple(logits.shape[:-1]):
        raise ValueError(f"target_idx shape {tuple(target_idx.shape)} != logits batch shape {tuple(logits.shape[:-1])}")
    work_dtype = torch.float64 if (logits.dtype == torch.float64 or atoms.dtype == torch.float64) else torch.float32
    logits_w = logits.to(dtype=work_dtype)
    k_dim = int(logits_w.shape[-1])
    probs = torch.softmax(logits_w, dim=-1)
    ce = F.cross_entropy(logits_w.reshape(-1, k_dim), target_idx.reshape(-1))
    crps = normalized_discrete_crps(probs, target_idx, atoms.to(dtype=work_dtype)).mean()
    total = ce + float(crps_weight) * crps
    return total, {"ce": ce.detach(), "crps": crps.detach()}


def analytic_wdl_query(
    probs: torch.Tensor,
    threshold: torch.Tensor,
    atoms: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact `(p_loss, p_draw, p_win)` around `threshold`, keeping integer draw mass unblurred."""
    k_dim = int(probs.shape[-1])
    if int(atoms.numel()) != k_dim:
        raise ValueError(f"Atom length mismatch: atoms={atoms.numel()} vs probs[-1]={k_dim}")
    if threshold.numel() > 0 and not bool(torch.isfinite(threshold).all().item()):
        raise ValueError("analytic_wdl_query received non-finite threshold")
    work_dtype = (
        torch.float64
        if (probs.dtype == torch.float64 or atoms.dtype == torch.float64 or threshold.dtype == torch.float64)
        else torch.float32
    )
    a = atoms.to(device=probs.device, dtype=work_dtype)
    p_batch = probs.shape[:-1]
    t_shape = threshold.shape
    t_b = threshold.squeeze(-1) if (len(t_shape) == len(p_batch) + 1 and t_shape[-1] == 1) else threshold
    out_batch = torch.broadcast_shapes(p_batch, t_b.shape)
    pf = probs.to(dtype=work_dtype).expand(*out_batch, k_dim)
    t_exp = t_b.to(device=probs.device, dtype=work_dtype).expand(*out_batch).unsqueeze(-1)
    diff = a.view(*((1,) * len(out_batch)), k_dim) - t_exp
    p_win = (pf * (diff > eps).to(dtype=work_dtype)).sum(dim=-1)
    p_draw = (pf * (diff.abs() <= eps).to(dtype=work_dtype)).sum(dim=-1)
    p_loss = (pf * (diff < -eps).to(dtype=work_dtype)).sum(dim=-1)
    tot = (p_win + p_draw + p_loss).clamp(min=1e-8)
    return p_loss / tot, p_draw / tot, p_win / tot


def wdl_utility(
    p_loss: torch.Tensor,
    p_draw: torch.Tensor,
    p_win: torch.Tensor,
    *,
    draw_value: float = 0.5,
) -> torch.Tensor:
    """Linear rule utility `P(win) + alpha * P(draw)` (supports Armageddon draw_value in {0.0, 1.0})."""
    del p_loss
    return p_win + float(draw_value) * p_draw
