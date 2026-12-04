"""Zero-dependency Hybrid Muon + AdamW optimizer for board Transformers.

Applies Newton-Schulz 5-step orthogonalized momentum (Muon) using intrinsic module
semantics (`mark_muon_trunk` / `mark_adamw`) and 2D hidden Linear weight geometry,
keeping embeddings, 1D parameters, depthwise/conv layers, conditioning MLPs/routers,
gates, positional encoders, and readout heads on AdamW (100% invariant to attribute renaming).
"""
from __future__ import annotations

import contextlib
import math
from typing import Iterable

import torch
import torch.nn as nn

_OPT_GROUP_ATTR = "_optimizer_group"


def mark_muon_trunk(mod: nn.Module) -> nn.Module:
    """Declare a container/module subtree as trunk projections eligible for Muon."""
    setattr(mod, _OPT_GROUP_ATTR, "muon_trunk")
    return mod


def mark_adamw(mod: nn.Module) -> nn.Module:
    """Declare a module subtree (heads, gates, routers, pos embs, conditioning) strictly on AdamW."""
    setattr(mod, _OPT_GROUP_ATTR, "adamw")
    return mod


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, *, use_bf16: bool = False) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (a=3.4445, b=-4.7750, c=2.0315)."""
    if G.ndim != 2:
        raise ValueError(f"Expected 2D tensor for Newton-Schulz, got shape={tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    dt = torch.bfloat16 if (use_bf16 and G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = G.to(dtype=dt)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    ctx = (
        torch.amp.autocast(device_type=X.device.type, enabled=False)
        if dt == torch.float32
        else contextlib.nullcontext()
    )
    with ctx:
        X = X / (X.norm() + 1e-7)
        for _ in range(int(steps)):
            A = X @ X.t()
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(dtype=G.dtype)


def zeropower_via_newtonschulz5_batched(
    G_batch: torch.Tensor,
    steps: int = 5,
    *,
    use_bf16: bool = False,
) -> torch.Tensor:
    """Batched quintic Newton-Schulz orthogonalization over a 3D stack (K, M, N)."""
    if G_batch.ndim != 3:
        raise ValueError(f"Expected 3D tensor for batched Newton-Schulz, got shape={tuple(G_batch.shape)}")
    if G_batch.size(0) == 0:
        return G_batch.clone()
    a, b, c = (3.4445, -4.7750, 2.0315)
    dt = torch.bfloat16 if (use_bf16 and G_batch.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = G_batch.to(dtype=dt)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    ctx = (
        torch.amp.autocast(device_type=X.device.type, enabled=False)
        if dt == torch.float32
        else contextlib.nullcontext()
    )
    with ctx:
        X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
        for _ in range(int(steps)):
            A = torch.bmm(X, X.transpose(1, 2))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X.to(dtype=G_batch.dtype)


def split_muon_adamw_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str], list[str]]:
    """Partition trainable parameters into Muon (2D Linear trunk weights) and AdamW groups.

    Uses intrinsic subtree annotations (`mark_muon_trunk` / `mark_adamw`) rather than attribute
    name substrings, deduplicating shared parameters by object identity and raising ValueError
    if the same `Parameter` object is assigned conflicting optimizer groups.
    """
    has_annotations = any(getattr(m, _OPT_GROUP_ATTR, None) is not None for m in model.modules())
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    muon_names: list[str] = []
    adamw_names: list[str] = []
    assigned: dict[int, tuple[str, str]] = {}

    def _walk(mod: nn.Module, parent_scope: str | None, prefix: str, depth: int) -> None:
        own_scope = getattr(mod, _OPT_GROUP_ATTR, None)
        eff_scope = str(own_scope) if own_scope is not None else parent_scope

        for pname, p in mod.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            full_name = f"{prefix}.{pname}" if prefix else pname
            is_linear_weight = isinstance(mod, nn.Linear) and (p is getattr(mod, "weight", None))
            geom_ok = (p.ndim == 2) and (min(p.shape) >= 16)
            if has_annotations:
                want_muon = (eff_scope == "muon_trunk") and is_linear_weight and geom_ok
            else:
                want_muon = (depth >= 2) and is_linear_weight and geom_ok
            group = "muon" if want_muon else "adamw"
            pid = id(p)
            if pid in assigned:
                prev_group, prev_name = assigned[pid]
                if prev_group != group:
                    raise ValueError(
                        f"Conflicting optimizer routing for shared parameter "
                        f"{prev_name!r} ({prev_group}) vs {full_name!r} ({group})"
                    )
                continue
            assigned[pid] = (group, full_name)
            if want_muon:
                muon_params.append(p)
                muon_names.append(full_name)
            else:
                adamw_params.append(p)
                adamw_names.append(full_name)

        for child_name, child in mod._modules.items():
            if child is None:
                continue
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            _walk(child, eff_scope, child_prefix, depth + 1)

    _walk(model, None, "", 0)
    return muon_params, adamw_params, muon_names, adamw_names


def collect_auto_gate_logit_param_ids(model: nn.Module) -> set[int]:
    """Return `id(p)` for direct trainable gate-logit parameters marked with `_optimizer_subrole=='auto_gate_logits'`."""
    gate_ids: set[int] = set()
    for mod in model.modules():
        if getattr(mod, "_optimizer_subrole", None) == "auto_gate_logits":
            for _, p in mod.named_parameters(recurse=False):
                if p.requires_grad:
                    gate_ids.add(id(p))
    return gate_ids


class HybridMuonAdamW(torch.optim.Optimizer):
    """Single optimizer coordinating Muon updates (2D trunk weights) and AdamW updates (all other params)."""

    def __init__(
        self,
        params: Iterable[dict],
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            betas=betas,
            eps=float(eps),
            use_muon=False,
        )
        super().__init__(params, defaults)

    def _step_muon_group(self, group: dict, lr: float, wd: float) -> None:
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        ns_steps = int(group["ns_steps"])

        by_device: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            if g.ndim != 2:
                continue
            state = self.state[p]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = torch.zeros_like(g, dtype=torch.float32)
                state["momentum_buffer"] = buf
            elif buf.dtype != torch.float32 or buf.device != p.device:
                buf = buf.to(device=p.device, dtype=torch.float32)
                state["momentum_buffer"] = buf
            bucket = by_device.get(p.device)
            if bucket is None:
                bucket = ([], [], [])
                by_device[p.device] = bucket
            bucket[0].append(p)
            bucket[1].append(g)
            bucket[2].append(buf)

        for dev, (params, grads, bufs) in by_device.items():
            torch._foreach_mul_(bufs, momentum)
            torch._foreach_add_(bufs, grads)
            us = torch._foreach_add(grads, bufs, alpha=momentum) if nesterov else bufs

            shape_buckets: dict[tuple[torch.dtype, tuple[int, ...]], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
            dtype_params: dict[torch.dtype, list[torch.Tensor]] = {}
            for p, u in zip(params, us):
                dtype_params.setdefault(p.dtype, []).append(p)
                key = (p.dtype, tuple(p.shape))
                sb = shape_buckets.get(key)
                if sb is None:
                    sb = ([], [])
                    shape_buckets[key] = sb
                sb[0].append(p)
                sb[1].append(u)

            if wd > 0.0:
                decay = 1.0 - lr * wd
                for p_list in dtype_params.values():
                    torch._foreach_mul_(p_list, decay)

            use_bf16 = bool(group.get("ns_bf16", False))
            for (p_dtype, shape), (b_params, b_us) in shape_buckets.items():
                u_stack = torch.stack(b_us, dim=0)
                orth_stack = zeropower_via_newtonschulz5_batched(
                    u_stack, steps=ns_steps, use_bf16=use_bf16
                )
                if orth_stack.dtype != p_dtype:
                    orth_stack = orth_stack.to(dtype=p_dtype)
                orths = list(orth_stack.unbind(dim=0))
                scale = 0.2 * math.sqrt(float(max(shape[0], shape[1])))
                torch._foreach_add_(b_params, orths, alpha=-lr * scale)

    def _step_adamw_group(self, group: dict, lr: float, wd: float) -> None:
        beta1_raw, beta2_raw = group["betas"]
        beta1 = float(beta1_raw)
        beta2 = float(beta2_raw)
        eps = float(group["eps"])

        buckets: dict[
            tuple[torch.device, torch.dtype, int],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            state = self.state[p]
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            state["step"] += 1
            step_t = int(state["step"])
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            if exp_avg.dtype != torch.float32 or exp_avg.device != p.device:
                exp_avg = exp_avg.to(device=p.device, dtype=torch.float32)
                state["exp_avg"] = exp_avg
            if exp_avg_sq.dtype != torch.float32 or exp_avg_sq.device != p.device:
                exp_avg_sq = exp_avg_sq.to(device=p.device, dtype=torch.float32)
                state["exp_avg_sq"] = exp_avg_sq
            key = (p.device, p.dtype, step_t)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = ([], [], [], [])
                buckets[key] = bucket
            bucket[0].append(p)
            bucket[1].append(g)
            bucket[2].append(exp_avg)
            bucket[3].append(exp_avg_sq)

        for (_dev, p_dtype, step_t), (params, grads, exp_avgs, exp_avg_sqs) in buckets.items():
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, grads, alpha=1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)
            bc1 = 1.0 - (beta1 ** step_t)
            bc2 = 1.0 - (beta2 ** step_t)
            step_size = lr / bc1
            denoms = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denoms, math.sqrt(bc2))
            torch._foreach_add_(denoms, eps)
            if wd > 0.0:
                torch._foreach_mul_(params, 1.0 - lr * wd)
            if p_dtype == torch.float32:
                torch._foreach_addcdiv_(params, exp_avgs, denoms, value=-step_size)
            else:
                updates = [u.to(dtype=p_dtype) for u in torch._foreach_div(exp_avgs, denoms)]
                torch._foreach_add_(params, updates, alpha=-step_size)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if use_muon:
                self._step_muon_group(group, lr, wd)
            else:
                self._step_adamw_group(group, lr, wd)

        return loss


def build_hybrid_muon_adamw(
    model: nn.Module,
    *,
    muon_lr: float = 0.002,
    adamw_lr: float = 1e-3,
    weight_decay: float = 1e-4,
    muon_weight_decay: float = 0.01,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    gate_lr_mult: float = 10.0,
    gate_weight_decay: float = 0.0,
) -> HybridMuonAdamW:
    """Create a configured HybridMuonAdamW optimizer partitioning trunk 2D projections vs other params."""
    if float(gate_weight_decay) < 0.0:
        raise ValueError(f"gate_weight_decay must be >= 0.0, got {gate_weight_decay!r}")
    muon_params, adamw_params, muon_names, _ = split_muon_adamw_params(model)
    gate_ids = collect_auto_gate_logit_param_ids(model)
    for p, nm in zip(muon_params, muon_names):
        if id(p) in gate_ids:
            raise ValueError(f"Auto-gate logit parameter {nm!r} must not be routed to Muon")
    normal_adamw = [p for p in adamw_params if id(p) not in gate_ids]
    gate_adamw = [p for p in adamw_params if id(p) in gate_ids]

    groups: list[dict] = []
    if muon_params:
        groups.append({
            "params": muon_params,
            "lr": float(muon_lr),
            "weight_decay": float(muon_weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "use_muon": True,
            "group_name": "muon",
        })
    if normal_adamw:
        groups.append({
            "params": normal_adamw,
            "lr": float(adamw_lr),
            "weight_decay": float(weight_decay),
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "use_muon": False,
            "group_name": "adamw",
        })
    if gate_adamw:
        groups.append({
            "params": gate_adamw,
            "lr": float(adamw_lr) * float(gate_lr_mult),
            "weight_decay": float(gate_weight_decay),
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "use_muon": False,
            "group_name": "auto_gate_logits",
        })
    return HybridMuonAdamW(groups, lr=float(adamw_lr), weight_decay=float(weight_decay))
