"""Fused CUDA Triton kernels for v2 backbone bottlenecks:
- `fused_swiglu_gate`: FP32-accumulated SwiGLU gate `silu(u) * v` with single-kernel contiguous backward `dz` (eliminates `cat([du, dv])` copy)
- `fused_dwconv3x3_nlc_add`: direct NLC `(B, L, D)` 3x3 depthwise convolution + residual add with 2-stage non-atomic `dw` backward (eliminates `NLC <-> NCHW` transposes and sequence `cat` copies)

All kernels auto-guard on `SM >= 7.0`, `FP16`/`BF16`/`FP32` dtypes, and yield cleanly to `TorchDispatchMode` (`FlopCounterMode`), `FP64` `gradcheck`, Pascal (`SM 6.x`), and CPU execution.
"""
from __future__ import annotations

import torch

from minimax_flow.ray_scan_triton import HAS_TRITON, triton_ray_scan_available

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional runtime dep
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def triton_backbone_available(x: torch.Tensor) -> bool:
    """Return True when fused Triton backbone kernels are supported and safe for `x`."""
    return triton_ray_scan_available(x, 16)


if HAS_TRITON:

    @triton.jit
    def _swiglu_gate_fwd_kernel(
        Z_ptr,
        Y_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = h_offs < H
        z_base = row * (2 * H)
        u = tl.load(Z_ptr + z_base + h_offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(Z_ptr + z_base + H + h_offs, mask=mask, other=0.0).to(tl.float32)
        y = (u * tl.sigmoid(u)) * v
        tl.store(Y_ptr + row * H + h_offs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_gate_bwd_kernel(
        DY_ptr,
        Z_ptr,
        DZ_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = h_offs < H
        z_base = row * (2 * H)
        dy = tl.load(DY_ptr + row * H + h_offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Z_ptr + z_base + h_offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(Z_ptr + z_base + H + h_offs, mask=mask, other=0.0).to(tl.float32)
        sig_u = tl.sigmoid(u)
        silu_u = u * sig_u
        dsilu_u = sig_u * (1.0 + u * (1.0 - sig_u))
        du = dy * v * dsilu_u
        dv = dy * silu_u
        tl.store(DZ_ptr + z_base + h_offs, du.to(DZ_ptr.dtype.element_ty), mask=mask)
        tl.store(DZ_ptr + z_base + H + h_offs, dv.to(DZ_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _dwconv3x3_nlc_fwd_kernel(
        V_ptr,
        W_ptr,
        OUT_ptr,
        Y_ptr,
        H: tl.constexpr,
        W_COLS: tl.constexpr,
        D: tl.constexpr,
        L_TOT: tl.constexpr,
        CELL_START: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bl = tl.program_id(0)
        pid_d = tl.program_id(1)
        b = pid_bl // L_TOT
        l = pid_bl % L_TOT
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        base_bl = (b.to(tl.int64) * L_TOT + l.to(tl.int64)) * D + d_offs
        out_val = tl.load(OUT_ptr + base_bl, mask=d_mask, other=0.0).to(tl.float32)
        if l >= CELL_START and l < CELL_START + H * W_COLS:
            cell = l - CELL_START
            r = cell // W_COLS
            c = cell % W_COLS
            b_cell_base = (b.to(tl.int64) * L_TOT + CELL_START) * D + d_offs
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for dr in tl.static_range(-1, 2):
                rr = r + dr
                r_ok = (rr >= 0) & (rr < H)
                for dc in tl.static_range(-1, 2):
                    cc = c + dc
                    ok = r_ok & (cc >= 0) & (cc < W_COLS)
                    v_val = tl.load(
                        V_ptr + b_cell_base + (rr * W_COLS + cc).to(tl.int64) * D,
                        mask=d_mask & ok,
                        other=0.0,
                    ).to(tl.float32)
                    w_val = tl.load(
                        W_ptr + d_offs * 9 + (dr + 1) * 3 + (dc + 1),
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                    acc += v_val * w_val
            out_val += acc.to(Y_ptr.dtype.element_ty).to(tl.float32)
        tl.store(Y_ptr + base_bl, out_val.to(Y_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _dwconv3x3_nlc_bwd_dv_kernel(
        DY_ptr,
        W_ptr,
        DV_ptr,
        H: tl.constexpr,
        W_COLS: tl.constexpr,
        D: tl.constexpr,
        L_TOT: tl.constexpr,
        CELL_START: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bl = tl.program_id(0)
        pid_d = tl.program_id(1)
        b = pid_bl // L_TOT
        l = pid_bl % L_TOT
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        base_bl = (b.to(tl.int64) * L_TOT + l.to(tl.int64)) * D + d_offs
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if l >= CELL_START and l < CELL_START + H * W_COLS:
            cell = l - CELL_START
            r = cell // W_COLS
            c = cell % W_COLS
            b_cell_base = (b.to(tl.int64) * L_TOT + CELL_START) * D + d_offs
            for dr in tl.static_range(-1, 2):
                rr = r - dr
                r_ok = (rr >= 0) & (rr < H)
                for dc in tl.static_range(-1, 2):
                    cc = c - dc
                    ok = r_ok & (cc >= 0) & (cc < W_COLS)
                    dy_val = tl.load(
                        DY_ptr + b_cell_base + (rr * W_COLS + cc).to(tl.int64) * D,
                        mask=d_mask & ok,
                        other=0.0,
                    ).to(tl.float32)
                    w_val = tl.load(
                        W_ptr + d_offs * 9 + (dr + 1) * 3 + (dc + 1),
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                    acc += dy_val * w_val
        tl.store(DV_ptr + base_bl, acc.to(DV_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _dwconv3x3_nlc_bwd_dw_split_kernel(
        DY_ptr,
        V_ptr,
        DW_PART_ptr,
        N_CELL_ROWS,
        H: tl.constexpr,
        W_COLS: tl.constexpr,
        D: tl.constexpr,
        L_TOT: tl.constexpr,
        CELL_START: tl.constexpr,
        ROWS_PER_SPLIT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_split = tl.program_id(0)
        tap = tl.program_id(1)
        pid_d = tl.program_id(2)
        dr = (tap // 3) - 1
        dc = (tap % 3) - 1
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        N_CELLS: tl.constexpr = H * W_COLS
        start = pid_split * ROWS_PER_SPLIT
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for idx in range(start, start + ROWS_PER_SPLIT):
            if idx < N_CELL_ROWS:
                b = idx // N_CELLS
                cell = idx % N_CELLS
                r = cell // W_COLS
                c = cell % W_COLS
                rr = r + dr
                cc = c + dc
                ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W_COLS)
                b_base = (b.to(tl.int64) * L_TOT + CELL_START) * D + d_offs
                dy_val = tl.load(
                    DY_ptr + b_base + cell.to(tl.int64) * D,
                    mask=d_mask & ok,
                    other=0.0,
                ).to(tl.float32)
                v_val = tl.load(
                    V_ptr + b_base + (rr * W_COLS + cc).to(tl.int64) * D,
                    mask=d_mask & ok,
                    other=0.0,
                ).to(tl.float32)
                acc += dy_val * v_val
        out_base = (pid_split.to(tl.int64) * D + d_offs) * 9 + tap
        tl.store(DW_PART_ptr + out_base, acc, mask=d_mask)


if HAS_TRITON and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("minimax_flow::swiglu_gate_fwd", mutates_args=())
    def _swiglu_gate_fwd_op(z: torch.Tensor) -> torch.Tensor:
        z_c = z.contiguous()
        orig_shape = z_c.shape
        h = int(orig_shape[-1]) // 2
        y = torch.empty((*orig_shape[:-1], h), device=z_c.device, dtype=z_c.dtype)
        n_rows = int(y.numel()) // max(1, h)
        if n_rows > 0 and h > 0:
            block_h = min(256, max(16, int(triton.next_power_of_2(h))))
            with torch.cuda.device(z_c.device):
                _swiglu_gate_fwd_kernel[(n_rows, triton.cdiv(h, block_h))](
                    z_c, y, H=h, BLOCK_H=block_h,
                )
        return y

    @_swiglu_gate_fwd_op.register_fake
    def _swiglu_gate_fwd_fake(z: torch.Tensor) -> torch.Tensor:
        h = int(z.shape[-1]) // 2
        return torch.empty((*z.shape[:-1], h), device=z.device, dtype=z.dtype)

    @torch.library.custom_op("minimax_flow::swiglu_gate_bwd", mutates_args=())
    def _swiglu_gate_bwd_op(dy: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dy_c = dy.contiguous()
        z_c = z.contiguous()
        h = int(dy_c.shape[-1])
        dz = torch.empty_like(z_c, memory_format=torch.contiguous_format)
        n_rows = int(dy_c.numel()) // max(1, h)
        if n_rows > 0 and h > 0:
            block_h = min(256, max(16, int(triton.next_power_of_2(h))))
            with torch.cuda.device(z_c.device):
                _swiglu_gate_bwd_kernel[(n_rows, triton.cdiv(h, block_h))](
                    dy_c, z_c, dz, H=h, BLOCK_H=block_h,
                )
        return dz

    @_swiglu_gate_bwd_op.register_fake
    def _swiglu_gate_bwd_fake(dy: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(z, memory_format=torch.contiguous_format)

    def _swiglu_setup_context(ctx, inputs, output) -> None:
        (z,) = inputs
        ctx.save_for_backward(z)

    def _swiglu_autograd_bwd(ctx, grad_y: torch.Tensor):
        (z,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return _swiglu_gate_bwd_op(grad_y, z)

    _swiglu_gate_fwd_op.register_autograd(_swiglu_autograd_bwd, setup_context=_swiglu_setup_context)

    @torch.library.custom_op("minimax_flow::dwconv3x3_nlc_add_fwd", mutates_args=())
    def _dwconv3x3_nlc_add_fwd_op(
        v_bld: torch.Tensor,
        weight: torch.Tensor,
        out_bld: torch.Tensor,
        rows: int,
        cols: int,
        cell_start: int,
    ) -> torch.Tensor:
        v_c = v_bld.contiguous()
        out_c = out_bld.contiguous()
        w_c = weight.contiguous()
        bsz, seq_len, d_model = v_c.shape
        y = torch.empty_like(out_c, memory_format=torch.contiguous_format)
        if bsz > 0 and seq_len > 0 and d_model > 0:
            block_d = min(128, max(16, int(triton.next_power_of_2(d_model))))
            with torch.cuda.device(v_c.device):
                _dwconv3x3_nlc_fwd_kernel[(bsz * seq_len, triton.cdiv(d_model, block_d))](
                    v_c,
                    w_c,
                    out_c,
                    y,
                    H=rows,
                    W_COLS=cols,
                    D=d_model,
                    L_TOT=seq_len,
                    CELL_START=cell_start,
                    BLOCK_D=block_d,
                )
        return y

    @_dwconv3x3_nlc_add_fwd_op.register_fake
    def _dwconv3x3_nlc_add_fwd_fake(
        v_bld: torch.Tensor,
        weight: torch.Tensor,
        out_bld: torch.Tensor,
        rows: int,
        cols: int,
        cell_start: int,
    ) -> torch.Tensor:
        return torch.empty_like(out_bld, memory_format=torch.contiguous_format)

    @torch.library.custom_op("minimax_flow::dwconv3x3_nlc_add_bwd", mutates_args=())
    def _dwconv3x3_nlc_add_bwd_op(
        dy: torch.Tensor,
        v_bld: torch.Tensor,
        weight: torch.Tensor,
        rows: int,
        cols: int,
        cell_start: int,
        compute_dv: bool,
        compute_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dy_c = dy.contiguous()
        v_c = v_bld.contiguous()
        w_c = weight.contiguous()
        bsz, seq_len, d_model = v_c.shape
        block_d = min(128, max(16, int(triton.next_power_of_2(max(1, d_model)))))

        with torch.cuda.device(dy_c.device):
            if compute_dv:
                dv = torch.empty_like(v_c, memory_format=torch.contiguous_format)
                if bsz > 0 and seq_len > 0 and d_model > 0:
                    _dwconv3x3_nlc_bwd_dv_kernel[(bsz * seq_len, triton.cdiv(d_model, block_d))](
                        dy_c,
                        w_c,
                        dv,
                        H=rows,
                        W_COLS=cols,
                        D=d_model,
                        L_TOT=seq_len,
                        CELL_START=cell_start,
                        BLOCK_D=block_d,
                    )
            else:
                dv = torch.empty((0,), device=dy.device, dtype=v_bld.dtype)

            if compute_dw:
                n_cell_rows = bsz * rows * cols
                if n_cell_rows == 0 or d_model == 0:
                    dw = torch.zeros_like(weight, memory_format=torch.contiguous_format)
                else:
                    rows_per_split = max(64, int(triton.next_power_of_2(triton.cdiv(n_cell_rows, 256))))
                    n_splits = triton.cdiv(n_cell_rows, rows_per_split)
                    dw_part = torch.empty((n_splits, d_model, 9), device=dy.device, dtype=torch.float32)
                    _dwconv3x3_nlc_bwd_dw_split_kernel[(n_splits, 9, triton.cdiv(d_model, block_d))](
                        dy_c,
                        v_c,
                        dw_part,
                        n_cell_rows,
                        H=rows,
                        W_COLS=cols,
                        D=d_model,
                        L_TOT=seq_len,
                        CELL_START=cell_start,
                        ROWS_PER_SPLIT=rows_per_split,
                        BLOCK_D=block_d,
                    )
                    dw = dw_part.sum(dim=0).view(d_model, 1, 3, 3).to(dtype=weight.dtype).contiguous()
            else:
                dw = torch.empty((0,), device=dy.device, dtype=weight.dtype)
        return dv, dw

    @_dwconv3x3_nlc_add_bwd_op.register_fake
    def _dwconv3x3_nlc_add_bwd_fake(
        dy: torch.Tensor,
        v_bld: torch.Tensor,
        weight: torch.Tensor,
        rows: int,
        cols: int,
        cell_start: int,
        compute_dv: bool,
        compute_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dv = (
            torch.empty_like(v_bld, memory_format=torch.contiguous_format)
            if compute_dv
            else torch.empty((0,), device=dy.device, dtype=v_bld.dtype)
        )
        dw = (
            torch.empty_like(weight, memory_format=torch.contiguous_format)
            if compute_dw
            else torch.empty((0,), device=dy.device, dtype=weight.dtype)
        )
        return dv, dw

    def _dwconv3x3_setup_context(ctx, inputs, output) -> None:
        v_bld, weight, _, rows, cols, cell_start = inputs
        ctx.save_for_backward(v_bld, weight)
        ctx.dims = (int(rows), int(cols), int(cell_start))

    def _dwconv3x3_autograd_bwd(ctx, grad_y: torch.Tensor):
        v_bld, weight = ctx.saved_tensors
        rows, cols, cell_start = ctx.dims
        needs_v = bool(ctx.needs_input_grad[0])
        needs_w = bool(ctx.needs_input_grad[1])
        needs_out = bool(ctx.needs_input_grad[2])
        if needs_v or needs_w:
            dv, dw = _dwconv3x3_nlc_add_bwd_op(
                grad_y, v_bld, weight, rows, cols, cell_start, needs_v, needs_w,
            )
        else:
            dv = dw = None
        return (
            dv if needs_v else None,
            dw if needs_w else None,
            grad_y if needs_out else None,
            None,
            None,
            None,
        )

    _dwconv3x3_nlc_add_fwd_op.register_autograd(
        _dwconv3x3_autograd_bwd, setup_context=_dwconv3x3_setup_context,
    )


def fused_swiglu_gate(z: torch.Tensor) -> torch.Tensor:
    """Compute `F.silu(u) * v` for `u, v = z.chunk(2, dim=-1)` via fused CUDA Triton kernel."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment")
    return _swiglu_gate_fwd_op(z)


def fused_dwconv3x3_nlc_add(
    v_bld: torch.Tensor,
    weight: torch.Tensor,
    out_bld: torch.Tensor,
    *,
    rows: int,
    cols: int,
    cell_start: int,
) -> torch.Tensor:
    """Compute NLC 3x3 zero-padded depthwise conv on `v_bld[:, cell_start:cell_start+rows*cols]` and add to `out_bld`."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment")
    return _dwconv3x3_nlc_add_fwd_op(
        v_bld, weight, out_bld, int(rows), int(cols), int(cell_start),
    )
