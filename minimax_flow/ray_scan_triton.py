"""Fused CUDA Triton kernels for O(N * L * d) 8-direction RayScan2D (static R0 and dynamic R)."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional runtime dep
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

# Exact 8-direction order matching PackedRayScan2D (4 axes x {forward, backward}):
# (dir_id, dr, dc)
RAY_DIRS_8: tuple[tuple[int, int, int], ...] = (
    (0, 0, 1),
    (1, 0, -1),
    (2, 1, 0),
    (3, -1, 0),
    (4, 1, 1),
    (5, -1, -1),
    (6, 1, -1),
    (7, -1, 1),
)


def build_ray_meta(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute ray start descriptors `(r0, c0, dr, dc, length, dir_id)` and `ray_dir_ids`."""
    meta_rows: list[list[int]] = []
    dir_ids: list[int] = []
    for dir_id, dr, dc in RAY_DIRS_8:
        for r0 in range(rows):
            for c0 in range(cols):
                if 0 <= r0 - dr < rows and 0 <= c0 - dc < cols:
                    continue
                length = 0
                r, c = r0, c0
                while 0 <= r < rows and 0 <= c < cols:
                    length += 1
                    r += dr
                    c += dc
                meta_rows.append([r0, c0, dr, dc, length, dir_id])
                dir_ids.append(dir_id)
    ray_meta = torch.tensor(meta_rows, dtype=torch.int32)
    ray_dir_ids = torch.tensor(dir_ids, dtype=torch.long)
    if int(ray_meta[:, 4].sum().item()) != 8 * rows * cols:
        raise RuntimeError(f"Ray metadata coverage mismatch for {rows}x{cols}")
    return ray_meta, ray_dir_ids


_SM_OK_CACHE: dict[int, bool] = {}


def _cuda_triton_sm_ok(device: torch.device) -> bool:
    idx = 0 if device.index is None else int(device.index)
    cached = _SM_OK_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        major, _ = torch.cuda.get_device_capability(idx)
        ok = int(major) >= 7
    except Exception:
        ok = False
    _SM_OK_CACHE[idx] = ok
    return ok


def triton_ray_scan_available(v: torch.Tensor, c_g: int) -> bool:
    """True when Triton GPU scan should run (avoids Pascal SM<7.0 and TorchDispatchMode tools like FlopCounterMode)."""
    if not HAS_TRITON or not v.is_cuda:
        return False
    if v.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if int(c_g) <= 0 or int(c_g) > 128:
        return False
    if not _cuda_triton_sm_ok(v.device):
        return False
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return True
    try:
        if torch.utils._python_dispatch._len_torch_dispatch_stack() > 0:
            return False
    except Exception:
        pass
    return True


if HAS_TRITON:

    @triton.jit
    def _ray_scan_fwd_kernel(
        V_ptr,
        A_ptr,
        Y_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
        STATIC_DECAY: tl.constexpr,
        BLOCK_CG: tl.constexpr,
    ):
        pid_br = tl.program_id(0)
        g = tl.program_id(1)
        b = pid_br // N_RAYS
        ray_id = pid_br % N_RAYS

        m_off = ray_id * 6
        r0 = tl.load(RAY_META_ptr + m_off + 0)
        c0 = tl.load(RAY_META_ptr + m_off + 1)
        dr = tl.load(RAY_META_ptr + m_off + 2)
        dc = tl.load(RAY_META_ptr + m_off + 3)
        length = tl.load(RAY_META_ptr + m_off + 4)
        dir_id = tl.load(RAY_META_ptr + m_off + 5)

        D: tl.constexpr = 8 * G * C_G
        A_CELL_STRIDE: tl.constexpr = 8 * G
        ch_offs = tl.arange(0, BLOCK_CG)
        ch_mask = ch_offs < C_G

        base_v = (
            b.to(tl.int64) * (H * W * D)
            + dir_id.to(tl.int64) * (G * C_G)
            + g.to(tl.int64) * C_G
        )
        cell_idx = (r0 * W + c0).to(tl.int64)
        cell_step = (dr * W + dc).to(tl.int64)

        if STATIC_DECAY:
            a_scalar = tl.load(A_ptr + dir_id.to(tl.int64) * G + g.to(tl.int64)).to(tl.float32)
        else:
            base_a = (
                b.to(tl.int64) * (H * W * A_CELL_STRIDE)
                + dir_id.to(tl.int64) * G
                + g.to(tl.int64)
            )

        h = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        for _ in range(length):
            off = base_v + cell_idx * D + ch_offs
            tl.store(Y_ptr + off, h.to(Y_ptr.dtype.element_ty), mask=ch_mask)
            v_val = tl.load(V_ptr + off, mask=ch_mask, other=0.0).to(tl.float32)
            if STATIC_DECAY:
                a_val = a_scalar
            else:
                a_val = tl.load(A_ptr + base_a + cell_idx * A_CELL_STRIDE).to(tl.float32)
            h = a_val * h + v_val
            cell_idx += cell_step

    @triton.jit
    def _ray_scan_bwd_kernel(
        DY_ptr,
        Y_ptr,
        A_ptr,
        DV_ptr,
        DA_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
        STATIC_DECAY: tl.constexpr,
        COMPUTE_DA: tl.constexpr,
        BLOCK_CG: tl.constexpr,
    ):
        pid_br = tl.program_id(0)
        g = tl.program_id(1)
        b = pid_br // N_RAYS
        ray_id = pid_br % N_RAYS

        m_off = ray_id * 6
        r0 = tl.load(RAY_META_ptr + m_off + 0)
        c0 = tl.load(RAY_META_ptr + m_off + 1)
        dr = tl.load(RAY_META_ptr + m_off + 2)
        dc = tl.load(RAY_META_ptr + m_off + 3)
        length = tl.load(RAY_META_ptr + m_off + 4)
        dir_id = tl.load(RAY_META_ptr + m_off + 5)

        D: tl.constexpr = 8 * G * C_G
        A_CELL_STRIDE: tl.constexpr = 8 * G
        ch_offs = tl.arange(0, BLOCK_CG)
        ch_mask = ch_offs < C_G

        base_v = (
            b.to(tl.int64) * (H * W * D)
            + dir_id.to(tl.int64) * (G * C_G)
            + g.to(tl.int64) * C_G
        )
        cell_step = (dr * W + dc).to(tl.int64)
        r_last = r0 + (length - 1) * dr
        c_last = c0 + (length - 1) * dc
        cell_idx = (r_last * W + c_last).to(tl.int64)

        if STATIC_DECAY:
            a_scalar = tl.load(A_ptr + dir_id.to(tl.int64) * G + g.to(tl.int64)).to(tl.float32)
        else:
            base_a = (
                b.to(tl.int64) * (H * W * A_CELL_STRIDE)
                + dir_id.to(tl.int64) * G
                + g.to(tl.int64)
            )

        dh = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        da_vec_acc = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        for _ in range(length):
            off = base_v + cell_idx * D + ch_offs
            tl.store(DV_ptr + off, dh.to(DV_ptr.dtype.element_ty), mask=ch_mask)
            if COMPUTE_DA:
                y_val = tl.load(Y_ptr + off, mask=ch_mask, other=0.0).to(tl.float32)
                if STATIC_DECAY:
                    da_vec_acc += dh * y_val
                else:
                    da_step = tl.sum(dh * y_val, axis=0)
                    tl.store(DA_ptr + base_a + cell_idx * A_CELL_STRIDE, da_step)
            if STATIC_DECAY:
                a_val = a_scalar
            else:
                a_val = tl.load(A_ptr + base_a + cell_idx * A_CELL_STRIDE).to(tl.float32)
            dy_val = tl.load(DY_ptr + off, mask=ch_mask, other=0.0).to(tl.float32)
            dh = dy_val + a_val * dh
            cell_idx -= cell_step

        if STATIC_DECAY and COMPUTE_DA:
            da_total = tl.sum(da_vec_acc, axis=0)
            out_off = pid_br.to(tl.int64) * G + g.to(tl.int64)
            tl.store(DA_ptr + out_off, da_total)

    @triton.jit
    def _ray_scan_fwd_2d_kernel(
        V_ptr,
        A_ptr,
        Y_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_CG: tl.constexpr,
    ):
        pid_br = tl.program_id(0)
        b = pid_br // N_RAYS
        ray_id = pid_br % N_RAYS

        m_off = ray_id * 6
        r0 = tl.load(RAY_META_ptr + m_off + 0)
        c0 = tl.load(RAY_META_ptr + m_off + 1)
        dr = tl.load(RAY_META_ptr + m_off + 2)
        dc = tl.load(RAY_META_ptr + m_off + 3)
        length = tl.load(RAY_META_ptr + m_off + 4)
        dir_id = tl.load(RAY_META_ptr + m_off + 5)

        GC: tl.constexpr = G * C_G
        D: tl.constexpr = 8 * GC
        A_STRIDE: tl.constexpr = 8 * G
        g_offs = tl.arange(0, BLOCK_G)[:, None]
        c_offs = tl.arange(0, BLOCK_CG)[None, :]
        v_mask = (g_offs < G) & (c_offs < C_G)
        a_offs = tl.arange(0, BLOCK_G)
        a_mask = a_offs < G

        base_v = b.to(tl.int64) * (H * W * D) + dir_id.to(tl.int64) * GC + g_offs * C_G + c_offs
        base_a = b.to(tl.int64) * (H * W * A_STRIDE) + dir_id.to(tl.int64) * G + a_offs
        cell_idx = (r0 * W + c0).to(tl.int64)
        cell_step = (dr * W + dc).to(tl.int64)

        h = tl.zeros((BLOCK_G, BLOCK_CG), dtype=tl.float32)
        for _ in range(length):
            off_v = base_v + cell_idx * D
            tl.store(Y_ptr + off_v, h.to(Y_ptr.dtype.element_ty), mask=v_mask)
            v_val = tl.load(V_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
            a_val = tl.load(A_ptr + base_a + cell_idx * A_STRIDE, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            h = a_val * h + v_val
            cell_idx += cell_step

    @triton.jit
    def _ray_scan_bwd_2d_kernel(
        DY_ptr,
        Y_ptr,
        A_ptr,
        DV_ptr,
        DA_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
        COMPUTE_DA: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_CG: tl.constexpr,
    ):
        pid_br = tl.program_id(0)
        b = pid_br // N_RAYS
        ray_id = pid_br % N_RAYS

        m_off = ray_id * 6
        r0 = tl.load(RAY_META_ptr + m_off + 0)
        c0 = tl.load(RAY_META_ptr + m_off + 1)
        dr = tl.load(RAY_META_ptr + m_off + 2)
        dc = tl.load(RAY_META_ptr + m_off + 3)
        length = tl.load(RAY_META_ptr + m_off + 4)
        dir_id = tl.load(RAY_META_ptr + m_off + 5)

        GC: tl.constexpr = G * C_G
        D: tl.constexpr = 8 * GC
        A_STRIDE: tl.constexpr = 8 * G
        g_offs = tl.arange(0, BLOCK_G)[:, None]
        c_offs = tl.arange(0, BLOCK_CG)[None, :]
        v_mask = (g_offs < G) & (c_offs < C_G)
        a_offs = tl.arange(0, BLOCK_G)
        a_mask = a_offs < G

        base_v = b.to(tl.int64) * (H * W * D) + dir_id.to(tl.int64) * GC + g_offs * C_G + c_offs
        base_a = b.to(tl.int64) * (H * W * A_STRIDE) + dir_id.to(tl.int64) * G + a_offs
        cell_step = (dr * W + dc).to(tl.int64)
        r_last = r0 + (length - 1) * dr
        c_last = c0 + (length - 1) * dc
        cell_idx = (r_last * W + c_last).to(tl.int64)

        dh = tl.zeros((BLOCK_G, BLOCK_CG), dtype=tl.float32)
        for _ in range(length):
            off_v = base_v + cell_idx * D
            tl.store(DV_ptr + off_v, dh.to(DV_ptr.dtype.element_ty), mask=v_mask)
            if COMPUTE_DA:
                y_val = tl.load(Y_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
                da_g = tl.sum(dh * y_val, axis=1)
                tl.store(DA_ptr + base_a + cell_idx * A_STRIDE, da_g, mask=a_mask)
            a_val = tl.load(A_ptr + base_a + cell_idx * A_STRIDE, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            dy_val = tl.load(DY_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
            dh = dy_val + a_val * dh
            cell_idx -= cell_step


def _next_block_cg(c_g: int) -> int:
    return max(16, int(triton.next_power_of_2(c_g)))


if HAS_TRITON and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("minimax_flow::ray_scan_fwd", mutates_args=())
    def _ray_scan_fwd_op(
        v: torch.Tensor,
        a: torch.Tensor,
        ray_meta: torch.Tensor,
        ray_dir_ids: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
        static_decay: bool,
    ) -> torch.Tensor:
        v_c = v.contiguous()
        a_c = a.float().contiguous()
        bsz = int(v_c.shape[0])
        n_rays = int(ray_meta.shape[0])
        y = torch.empty_like(v_c)
        if bsz > 0:
            block_cg = _next_block_cg(c_per_group)
            block_g = max(2, int(triton.next_power_of_2(int(n_gate_groups))))
            with torch.cuda.device(v_c.device):
                if not static_decay and block_g * block_cg <= 256:
                    _ray_scan_fwd_2d_kernel[(bsz * n_rays,)](
                        v_c,
                        a_c,
                        y,
                        ray_meta,
                        H=rows,
                        W=cols,
                        G=n_gate_groups,
                        C_G=c_per_group,
                        N_RAYS=n_rays,
                        BLOCK_G=block_g,
                        BLOCK_CG=block_cg,
                        num_warps=max(1, (block_g * block_cg) // 32),
                    )
                else:
                    grid = (bsz * n_rays, int(n_gate_groups))
                    _ray_scan_fwd_kernel[grid](
                        v_c,
                        a_c,
                        y,
                        ray_meta,
                        H=rows,
                        W=cols,
                        G=n_gate_groups,
                        C_G=c_per_group,
                        N_RAYS=n_rays,
                        STATIC_DECAY=static_decay,
                        BLOCK_CG=block_cg,
                    )
        return y

    @_ray_scan_fwd_op.register_fake
    def _ray_scan_fwd_fake(
        v: torch.Tensor,
        a: torch.Tensor,
        ray_meta: torch.Tensor,
        ray_dir_ids: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
        static_decay: bool,
    ) -> torch.Tensor:
        return torch.empty_like(v, memory_format=torch.contiguous_format)

    @torch.library.custom_op("minimax_flow::ray_scan_bwd", mutates_args=())
    def _ray_scan_bwd_op(
        dy: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor,
        ray_meta: torch.Tensor,
        ray_dir_ids: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
        static_decay: bool,
        compute_da: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dy_c = dy.contiguous()
        y_c = y.contiguous()
        a_c = a.float().contiguous()
        bsz = int(dy_c.shape[0])
        n_rays = int(ray_meta.shape[0])
        dv = torch.empty_like(dy_c)
        if bsz == 0:
            grad_a = (
                torch.zeros_like(a, memory_format=torch.contiguous_format)
                if compute_da
                else torch.empty((0,), device=dy.device, dtype=a.dtype)
            )
            return dv, grad_a

        if static_decay:
            da_buf = torch.empty((bsz, n_rays, n_gate_groups), device=dy.device, dtype=torch.float32) if compute_da else torch.empty((1,), device=dy.device, dtype=torch.float32)
        else:
            da_buf = torch.empty_like(a_c) if compute_da else torch.empty((1,), device=dy.device, dtype=torch.float32)

        block_cg = _next_block_cg(c_per_group)
        block_g = max(2, int(triton.next_power_of_2(int(n_gate_groups))))
        with torch.cuda.device(dy_c.device):
            if not static_decay and block_g * block_cg <= 256:
                _ray_scan_bwd_2d_kernel[(bsz * n_rays,)](
                    dy_c,
                    y_c,
                    a_c,
                    dv,
                    da_buf,
                    ray_meta,
                    H=rows,
                    W=cols,
                    G=n_gate_groups,
                    C_G=c_per_group,
                    N_RAYS=n_rays,
                    COMPUTE_DA=compute_da,
                    BLOCK_G=block_g,
                    BLOCK_CG=block_cg,
                    num_warps=max(1, (block_g * block_cg) // 32),
                )
            else:
                grid = (bsz * n_rays, n_gate_groups)
                _ray_scan_bwd_kernel[grid](
                    dy_c,
                    y_c,
                    a_c,
                    dv,
                    da_buf,
                    ray_meta,
                    H=rows,
                    W=cols,
                    G=n_gate_groups,
                    C_G=c_per_group,
                    N_RAYS=n_rays,
                    STATIC_DECAY=static_decay,
                    COMPUTE_DA=compute_da,
                    BLOCK_CG=block_cg,
                )

        if compute_da:
            if static_decay:
                da_ray = da_buf.sum(dim=0)
                grad_a_fp32 = torch.zeros((8, n_gate_groups), device=dy.device, dtype=torch.float32)
                grad_a_fp32.index_add_(0, ray_dir_ids, da_ray)
                grad_a = grad_a_fp32.to(dtype=a.dtype)
            else:
                grad_a = da_buf.reshape(a.shape).to(dtype=a.dtype)
        else:
            grad_a = torch.empty((0,), device=dy.device, dtype=a.dtype)
        return dv, grad_a

    @_ray_scan_bwd_op.register_fake
    def _ray_scan_bwd_fake(
        dy: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor,
        ray_meta: torch.Tensor,
        ray_dir_ids: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
        static_decay: bool,
        compute_da: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grad_a = (
            torch.empty_like(a, memory_format=torch.contiguous_format)
            if compute_da
            else torch.empty((0,), device=dy.device, dtype=a.dtype)
        )
        return torch.empty_like(dy, memory_format=torch.contiguous_format), grad_a

    def _ray_scan_setup_context(ctx, inputs, output) -> None:
        _, a, ray_meta, ray_dir_ids, rows, cols, n_gate_groups, c_per_group, static_decay = inputs
        ctx.save_for_backward(output, a, ray_meta, ray_dir_ids)
        ctx.dims = (rows, cols, n_gate_groups, c_per_group, static_decay)

    def _ray_scan_autograd_bwd(ctx, grad_y: torch.Tensor):
        y, a, ray_meta, ray_dir_ids = ctx.saved_tensors
        rows, cols, g, c_g, static_decay = ctx.dims
        needs_v = bool(ctx.needs_input_grad[0])
        needs_a = bool(ctx.needs_input_grad[1])
        dv, grad_a = _ray_scan_bwd_op(
            grad_y,
            y,
            a,
            ray_meta,
            ray_dir_ids,
            rows,
            cols,
            g,
            c_g,
            static_decay,
            needs_a,
        )
        return (dv if needs_v else None), (grad_a if needs_a else None), None, None, None, None, None, None, None

    _ray_scan_fwd_op.register_autograd(_ray_scan_autograd_bwd, setup_context=_ray_scan_setup_context)


def ray_scan_triton(
    v: torch.Tensor,
    a: torch.Tensor,
    ray_meta: torch.Tensor,
    ray_dir_ids: torch.Tensor,
    *,
    rows: int,
    cols: int,
    n_gate_groups: int,
    c_per_group: int,
    static_decay: bool,
) -> torch.Tensor:
    """Execute fused CUDA Triton 8-direction scan via compile-safe custom_op."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment")
    if v.dim() != 3 or v.shape[1] != rows * cols or v.shape[2] != 8 * n_gate_groups * c_per_group:
        raise ValueError(f"Expected v shape (B, {rows * cols}, {8 * n_gate_groups * c_per_group}), got {tuple(v.shape)}")
    return _ray_scan_fwd_op(
        v,
        a,
        ray_meta,
        ray_dir_ids,
        int(rows),
        int(cols),
        int(n_gate_groups),
        int(c_per_group),
        bool(static_decay),
    )
