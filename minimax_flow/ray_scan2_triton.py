"""Fused CUDA Triton kernels and FP64-exact reference for O(N * L * d) 2-state 8-direction RayScan2D."""
from __future__ import annotations

import torch

from minimax_flow.ray_scan_triton import HAS_TRITON, build_ray_meta, triton_ray_scan_available

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional runtime dep
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def _next_block_cg(c_g: int) -> int:
    b = 1
    while b < c_g:
        b <<= 1
    return b


def ray_scan2_ref(
    v0: torch.Tensor,
    v1: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    gam: torch.Tensor,
    ray_meta: torch.Tensor,
    *,
    rows: int,
    cols: int,
    n_gate_groups: int,
    c_per_group: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable PyTorch reference matching `ray_scan2_triton` (supports FP64 & FlopCounterMode).

    Shapes:
      v0, v1: (B, H*W, 8*G*C_G)
      a0, a1, gam: (B, H*W, 8*G)
    Returns:
      y0, y1: (B, H*W, 8*G*C_G) strictly causal pre-cell states along each directed ray.
    """
    bsz, n_cells, d_half = v0.shape
    g = int(n_gate_groups)
    c_g = int(c_per_group)
    if v1.shape != v0.shape or n_cells != rows * cols or d_half != 8 * g * c_g:
        raise ValueError(f"Expected v0/v1 (B, {rows * cols}, {8 * g * c_g}), got {v0.shape} / {v1.shape}")
    expected_g = (bsz, n_cells, 8 * g)
    if a0.shape != expected_g or a1.shape != expected_g or gam.shape != expected_g:
        raise ValueError(f"Expected a0/a1/gam {expected_g}, got {a0.shape} / {a1.shape} / {gam.shape}")
    if bsz == 0:
        return torch.empty_like(v0), torch.empty_like(v1)

    orig_dtype = v0.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    v0_w = v0.to(dtype=work_dtype).view(bsz, n_cells, 8, g, c_g)
    v1_w = v1.to(dtype=work_dtype).view(bsz, n_cells, 8, g, c_g)
    a0_w = a0.to(dtype=work_dtype).view(bsz, n_cells, 8, g, 1)
    a1_w = a1.to(dtype=work_dtype).view(bsz, n_cells, 8, g, 1)
    gm_w = gam.to(dtype=work_dtype).view(bsz, n_cells, 8, g, 1)

    n_rays = int(ray_meta.shape[0])
    max_len = max(rows, cols)
    pad_idx = n_cells

    # Pad a dummy zero cell at index n_cells so variable-length rays run vectorized across R rays.
    z_v = v0_w.new_zeros((bsz, 1, 8, g, c_g))
    z_a = a0_w.new_zeros((bsz, 1, 8, g, 1))
    v0_p = torch.cat([v0_w, z_v], dim=1)
    v1_p = torch.cat([v1_w, z_v], dim=1)
    a0_p = torch.cat([a0_w, z_a], dim=1)
    a1_p = torch.cat([a1_w, z_a], dim=1)
    gm_p = torch.cat([gm_w, z_a], dim=1)

    meta_cpu = ray_meta.detach().cpu().tolist()
    cell_table = torch.full((n_rays, max_len), pad_idx, dtype=torch.long)
    dir_list: list[int] = []
    valid_list: list[list[bool]] = []
    for r_id, (r0, c0, dr, dc, length, dir_id) in enumerate(meta_cpu):
        dir_list.append(int(dir_id))
        row_v = [False] * max_len
        r, c = int(r0), int(c0)
        for t in range(int(length)):
            cell_table[r_id, t] = r * cols + c
            row_v[t] = True
            r += int(dr)
            c += int(dc)
        valid_list.append(row_v)

    dev = v0.device
    cell_t = cell_table.to(dev)
    dir_t = torch.tensor(dir_list, dtype=torch.long, device=dev).unsqueeze(1).expand(n_rays, max_len)
    valid_mask = torch.tensor(valid_list, dtype=torch.bool, device=dev)

    # Gather sequences: (B, R, T, G, C_G) and gates (B, R, T, G, 1)
    v0_seq = v0_p[:, cell_t, dir_t]
    v1_seq = v1_p[:, cell_t, dir_t]
    a0_seq = a0_p[:, cell_t, dir_t]
    a1_seq = a1_p[:, cell_t, dir_t]
    gm_seq = gm_p[:, cell_t, dir_t]

    h0 = v0_w.new_zeros((bsz, n_rays, g, c_g))
    h1 = v0_w.new_zeros((bsz, n_rays, g, c_g))
    y0_steps: list[torch.Tensor] = []
    y1_steps: list[torch.Tensor] = []
    for t in range(max_len):
        y0_steps.append(h0)
        y1_steps.append(h1)
        a0_t = a0_seq[:, :, t]
        a1_t = a1_seq[:, :, t]
        gm_t = gm_seq[:, :, t]
        h0_next = a0_t * h0 + v0_seq[:, :, t]
        h1_next = a1_t * h1 + (1.0 - a0_t) * gm_t * h0 + v1_seq[:, :, t]
        h0, h1 = h0_next, h1_next

    y0_seq = torch.stack(y0_steps, dim=2)
    y1_seq = torch.stack(y1_steps, dim=2)

    flat_cell = cell_t[valid_mask]
    flat_dir = dir_t[valid_mask]
    flat_y0 = y0_seq[:, valid_mask]  # (B, 8*N, G, C_G)
    flat_y1 = y1_seq[:, valid_mask]

    out0 = v0_w.new_zeros((bsz, n_cells, 8, g, c_g))
    out1 = v1_w.new_zeros((bsz, n_cells, 8, g, c_g))
    out0[:, flat_cell, flat_dir] = flat_y0
    out1[:, flat_cell, flat_dir] = flat_y1
    return out0.reshape(bsz, n_cells, d_half).to(dtype=orig_dtype), out1.reshape(bsz, n_cells, d_half).to(dtype=orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _ray_scan2_fwd_kernel(
        V0_ptr,
        V1_ptr,
        A0_ptr,
        A1_ptr,
        GAM_ptr,
        Y0_ptr,
        Y1_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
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
        A_STRIDE: tl.constexpr = 8 * G
        ch_offs = tl.arange(0, BLOCK_CG)
        ch_mask = ch_offs < C_G

        base_v = (
            b.to(tl.int64) * (H * W * D)
            + dir_id.to(tl.int64) * (G * C_G)
            + g.to(tl.int64) * C_G
        )
        base_a = (
            b.to(tl.int64) * (H * W * A_STRIDE)
            + dir_id.to(tl.int64) * G
            + g.to(tl.int64)
        )
        cell_idx = (r0 * W + c0).to(tl.int64)
        cell_step = (dr * W + dc).to(tl.int64)

        h0 = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        h1 = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        for _ in range(length):
            off_v = base_v + cell_idx * D + ch_offs
            off_a = base_a + cell_idx * A_STRIDE
            tl.store(Y0_ptr + off_v, h0.to(Y0_ptr.dtype.element_ty), mask=ch_mask)
            tl.store(Y1_ptr + off_v, h1.to(Y1_ptr.dtype.element_ty), mask=ch_mask)
            v0_val = tl.load(V0_ptr + off_v, mask=ch_mask, other=0.0).to(tl.float32)
            v1_val = tl.load(V1_ptr + off_v, mask=ch_mask, other=0.0).to(tl.float32)
            a0_val = tl.load(A0_ptr + off_a).to(tl.float32)
            a1_val = tl.load(A1_ptr + off_a).to(tl.float32)
            gm_val = tl.load(GAM_ptr + off_a).to(tl.float32)

            h0_next = a0_val * h0 + v0_val
            h1_next = a1_val * h1 + (1.0 - a0_val) * gm_val * h0 + v1_val
            h0 = h0_next
            h1 = h1_next
            cell_idx += cell_step

    @triton.jit
    def _ray_scan2_bwd_kernel(
        DY0_ptr,
        DY1_ptr,
        Y0_ptr,
        Y1_ptr,
        A0_ptr,
        A1_ptr,
        GAM_ptr,
        DV0_ptr,
        DV1_ptr,
        DA0_ptr,
        DA1_ptr,
        DGAM_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
        COMPUTE_A0: tl.constexpr,
        COMPUTE_A1: tl.constexpr,
        COMPUTE_GAM: tl.constexpr,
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
        A_STRIDE: tl.constexpr = 8 * G
        ch_offs = tl.arange(0, BLOCK_CG)
        ch_mask = ch_offs < C_G

        base_v = (
            b.to(tl.int64) * (H * W * D)
            + dir_id.to(tl.int64) * (G * C_G)
            + g.to(tl.int64) * C_G
        )
        base_a = (
            b.to(tl.int64) * (H * W * A_STRIDE)
            + dir_id.to(tl.int64) * G
            + g.to(tl.int64)
        )
        cell_step = (dr * W + dc).to(tl.int64)
        r_last = r0 + (length - 1) * dr
        c_last = c0 + (length - 1) * dc
        cell_idx = (r_last * W + c_last).to(tl.int64)

        dh0 = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        dh1 = tl.zeros((BLOCK_CG,), dtype=tl.float32)
        for _ in range(length):
            off_v = base_v + cell_idx * D + ch_offs
            off_a = base_a + cell_idx * A_STRIDE
            tl.store(DV0_ptr + off_v, dh0.to(DV0_ptr.dtype.element_ty), mask=ch_mask)
            tl.store(DV1_ptr + off_v, dh1.to(DV1_ptr.dtype.element_ty), mask=ch_mask)

            a0_val = tl.load(A0_ptr + off_a).to(tl.float32)
            a1_val = tl.load(A1_ptr + off_a).to(tl.float32)
            gm_val = tl.load(GAM_ptr + off_a).to(tl.float32)

            if COMPUTE_A0 or COMPUTE_GAM:
                y0_val = tl.load(Y0_ptr + off_v, mask=ch_mask, other=0.0).to(tl.float32)
                if COMPUTE_A0:
                    da0_step = tl.sum((dh0 - gm_val * dh1) * y0_val, axis=0)
                    tl.store(DA0_ptr + off_a, da0_step)
                if COMPUTE_GAM:
                    dgam_step = tl.sum(dh1 * (1.0 - a0_val) * y0_val, axis=0)
                    tl.store(DGAM_ptr + off_a, dgam_step)
            if COMPUTE_A1:
                y1_val = tl.load(Y1_ptr + off_v, mask=ch_mask, other=0.0).to(tl.float32)
                da1_step = tl.sum(dh1 * y1_val, axis=0)
                tl.store(DA1_ptr + off_a, da1_step)

            dy0_val = tl.load(DY0_ptr + off_v, mask=ch_mask, other=0.0).to(tl.float32)
            dy1_val = tl.load(DY1_ptr + off_v, mask=ch_mask, other=0.0).to(tl.float32)
            dh0_prev = dy0_val + a0_val * dh0 + (1.0 - a0_val) * gm_val * dh1
            dh1_prev = dy1_val + a1_val * dh1
            dh0 = dh0_prev
            dh1 = dh1_prev
            cell_idx -= cell_step

    @triton.jit
    def _ray_scan2_fwd_2d_kernel(
        V0_ptr,
        V1_ptr,
        A0_ptr,
        A1_ptr,
        GAM_ptr,
        Y0_ptr,
        Y1_ptr,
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

        h0 = tl.zeros((BLOCK_G, BLOCK_CG), dtype=tl.float32)
        h1 = tl.zeros((BLOCK_G, BLOCK_CG), dtype=tl.float32)
        for _ in range(length):
            off_v = base_v + cell_idx * D
            off_a = base_a + cell_idx * A_STRIDE
            tl.store(Y0_ptr + off_v, h0.to(Y0_ptr.dtype.element_ty), mask=v_mask)
            tl.store(Y1_ptr + off_v, h1.to(Y1_ptr.dtype.element_ty), mask=v_mask)
            v0_val = tl.load(V0_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
            v1_val = tl.load(V1_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
            a0_val = tl.load(A0_ptr + off_a, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            a1_val = tl.load(A1_ptr + off_a, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            gm_val = tl.load(GAM_ptr + off_a, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            h0_next = a0_val * h0 + v0_val
            h1_next = a1_val * h1 + (1.0 - a0_val) * gm_val * h0 + v1_val
            h0 = h0_next
            h1 = h1_next
            cell_idx += cell_step

    @triton.jit
    def _ray_scan2_bwd_2d_kernel(
        DY0_ptr,
        DY1_ptr,
        Y0_ptr,
        Y1_ptr,
        A0_ptr,
        A1_ptr,
        GAM_ptr,
        DV0_ptr,
        DV1_ptr,
        DA0_ptr,
        DA1_ptr,
        DGAM_ptr,
        RAY_META_ptr,
        H: tl.constexpr,
        W: tl.constexpr,
        G: tl.constexpr,
        C_G: tl.constexpr,
        N_RAYS: tl.constexpr,
        COMPUTE_A0: tl.constexpr,
        COMPUTE_A1: tl.constexpr,
        COMPUTE_GAM: tl.constexpr,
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

        dh0 = tl.zeros((BLOCK_G, BLOCK_CG), dtype=tl.float32)
        dh1 = tl.zeros((BLOCK_G, BLOCK_CG), dtype=tl.float32)
        for _ in range(length):
            off_v = base_v + cell_idx * D
            off_a = base_a + cell_idx * A_STRIDE
            tl.store(DV0_ptr + off_v, dh0.to(DV0_ptr.dtype.element_ty), mask=v_mask)
            tl.store(DV1_ptr + off_v, dh1.to(DV1_ptr.dtype.element_ty), mask=v_mask)

            a0_val = tl.load(A0_ptr + off_a, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            a1_val = tl.load(A1_ptr + off_a, mask=a_mask, other=0.0).to(tl.float32)[:, None]
            gm_val = tl.load(GAM_ptr + off_a, mask=a_mask, other=0.0).to(tl.float32)[:, None]

            if COMPUTE_A0 or COMPUTE_GAM:
                y0_val = tl.load(Y0_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
                if COMPUTE_A0:
                    da0_g = tl.sum((dh0 - gm_val * dh1) * y0_val, axis=1)
                    tl.store(DA0_ptr + off_a, da0_g, mask=a_mask)
                if COMPUTE_GAM:
                    dgam_g = tl.sum(dh1 * (1.0 - a0_val) * y0_val, axis=1)
                    tl.store(DGAM_ptr + off_a, dgam_g, mask=a_mask)
            if COMPUTE_A1:
                y1_val = tl.load(Y1_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
                da1_g = tl.sum(dh1 * y1_val, axis=1)
                tl.store(DA1_ptr + off_a, da1_g, mask=a_mask)

            dy0_val = tl.load(DY0_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
            dy1_val = tl.load(DY1_ptr + off_v, mask=v_mask, other=0.0).to(tl.float32)
            dh0_prev = dy0_val + a0_val * dh0 + (1.0 - a0_val) * gm_val * dh1
            dh1_prev = dy1_val + a1_val * dh1
            dh0 = dh0_prev
            dh1 = dh1_prev
            cell_idx -= cell_step

    @torch.library.custom_op("minimax_flow::ray_scan2_fwd", mutates_args=())
    def _ray_scan2_fwd_op(
        v0: torch.Tensor,
        v1: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        gam: torch.Tensor,
        ray_meta: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v0_c = v0.contiguous()
        v1_c = v1.contiguous()
        a0_c = a0.float().contiguous()
        a1_c = a1.float().contiguous()
        gam_c = gam.float().contiguous()
        bsz = int(v0_c.shape[0])
        y0 = torch.empty_like(v0_c, memory_format=torch.contiguous_format)
        y1 = torch.empty_like(v1_c, memory_format=torch.contiguous_format)
        if bsz == 0:
            return y0, y1
        n_rays = int(ray_meta.shape[0])
        block_cg = _next_block_cg(int(c_per_group))
        block_cg_2d = max(16, block_cg)
        block_g = max(2, int(triton.next_power_of_2(int(n_gate_groups))))
        with torch.cuda.device(v0_c.device):
            if block_g * block_cg_2d <= 256:
                _ray_scan2_fwd_2d_kernel[(bsz * n_rays,)](
                    v0_c,
                    v1_c,
                    a0_c,
                    a1_c,
                    gam_c,
                    y0,
                    y1,
                    ray_meta,
                    H=rows,
                    W=cols,
                    G=n_gate_groups,
                    C_G=c_per_group,
                    N_RAYS=n_rays,
                    BLOCK_G=block_g,
                    BLOCK_CG=block_cg_2d,
                    num_warps=max(1, (block_g * block_cg_2d) // 32),
                )
            else:
                grid = (bsz * n_rays, int(n_gate_groups))
                _ray_scan2_fwd_kernel[grid](
                    v0_c,
                    v1_c,
                    a0_c,
                    a1_c,
                    gam_c,
                    y0,
                    y1,
                    ray_meta,
                    H=rows,
                    W=cols,
                    G=n_gate_groups,
                    C_G=c_per_group,
                    N_RAYS=n_rays,
                    BLOCK_CG=block_cg,
                )
        return y0, y1

    @_ray_scan2_fwd_op.register_fake
    def _ray_scan2_fwd_fake(
        v0: torch.Tensor,
        v1: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        gam: torch.Tensor,
        ray_meta: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(v0, memory_format=torch.contiguous_format),
            torch.empty_like(v1, memory_format=torch.contiguous_format),
        )

    @torch.library.custom_op("minimax_flow::ray_scan2_bwd", mutates_args=())
    def _ray_scan2_bwd_op(
        dy0: torch.Tensor,
        dy1: torch.Tensor,
        y0: torch.Tensor,
        y1: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        gam: torch.Tensor,
        ray_meta: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
        compute_a0: bool,
        compute_a1: bool,
        compute_gam: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dy0_c = dy0.contiguous()
        dy1_c = dy1.contiguous()
        y0_c = y0.contiguous()
        y1_c = y1.contiguous()
        a0_c = a0.float().contiguous()
        a1_c = a1.float().contiguous()
        gam_c = gam.float().contiguous()
        bsz = int(dy0_c.shape[0])
        dv0 = torch.empty_like(dy0_c, memory_format=torch.contiguous_format)
        dv1 = torch.empty_like(dy1_c, memory_format=torch.contiguous_format)
        if bsz == 0:
            z = lambda t, flag: (
                torch.zeros_like(t, memory_format=torch.contiguous_format)
                if flag
                else torch.empty((0,), device=dy0.device, dtype=t.dtype)
            )
            return dv0, dv1, z(a0, compute_a0), z(a1, compute_a1), z(gam, compute_gam)

        da0_buf = torch.empty_like(a0_c) if compute_a0 else torch.empty((1,), device=dy0.device, dtype=torch.float32)
        da1_buf = torch.empty_like(a1_c) if compute_a1 else torch.empty((1,), device=dy0.device, dtype=torch.float32)
        dgam_buf = torch.empty_like(gam_c) if compute_gam else torch.empty((1,), device=dy0.device, dtype=torch.float32)

        n_rays = int(ray_meta.shape[0])
        block_cg = _next_block_cg(int(c_per_group))
        block_cg_2d = max(16, block_cg)
        block_g = max(2, int(triton.next_power_of_2(int(n_gate_groups))))
        with torch.cuda.device(dy0_c.device):
            if block_g * block_cg_2d <= 256:
                _ray_scan2_bwd_2d_kernel[(bsz * n_rays,)](
                    dy0_c,
                    dy1_c,
                    y0_c,
                    y1_c,
                    a0_c,
                    a1_c,
                    gam_c,
                    dv0,
                    dv1,
                    da0_buf,
                    da1_buf,
                    dgam_buf,
                    ray_meta,
                    H=rows,
                    W=cols,
                    G=n_gate_groups,
                    C_G=c_per_group,
                    N_RAYS=n_rays,
                    COMPUTE_A0=compute_a0,
                    COMPUTE_A1=compute_a1,
                    COMPUTE_GAM=compute_gam,
                    BLOCK_G=block_g,
                    BLOCK_CG=block_cg_2d,
                    num_warps=max(1, (block_g * block_cg_2d) // 32),
                )
            else:
                grid = (bsz * n_rays, int(n_gate_groups))
                _ray_scan2_bwd_kernel[grid](
                    dy0_c,
                    dy1_c,
                    y0_c,
                    y1_c,
                    a0_c,
                    a1_c,
                    gam_c,
                    dv0,
                    dv1,
                    da0_buf,
                    da1_buf,
                    dgam_buf,
                    ray_meta,
                    H=rows,
                    W=cols,
                    G=n_gate_groups,
                    C_G=c_per_group,
                    N_RAYS=n_rays,
                    COMPUTE_A0=compute_a0,
                    COMPUTE_A1=compute_a1,
                    COMPUTE_GAM=compute_gam,
                    BLOCK_CG=block_cg,
                )
        grad_a0 = da0_buf.to(dtype=a0.dtype) if compute_a0 else torch.empty((0,), device=dy0.device, dtype=a0.dtype)
        grad_a1 = da1_buf.to(dtype=a1.dtype) if compute_a1 else torch.empty((0,), device=dy0.device, dtype=a1.dtype)
        grad_gam = dgam_buf.to(dtype=gam.dtype) if compute_gam else torch.empty((0,), device=dy0.device, dtype=gam.dtype)
        return dv0, dv1, grad_a0, grad_a1, grad_gam

    @_ray_scan2_bwd_op.register_fake
    def _ray_scan2_bwd_fake(
        dy0: torch.Tensor,
        dy1: torch.Tensor,
        y0: torch.Tensor,
        y1: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        gam: torch.Tensor,
        ray_meta: torch.Tensor,
        rows: int,
        cols: int,
        n_gate_groups: int,
        c_per_group: int,
        compute_a0: bool,
        compute_a1: bool,
        compute_gam: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mk = lambda t, f: (
            torch.empty_like(t, memory_format=torch.contiguous_format)
            if f
            else torch.empty((0,), device=dy0.device, dtype=t.dtype)
        )
        return (
            torch.empty_like(dy0, memory_format=torch.contiguous_format),
            torch.empty_like(dy1, memory_format=torch.contiguous_format),
            mk(a0, compute_a0),
            mk(a1, compute_a1),
            mk(gam, compute_gam),
        )

    def _ray_scan2_setup_context(ctx, inputs, output) -> None:
        _, _, a0, a1, gam, ray_meta, rows, cols, n_gate_groups, c_per_group = inputs
        y0, y1 = output
        ctx.save_for_backward(y0, y1, a0, a1, gam, ray_meta)
        ctx.dims = (rows, cols, n_gate_groups, c_per_group)

    def _ray_scan2_autograd_bwd(ctx, grad_y0: torch.Tensor, grad_y1: torch.Tensor):
        y0, y1, a0, a1, gam, ray_meta = ctx.saved_tensors
        rows, cols, g, c_g = ctx.dims
        needs_v0 = bool(ctx.needs_input_grad[0])
        needs_v1 = bool(ctx.needs_input_grad[1])
        needs_a0 = bool(ctx.needs_input_grad[2])
        needs_a1 = bool(ctx.needs_input_grad[3])
        needs_gm = bool(ctx.needs_input_grad[4])
        dv0, dv1, da0, da1, dgm = _ray_scan2_bwd_op(
            grad_y0,
            grad_y1,
            y0,
            y1,
            a0,
            a1,
            gam,
            ray_meta,
            rows,
            cols,
            g,
            c_g,
            needs_a0,
            needs_a1,
            needs_gm,
        )
        return (
            dv0 if needs_v0 else None,
            dv1 if needs_v1 else None,
            da0 if needs_a0 else None,
            da1 if needs_a1 else None,
            dgm if needs_gm else None,
            None,
            None,
            None,
            None,
            None,
        )

    _ray_scan2_fwd_op.register_autograd(_ray_scan2_autograd_bwd, setup_context=_ray_scan2_setup_context)


def ray_scan2_triton(
    v0: torch.Tensor,
    v1: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    gam: torch.Tensor,
    ray_meta: torch.Tensor,
    *,
    rows: int,
    cols: int,
    n_gate_groups: int,
    c_per_group: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused CUDA Triton 2-state 8-direction scan via compile-safe custom_op."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment")
    expected_d = 8 * int(n_gate_groups) * int(c_per_group)
    if v0.dim() != 3 or v0.shape[1] != rows * cols or v0.shape[2] != expected_d or v1.shape != v0.shape:
        raise ValueError(f"Expected v0/v1 (B, {rows * cols}, {expected_d}), got {v0.shape} / {v1.shape}")
    return _ray_scan2_fwd_op(
        v0,
        v1,
        a0,
        a1,
        gam,
        ray_meta,
        int(rows),
        int(cols),
        int(n_gate_groups),
        int(c_per_group),
    )
