"""Fused CUDA Triton kernels and FP64-exact reference for 4-axis Line-of-Sight + Screen Attention."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional runtime dep
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def build_los_line_tables(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build bijective per-axis line cell tables `(line_cells, line_lens, line_axis)` for 4 board axes.

    Axes follow `RAY_DIRS_8` (`0=H, 1=V, 2=MainDiag r-c=const, 3=AntiDiag r+c=const`).
    For every axis `ax in 0..3`, the valid slices union bijectively onto `0..rows*cols-1`.
    """
    rows_i = int(rows)
    cols_i = int(cols)
    if rows_i <= 0 or cols_i <= 0:
        raise ValueError(f"rows and cols must be positive, got {rows}x{cols}")

    lines: list[tuple[int, list[int]]] = []
    for r in range(rows_i):
        lines.append((0, [r * cols_i + c for c in range(cols_i)]))
    for c in range(cols_i):
        lines.append((1, [r * cols_i + c for r in range(rows_i)]))
    for diff in range(-(cols_i - 1), rows_i):
        lines.append((2, [r * cols_i + (r - diff) for r in range(rows_i) if 0 <= (r - diff) < cols_i]))
    for s in range(rows_i + cols_i - 1):
        lines.append((3, [r * cols_i + (s - r) for r in range(rows_i) if 0 <= (s - r) < cols_i]))

    n_lines = len(lines)
    n_cells = rows_i * cols_i
    max_len = max(rows_i, cols_i)

    line_cells = torch.zeros((n_lines, max_len), dtype=torch.int32)
    line_lens = torch.empty((n_lines,), dtype=torch.int32)
    line_axis = torch.empty((n_lines,), dtype=torch.int32)
    covered = torch.zeros((4, n_cells), dtype=torch.bool)

    for m, (ax, cells) in enumerate(lines):
        line_axis[m] = ax
        line_lens[m] = len(cells)
        for pos, sq in enumerate(cells):
            line_cells[m, pos] = sq
            if covered[ax, sq]:
                raise RuntimeError(f"Duplicate cell {sq} on axis {ax} for {rows_i}x{cols_i}")
            covered[ax, sq] = True

    if not bool(covered.all().item()):
        raise RuntimeError(f"Line tables failed bijection coverage check for {rows_i}x{cols_i}")
    return line_cells, line_lens, line_axis


def _next_pow2_min16(val: int) -> int:
    b = 16
    while b < int(val):
        b <<= 1
    return b


def triton_los_attn_available(q: torch.Tensor, max_len: int, d_head: int) -> bool:
    """True when CUDA Triton Axial LoS kernel should execute (yields to SM<7.0 and FlopCounterMode etc.)."""
    if not HAS_TRITON or not q.is_cuda:
        return False
    if q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if int(max_len) <= 0 or int(max_len) > 64 or int(d_head) <= 0 or int(d_head) > 128:
        return False
    from minimax_flow.ray_scan_triton import _cuda_triton_sm_ok

    if not _cuda_triton_sm_ok(q.device):
        return False
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return True
    try:
        if torch.utils._python_dispatch._len_torch_dispatch_stack() > 0:
            return False
    except Exception:
        pass
    return True


def axial_los_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ell: torch.Tensor,
    occ: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    line_cells: torch.Tensor,
    line_lens: torch.Tensor,
    line_axis: torch.Tensor,
    *,
    mask_cells: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference for 4-axis Line-of-Sight + Screen-Resonance Attention.

    Args:
        q, k, v: `(B, H, N, d_head)` rotated Q/K and V tensors.
        ell: `(B, H, N, 4, 2)` per-cell log-transmittance increments along axis `ax` & direction `0=fwd(s<t), 1=bwd(s>t)`.
        occ: `(B, H, N, 4, 2)` non-negative blocker mass per cell along `(ax, bwd)`.
        gamma: `(H, 4, 2)` per-head directional screen-resonance weights (`gamma * O * exp(-O)`).
        nu: `(H, 4, 2)` per-head directional 1-hop neighbor logit offsets (`|t - s| == 1`).
        line_cells: `(M, max_len)` int32 board cell indices padded with `0`.
        line_lens: `(M,)` int32 line lengths.
        line_axis: `(M,)` int32 axis id in `{0, 1, 2, 3}`.
        mask_cells: optional `(B, N)` boolean mask of valid cells on padded/irregular boards.

    Returns:
        `o_axes`: `(B, 4, H, N, d_head)` in `q.dtype`.
    """
    bsz, n_heads, n_cells, d_head = q.shape
    orig_dtype = q.dtype
    if bsz == 0:
        return torch.empty((0, 4, n_heads, n_cells, d_head), device=q.device, dtype=orig_dtype)

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    q_w = q.to(dtype=work_dtype)
    k_w = k.to(dtype=work_dtype)
    v_w = v.to(dtype=work_dtype)
    ell_w = ell.to(dtype=work_dtype)
    occ_w = occ.to(dtype=work_dtype)
    gam_w = gamma.to(dtype=work_dtype)
    nu_w = nu.to(dtype=work_dtype)

    n_lines, max_len = line_cells.shape
    sm_scale = 1.0 / math.sqrt(float(d_head))
    cells_l = line_cells.long()
    ax_l = line_axis.long()

    idx = torch.arange(max_len, device=q.device, dtype=torch.int32)
    valid_s = idx.unsqueeze(0) < line_lens.unsqueeze(1)  # (M, L)
    # Gather per-line tensors: q_l, k_l, v_l -> (B, H, M, L, D)
    q_l = q_w[:, :, cells_l, :]
    k_l = k_w[:, :, cells_l, :]
    v_l = v_w[:, :, cells_l, :]

    # Gather directional ell/occ for axis ax_l[m]: shape (B, H, M, L)
    ell_f = ell_w[:, :, cells_l, ax_l.unsqueeze(1), 0]
    ell_b = ell_w[:, :, cells_l, ax_l.unsqueeze(1), 1]
    occ_f = occ_w[:, :, cells_l, ax_l.unsqueeze(1), 0]
    occ_b = occ_w[:, :, cells_l, ax_l.unsqueeze(1), 1]

    valid_f = valid_s[None, None, :, :].to(dtype=work_dtype)
    ell_f = ell_f * valid_f
    ell_b = ell_b * valid_f
    occ_f = occ_f * valid_f
    occ_b = occ_b * valid_f

    # Strictly-intermediate exclusive-endpoint prefix sums for (t, s):
    # s <= t - 2 (bwd=0): sum_{u=s+1}^{t-1} = A_f[t] - B_f[s], A_f=cs-x, B_f=cs
    # s >= t + 2 (bwd=1): sum_{u=t+1}^{s-1} = B_b[s] - A_b[t], B_b=cs-x, A_b=cs
    cs_ef = torch.cumsum(ell_f, dim=-1)
    A_ef = cs_ef - ell_f
    B_ef = cs_ef

    cs_eb = torch.cumsum(ell_b, dim=-1)
    B_eb = cs_eb - ell_b
    A_eb = cs_eb

    cs_of = torch.cumsum(occ_f, dim=-1)
    A_of = cs_of - occ_f
    B_of = cs_of

    cs_ob = torch.cumsum(occ_b, dim=-1)
    B_ob = cs_ob - occ_b
    A_ob = cs_ob

    t_pos = idx[:, None]
    s_pos = idx[None, :]
    is_fwd2 = (s_pos <= (t_pos - 2))[None, None, None, :, :]  # (1, 1, 1, T, S)
    is_bwd2 = ((s_pos >= (t_pos + 2))[None, :, :] & valid_s[:, None, :])[None, None, :, :, :]
    is_fwd1 = (s_pos == (t_pos - 1))[None, None, None, :, :]
    is_bwd1 = ((s_pos == (t_pos + 1))[None, :, :] & valid_s[:, None, :])[None, None, :, :, :]

    dE = torch.where(
        is_fwd2,
        A_ef.unsqueeze(-1) - B_ef.unsqueeze(-2),
        torch.where(is_bwd2, B_eb.unsqueeze(-2) - A_eb.unsqueeze(-1), 0.0),
    )
    O_cnt = torch.where(
        is_fwd2,
        A_of.unsqueeze(-1) - B_of.unsqueeze(-2),
        torch.where(is_bwd2, B_ob.unsqueeze(-2) - A_ob.unsqueeze(-1), 0.0),
    )

    gam_m = gam_w[:, ax_l, :]  # (H, M, 2)
    nu_m = nu_w[:, ax_l, :]    # (H, M, 2)
    gam_f = gam_m[None, :, :, 0, None, None]
    gam_b = gam_m[None, :, :, 1, None, None]
    nu_f = nu_m[None, :, :, 0, None, None]
    nu_b = nu_m[None, :, :, 1, None, None]

    gam_dir = torch.where(is_fwd2, gam_f, torch.where(is_bwd2, gam_b, 0.0))
    nu_dir = torch.where(is_fwd1, nu_f, torch.where(is_bwd1, nu_b, 0.0))

    with torch.autocast(q.device.type, enabled=False):
        scores = torch.matmul(q_l, k_l.transpose(-1, -2)) * sm_scale
    scores = scores + dE + gam_dir * O_cnt * torch.exp(-O_cnt) + nu_dir

    key_valid = valid_s[None, None, :, None, :]  # (1, 1, M, 1, S)
    if mask_cells is not None:
        m_l = mask_cells[:, cells_l].unsqueeze(1).unsqueeze(-2)  # (B, 1, M, 1, S)
        key_valid = key_valid & m_l
        has_any = key_valid.any(dim=-1, keepdim=True)
        safe_key_valid = key_valid | (~has_any & valid_s[None, None, :, None, :])
    else:
        safe_key_valid = key_valid

    scores = scores.masked_fill(~safe_key_valid, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    if mask_cells is not None:
        q_valid_m = mask_cells[:, cells_l].unsqueeze(1).unsqueeze(-1)  # (B, 1, M, T, 1)
        attn = attn.masked_fill(~q_valid_m, 0.0)

    with torch.autocast(q.device.type, enabled=False):
        out_l = torch.matmul(attn, v_l)  # (B, H, M, T, D)

    # Scatter valid (m, t) positions back to disjoint (B, 4, H, N, D)
    o_bh = q_w.new_zeros((bsz, n_heads, 4, n_cells, d_head))
    ax_map = ax_l.unsqueeze(1).expand(n_lines, max_len)[valid_s]
    cell_map = cells_l[valid_s]
    o_valid = out_l[:, :, valid_s, :]  # (B, H, 4*N, D)
    o_bh[:, :, ax_map, cell_map, :] = o_valid
    o_axes = o_bh.permute(0, 2, 1, 3, 4).contiguous()
    if mask_cells is not None:
        o_axes = o_axes.masked_fill(~mask_cells[:, None, None, :, None], 0.0)
    return o_axes.to(dtype=orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _axial_los_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        ELL_ptr,
        OCC_ptr,
        GAM_ptr,
        NU_ptr,
        LINE_CELLS_ptr,
        LINE_LENS_ptr,
        LINE_AXIS_ptr,
        O_axes_ptr,
        LSE_ptr,
        sm_scale,
        H: tl.constexpr,
        N: tl.constexpr,
        M: tl.constexpr,
        MAX_LEN: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        m = tl.program_id(1)
        b = bh // H
        h = bh % H

        L_m = tl.load(LINE_LENS_ptr + m)
        ax = tl.load(LINE_AXIS_ptr + m)

        offs_s = tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, BLOCK_D)
        s_valid = offs_s < L_m
        d_valid = offs_d < D_HEAD

        cells = tl.load(LINE_CELLS_ptr + m * MAX_LEN + offs_s, mask=s_valid, other=0).to(tl.int64)
        bh_cell_base = bh.to(tl.int64) * N
        kv_ptrs = (bh_cell_base + cells[:, None]) * D_HEAD + offs_d[None, :]
        kv_mask = s_valid[:, None] & d_valid[None, :]
        K_line = tl.load(K_ptr + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
        V_line = tl.load(V_ptr + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

        el_ptrs = bh.to(tl.int64) * (N * 8) + cells * 8 + ax.to(tl.int64) * 2
        ell_f = tl.load(ELL_ptr + el_ptrs + 0, mask=s_valid, other=0.0).to(tl.float32)
        ell_b = tl.load(ELL_ptr + el_ptrs + 1, mask=s_valid, other=0.0).to(tl.float32)
        occ_f = tl.load(OCC_ptr + el_ptrs + 0, mask=s_valid, other=0.0).to(tl.float32)
        occ_b = tl.load(OCC_ptr + el_ptrs + 1, mask=s_valid, other=0.0).to(tl.float32)

        gn_off = h.to(tl.int64) * 8 + ax.to(tl.int64) * 2
        gamma_f = tl.load(GAM_ptr + gn_off + 0).to(tl.float32)
        gamma_b = tl.load(GAM_ptr + gn_off + 1).to(tl.float32)
        nu_f = tl.load(NU_ptr + gn_off + 0).to(tl.float32)
        nu_b = tl.load(NU_ptr + gn_off + 1).to(tl.float32)

        cs_ef = tl.cumsum(ell_f, axis=0)
        A_ef = cs_ef - ell_f
        B_ef = cs_ef

        cs_eb = tl.cumsum(ell_b, axis=0)
        B_eb = cs_eb - ell_b
        A_eb = cs_eb

        cs_of = tl.cumsum(occ_f, axis=0)
        A_of = cs_of - occ_f
        B_of = cs_of

        cs_ob = tl.cumsum(occ_b, axis=0)
        B_ob = cs_ob - occ_b
        A_ob = cs_ob

        o_bh_base = ((b.to(tl.int64) * 4 + ax.to(tl.int64)) * H + h.to(tl.int64)) * N * D_HEAD
        lse_base = (bh.to(tl.int64) * M + m.to(tl.int64)) * MAX_LEN

        for t in tl.static_range(MAX_LEN):
            if t < L_m:
                cell_t = tl.load(LINE_CELLS_ptr + m * MAX_LEN + t).to(tl.int64)
                q_t = tl.load(
                    Q_ptr + (bh_cell_base + cell_t) * D_HEAD + offs_d,
                    mask=d_valid,
                    other=0.0,
                ).to(tl.float32)

                is_t = offs_s == t
                a_ef_t = tl.sum(tl.where(is_t, A_ef, 0.0), axis=0)
                a_eb_t = tl.sum(tl.where(is_t, A_eb, 0.0), axis=0)
                a_of_t = tl.sum(tl.where(is_t, A_of, 0.0), axis=0)
                a_ob_t = tl.sum(tl.where(is_t, A_ob, 0.0), axis=0)

                scores = tl.sum(K_line * q_t[None, :], axis=1) * sm_scale
                is_fwd2 = offs_s <= (t - 2)
                is_bwd2 = (offs_s >= (t + 2)) & s_valid
                dE = tl.where(is_fwd2, a_ef_t - B_ef, tl.where(is_bwd2, B_eb - a_eb_t, 0.0))
                O_cnt = tl.where(is_fwd2, a_of_t - B_of, tl.where(is_bwd2, B_ob - a_ob_t, 0.0))
                gam_dir = tl.where(is_fwd2, gamma_f, tl.where(is_bwd2, gamma_b, 0.0))
                nu_dir = tl.where(offs_s == (t - 1), nu_f, tl.where((offs_s == (t + 1)) & s_valid, nu_b, 0.0))

                scores = scores + dE + gam_dir * O_cnt * tl.exp(-O_cnt) + nu_dir
                scores_masked = tl.where(s_valid, scores, -float("inf"))
                m_t = tl.max(scores_masked, axis=0)
                p_unnorm = tl.where(s_valid, tl.exp(tl.where(s_valid, scores - m_t, -80.0)), 0.0)
                denom_t = tl.sum(p_unnorm, axis=0)
                p_t = p_unnorm / denom_t
                lse_t = m_t + tl.log(denom_t)
                tl.store(LSE_ptr + lse_base + t, lse_t)

                out_t = tl.sum(V_line * p_t[:, None], axis=0)
                tl.store(
                    O_axes_ptr + o_bh_base + cell_t * D_HEAD + offs_d,
                    out_t.to(O_axes_ptr.dtype.element_ty),
                    mask=d_valid,
                )

    @triton.jit
    def _axial_los_attn_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        ELL_ptr,
        OCC_ptr,
        GAM_ptr,
        NU_ptr,
        LSE_ptr,
        DO_axes_ptr,
        LINE_CELLS_ptr,
        LINE_LENS_ptr,
        LINE_AXIS_ptr,
        DQ_axes_ptr,
        DK_axes_ptr,
        DV_axes_ptr,
        DELL_ptr,
        DOCC_ptr,
        DSCALARS_ptr,
        sm_scale,
        H: tl.constexpr,
        N: tl.constexpr,
        M: tl.constexpr,
        MAX_LEN: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        m = tl.program_id(1)
        b = bh // H
        h = bh % H

        L_m = tl.load(LINE_LENS_ptr + m)
        ax = tl.load(LINE_AXIS_ptr + m)

        offs_s = tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, BLOCK_D)
        s_valid = offs_s < L_m
        d_valid = offs_d < D_HEAD

        cells = tl.load(LINE_CELLS_ptr + m * MAX_LEN + offs_s, mask=s_valid, other=0).to(tl.int64)
        bh_cell_base = bh.to(tl.int64) * N
        kv_ptrs = (bh_cell_base + cells[:, None]) * D_HEAD + offs_d[None, :]
        kv_mask = s_valid[:, None] & d_valid[None, :]
        K_line = tl.load(K_ptr + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
        V_line = tl.load(V_ptr + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

        el_ptrs = bh.to(tl.int64) * (N * 8) + cells * 8 + ax.to(tl.int64) * 2
        ell_f = tl.load(ELL_ptr + el_ptrs + 0, mask=s_valid, other=0.0).to(tl.float32)
        ell_b = tl.load(ELL_ptr + el_ptrs + 1, mask=s_valid, other=0.0).to(tl.float32)
        occ_f = tl.load(OCC_ptr + el_ptrs + 0, mask=s_valid, other=0.0).to(tl.float32)
        occ_b = tl.load(OCC_ptr + el_ptrs + 1, mask=s_valid, other=0.0).to(tl.float32)

        gn_off = h.to(tl.int64) * 8 + ax.to(tl.int64) * 2
        gamma_f = tl.load(GAM_ptr + gn_off + 0).to(tl.float32)
        gamma_b = tl.load(GAM_ptr + gn_off + 1).to(tl.float32)
        nu_f = tl.load(NU_ptr + gn_off + 0).to(tl.float32)
        nu_b = tl.load(NU_ptr + gn_off + 1).to(tl.float32)

        cs_ef = tl.cumsum(ell_f, axis=0)
        A_ef = cs_ef - ell_f
        B_ef = cs_ef

        cs_eb = tl.cumsum(ell_b, axis=0)
        B_eb = cs_eb - ell_b
        A_eb = cs_eb

        cs_of = tl.cumsum(occ_f, axis=0)
        A_of = cs_of - occ_f
        B_of = cs_of

        cs_ob = tl.cumsum(occ_b, axis=0)
        B_ob = cs_ob - occ_b
        A_ob = cs_ob

        dK_line = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)
        dV_line = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)
        dA_ef = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dB_ef = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dA_eb = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dB_eb = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dA_of = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dB_of = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dA_ob = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dB_ob = tl.zeros((BLOCK_L,), dtype=tl.float32)
        dgam_f = 0.0
        dgam_b = 0.0
        dnu_f = 0.0
        dnu_b = 0.0

        o_bh_base = ((b.to(tl.int64) * 4 + ax.to(tl.int64)) * H + h.to(tl.int64)) * N * D_HEAD
        lse_base = (bh.to(tl.int64) * M + m.to(tl.int64)) * MAX_LEN

        for t in tl.static_range(MAX_LEN):
            if t < L_m:
                cell_t = tl.load(LINE_CELLS_ptr + m * MAX_LEN + t).to(tl.int64)
                q_t = tl.load(
                    Q_ptr + (bh_cell_base + cell_t) * D_HEAD + offs_d,
                    mask=d_valid,
                    other=0.0,
                ).to(tl.float32)
                do_t = tl.load(
                    DO_axes_ptr + o_bh_base + cell_t * D_HEAD + offs_d,
                    mask=d_valid,
                    other=0.0,
                ).to(tl.float32)
                lse_t = tl.load(LSE_ptr + lse_base + t).to(tl.float32)

                is_t = offs_s == t
                a_ef_t = tl.sum(tl.where(is_t, A_ef, 0.0), axis=0)
                a_eb_t = tl.sum(tl.where(is_t, A_eb, 0.0), axis=0)
                a_of_t = tl.sum(tl.where(is_t, A_of, 0.0), axis=0)
                a_ob_t = tl.sum(tl.where(is_t, A_ob, 0.0), axis=0)

                scores = tl.sum(K_line * q_t[None, :], axis=1) * sm_scale
                is_fwd2 = offs_s <= (t - 2)
                is_bwd2 = (offs_s >= (t + 2)) & s_valid
                dE = tl.where(is_fwd2, a_ef_t - B_ef, tl.where(is_bwd2, B_eb - a_eb_t, 0.0))
                O_cnt = tl.where(is_fwd2, a_of_t - B_of, tl.where(is_bwd2, B_ob - a_ob_t, 0.0))
                exp_neg_O = tl.exp(-O_cnt)
                gam_dir = tl.where(is_fwd2, gamma_f, tl.where(is_bwd2, gamma_b, 0.0))
                nu_dir = tl.where(offs_s == (t - 1), nu_f, tl.where((offs_s == (t + 1)) & s_valid, nu_b, 0.0))
                scores = scores + dE + gam_dir * O_cnt * exp_neg_O + nu_dir

                p_t = tl.where(s_valid, tl.exp(tl.where(s_valid, scores - lse_t, -80.0)), 0.0)
                dV_line += p_t[:, None] * do_t[None, :]
                dp_t = tl.sum(V_line * do_t[None, :], axis=1)
                ds_t = p_t * (dp_t - tl.sum(p_t * dp_t, axis=0))

                dq_t = tl.sum(K_line * ds_t[:, None], axis=0) * sm_scale
                tl.store(DQ_axes_ptr + o_bh_base + cell_t * D_HEAD + offs_d, dq_t, mask=d_valid)
                dK_line += (ds_t * sm_scale)[:, None] * q_t[None, :]

                ds_f2 = tl.where(is_fwd2, ds_t, 0.0)
                ds_b2 = tl.where(is_bwd2, ds_t, 0.0)
                dA_ef += tl.where(is_t, tl.sum(ds_f2, axis=0), 0.0)
                dB_ef -= ds_f2
                dB_eb += ds_b2
                dA_eb -= tl.where(is_t, tl.sum(ds_b2, axis=0), 0.0)

                phi_O = O_cnt * exp_neg_O
                dphi_O = (1.0 - O_cnt) * exp_neg_O
                dgam_f += tl.sum(ds_f2 * phi_O, axis=0)
                dgam_b += tl.sum(ds_b2 * phi_O, axis=0)

                dO_f = ds_f2 * gamma_f * dphi_O
                dO_b = ds_b2 * gamma_b * dphi_O
                dA_of += tl.where(is_t, tl.sum(dO_f, axis=0), 0.0)
                dB_of -= dO_f
                dB_ob += dO_b
                dA_ob -= tl.where(is_t, tl.sum(dO_b, axis=0), 0.0)

                dnu_f += tl.sum(tl.where(offs_s == (t - 1), ds_t, 0.0), axis=0)
                dnu_b += tl.sum(tl.where((offs_s == (t + 1)) & s_valid, ds_t, 0.0), axis=0)

        ax_kv_ptrs = o_bh_base + cells[:, None] * D_HEAD + offs_d[None, :]
        tl.store(DK_axes_ptr + ax_kv_ptrs, dK_line, mask=kv_mask)
        tl.store(DV_axes_ptr + ax_kv_ptrs, dV_line, mask=kv_mask)

        dcs_ef = dA_ef + dB_ef
        d_ell_f = (tl.sum(dcs_ef, axis=0) - tl.cumsum(dcs_ef, axis=0) + dcs_ef) - dA_ef
        dcs_eb = dA_eb + dB_eb
        d_ell_b = (tl.sum(dcs_eb, axis=0) - tl.cumsum(dcs_eb, axis=0) + dcs_eb) - dB_eb

        dcs_of = dA_of + dB_of
        d_occ_f = (tl.sum(dcs_of, axis=0) - tl.cumsum(dcs_of, axis=0) + dcs_of) - dA_of
        dcs_ob = dA_ob + dB_ob
        d_occ_b = (tl.sum(dcs_ob, axis=0) - tl.cumsum(dcs_ob, axis=0) + dcs_ob) - dB_ob

        tl.store(DELL_ptr + el_ptrs + 0, d_ell_f, mask=s_valid)
        tl.store(DELL_ptr + el_ptrs + 1, d_ell_b, mask=s_valid)
        tl.store(DOCC_ptr + el_ptrs + 0, d_occ_f, mask=s_valid)
        tl.store(DOCC_ptr + el_ptrs + 1, d_occ_b, mask=s_valid)

        sc_base = (bh.to(tl.int64) * M + m.to(tl.int64)) * 4
        tl.store(DSCALARS_ptr + sc_base + 0, dgam_f)
        tl.store(DSCALARS_ptr + sc_base + 1, dgam_b)
        tl.store(DSCALARS_ptr + sc_base + 2, dnu_f)
        tl.store(DSCALARS_ptr + sc_base + 3, dnu_b)

    def _los_num_warps(block_l: int, block_d: int, is_bwd: bool = False) -> int:
        elems = int(block_l) * int(block_d)
        if elems <= 512:
            return 1
        return 2 if is_bwd else 2

    @torch.library.custom_op("minimax_flow::los_attn_fwd", mutates_args=())
    def _los_attn_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ell: torch.Tensor,
        occ: torch.Tensor,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        line_cells: torch.Tensor,
        line_lens: torch.Tensor,
        line_axis: torch.Tensor,
        num_warps_fwd: int,
        num_warps_bwd: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        ell_c = ell.float().contiguous()
        occ_c = occ.float().contiguous()
        gam_c = gamma.float().contiguous()
        nu_c = nu.float().contiguous()
        cells_c = line_cells.to(dtype=torch.int32).contiguous()
        lens_c = line_lens.to(dtype=torch.int32).contiguous()
        axis_c = line_axis.to(dtype=torch.int32).contiguous()

        bsz, n_heads, n_cells, d_head = q_c.shape
        n_lines, max_len = cells_c.shape
        o_axes = torch.empty((bsz, 4, n_heads, n_cells, d_head), device=q_c.device, dtype=q_c.dtype)
        lse = torch.empty((bsz * n_heads, n_lines, max_len), device=q_c.device, dtype=torch.float32)
        if bsz == 0:
            return o_axes, lse

        block_l = _next_pow2_min16(max_len)
        block_d = _next_pow2_min16(d_head)
        nw = int(num_warps_fwd) if int(num_warps_fwd) > 0 else _los_num_warps(block_l, block_d, False)
        with torch.cuda.device(q_c.device):
            _axial_los_attn_fwd_kernel[(bsz * n_heads, n_lines)](
                q_c, k_c, v_c, ell_c, occ_c, gam_c, nu_c,
                cells_c, lens_c, axis_c, o_axes, lse,
                1.0 / math.sqrt(float(d_head)),
                H=n_heads, N=n_cells, M=n_lines, MAX_LEN=max_len, D_HEAD=d_head,
                BLOCK_L=block_l, BLOCK_D=block_d,
                num_warps=nw,
            )
        return o_axes, lse

    @_los_attn_fwd_op.register_fake
    def _los_attn_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ell: torch.Tensor,
        occ: torch.Tensor,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        line_cells: torch.Tensor,
        line_lens: torch.Tensor,
        line_axis: torch.Tensor,
        num_warps_fwd: int,
        num_warps_bwd: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_heads, n_cells, d_head = q.shape
        n_lines, max_len = line_cells.shape
        return (
            torch.empty((bsz, 4, n_heads, n_cells, d_head), device=q.device, dtype=q.dtype),
            torch.empty((bsz * n_heads, n_lines, max_len), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("minimax_flow::los_attn_bwd", mutates_args=())
    def _los_attn_bwd_op(
        do_axes: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ell: torch.Tensor,
        occ: torch.Tensor,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        lse: torch.Tensor,
        line_cells: torch.Tensor,
        line_lens: torch.Tensor,
        line_axis: torch.Tensor,
        num_warps_bwd: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        ell_c = ell.float().contiguous()
        occ_c = occ.float().contiguous()
        gam_c = gamma.float().contiguous()
        nu_c = nu.float().contiguous()
        lse_c = lse.float().contiguous()
        do_c = do_axes.float().contiguous()
        cells_c = line_cells.to(dtype=torch.int32).contiguous()
        lens_c = line_lens.to(dtype=torch.int32).contiguous()
        axis_c = line_axis.to(dtype=torch.int32).contiguous()

        bsz, n_heads, n_cells, d_head = q_c.shape
        n_lines, max_len = cells_c.shape
        if bsz == 0:
            return (
                torch.empty_like(q, memory_format=torch.contiguous_format),
                torch.empty_like(k, memory_format=torch.contiguous_format),
                torch.empty_like(v, memory_format=torch.contiguous_format),
                torch.empty_like(ell, memory_format=torch.contiguous_format),
                torch.empty_like(occ, memory_format=torch.contiguous_format),
                torch.zeros_like(gamma, memory_format=torch.contiguous_format),
                torch.zeros_like(nu, memory_format=torch.contiguous_format),
            )

        dq_axes = torch.empty((bsz, 4, n_heads, n_cells, d_head), device=q_c.device, dtype=torch.float32)
        dk_axes = torch.empty((bsz, 4, n_heads, n_cells, d_head), device=q_c.device, dtype=torch.float32)
        dv_axes = torch.empty((bsz, 4, n_heads, n_cells, d_head), device=q_c.device, dtype=torch.float32)
        d_ell = torch.empty((bsz, n_heads, n_cells, 4, 2), device=q_c.device, dtype=torch.float32)
        d_occ = torch.empty((bsz, n_heads, n_cells, 4, 2), device=q_c.device, dtype=torch.float32)
        d_scalars = torch.empty((bsz * n_heads, n_lines, 4), device=q_c.device, dtype=torch.float32)

        block_l = _next_pow2_min16(max_len)
        block_d = _next_pow2_min16(d_head)
        nw = int(num_warps_bwd) if int(num_warps_bwd) > 0 else _los_num_warps(block_l, block_d, True)
        with torch.cuda.device(q_c.device):
            _axial_los_attn_bwd_kernel[(bsz * n_heads, n_lines)](
                q_c, k_c, v_c, ell_c, occ_c, gam_c, nu_c, lse_c, do_c,
                cells_c, lens_c, axis_c,
                dq_axes, dk_axes, dv_axes, d_ell, d_occ, d_scalars,
                1.0 / math.sqrt(float(d_head)),
                H=n_heads, N=n_cells, M=n_lines, MAX_LEN=max_len, D_HEAD=d_head,
                BLOCK_L=block_l, BLOCK_D=block_d,
                num_warps=nw,
            )

        dq = dq_axes.sum(dim=1).to(dtype=q.dtype)
        dk = dk_axes.sum(dim=1).to(dtype=k.dtype)
        dv = dv_axes.sum(dim=1).to(dtype=v.dtype)
        s_hm = d_scalars.view(bsz, n_heads, n_lines, 2, 2).sum(dim=0)
        axis_oh = F.one_hot(axis_c.long(), num_classes=4).to(dtype=torch.float32)
        d_gn = torch.einsum("hmcd,ma->hacd", s_hm, axis_oh).contiguous()
        d_gamma = d_gn[:, :, 0, :].contiguous().to(dtype=gamma.dtype).clone()
        d_nu = d_gn[:, :, 1, :].contiguous().to(dtype=nu.dtype).clone()
        return dq, dk, dv, d_ell.to(dtype=ell.dtype), d_occ.to(dtype=occ.dtype), d_gamma, d_nu

    @_los_attn_bwd_op.register_fake
    def _los_attn_bwd_fake(
        do_axes: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ell: torch.Tensor,
        occ: torch.Tensor,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        lse: torch.Tensor,
        line_cells: torch.Tensor,
        line_lens: torch.Tensor,
        line_axis: torch.Tensor,
        num_warps_bwd: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(q, memory_format=torch.contiguous_format),
            torch.empty_like(k, memory_format=torch.contiguous_format),
            torch.empty_like(v, memory_format=torch.contiguous_format),
            torch.empty_like(ell, memory_format=torch.contiguous_format),
            torch.empty_like(occ, memory_format=torch.contiguous_format),
            torch.empty_like(gamma, memory_format=torch.contiguous_format),
            torch.empty_like(nu, memory_format=torch.contiguous_format),
        )

    def _los_attn_setup_context(ctx, inputs, output) -> None:
        q, k, v, ell, occ, gamma, nu, line_cells, line_lens, line_axis, _nw_f, nw_b = inputs
        _o_axes, lse = output
        ctx.save_for_backward(q, k, v, ell, occ, gamma, nu, lse, line_cells, line_lens, line_axis)
        ctx.nw_b = int(nw_b)

    def _los_attn_autograd_bwd(ctx, grad_o_axes: torch.Tensor, _grad_lse: torch.Tensor | None = None):
        q, k, v, ell, occ, gamma, nu, lse, line_cells, line_lens, line_axis = ctx.saved_tensors
        if grad_o_axes is None:
            return (None,) * 12
        dq, dk, dv, d_ell, d_occ, d_gamma, d_nu = _los_attn_bwd_op(
            grad_o_axes,
            q,
            k,
            v,
            ell,
            occ,
            gamma,
            nu,
            lse,
            line_cells,
            line_lens,
            line_axis,
            int(ctx.nw_b),
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            d_ell if ctx.needs_input_grad[3] else None,
            d_occ if ctx.needs_input_grad[4] else None,
            d_gamma if ctx.needs_input_grad[5] else None,
            d_nu if ctx.needs_input_grad[6] else None,
            None,
            None,
            None,
            None,
            None,
        )

    _los_attn_fwd_op.register_autograd(_los_attn_autograd_bwd, setup_context=_los_attn_setup_context)


def axial_los_attn_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ell: torch.Tensor,
    occ: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    line_cells: torch.Tensor,
    line_lens: torch.Tensor,
    line_axis: torch.Tensor,
    *,
    num_warps_fwd: int = 0,
    num_warps_bwd: int = 0,
) -> torch.Tensor:
    """Execute fused CUDA Triton 4-axis Line-of-Sight + Screen Attention via compile-safe custom_op."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment")
    o_axes, _lse = _los_attn_fwd_op(
        q,
        k,
        v,
        ell,
        occ,
        gamma,
        nu,
        line_cells,
        line_lens,
        line_axis,
        int(num_warps_fwd),
        int(num_warps_bwd),
    )
    return o_axes
