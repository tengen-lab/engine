#pragma once
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum(float v) {
    for (int s = 16; s; s >>= 1)
        v += __shfl_down_sync(0xffffffff, v, s);
    return __shfl_sync(0xffffffff, v, 0);
}

__device__ __forceinline__ half rope_channel(half x, const float *gain, const float *angles,
                                             int row, int head, int heads, int dh, int lane,
                                             int n_cells) {
    float v = __half2float(x);
    float inv = rsqrtf(warp_sum(v * v) / dh + 1.e-6f);
    v = v * inv * gain[lane];
    if (row >= 1 && row <= n_cells) {
        int a = ((row - 1) * heads + head) * dh + 2 * (lane % (dh / 2));
        float other = __shfl_xor_sync(0xffffffff, v, dh / 2);
        float sign = lane < dh / 2 ? -1.f : 1.f;
        v = fmaf(sign * other, angles[a + 1], v * angles[a]);
    }
    return __float2half_rn(v);
}

// first points at this channel of the first board cell, in either global or shared memory.
__device__ __forceinline__ half depthwise_value(half att, const half *first, int stride,
                                                const float *weights, int cell, int board_rows,
                                                int board_cols) {
    float value = __half2float(att);
    if (unsigned(cell) < unsigned(board_rows * board_cols)) {
        float sum = 0;
        for (int kr = 0; kr < 3; kr++)
            for (int kc = 0; kc < 3; kc++) {
                int rr = cell / board_cols + kr - 1, cc = cell % board_cols + kc - 1;
                if (unsigned(rr) < unsigned(board_rows) && unsigned(cc) < unsigned(board_cols))
                    sum = fmaf(__half2float(first[(rr * board_cols + cc) * stride]),
                               weights[kr * 3 + kc], sum);
            }
        value += __half2float(__float2half_rn(sum));
    }
    return __float2half_rn(value);
}
