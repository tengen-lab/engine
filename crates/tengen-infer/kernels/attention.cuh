#pragma once
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum(float v) {
    for (int s = 16; s; s >>= 1)
        v += __shfl_down_sync(0xffffffff, v, s);
    return __shfl_sync(0xffffffff, v, 0);
}

__device__ __forceinline__ half rope_channel(half x, const float *gain, const float *angles,
                                             int row, int head, int heads, int dh, int lane) {
    float v = __half2float(x);
    float inv = rsqrtf(warp_sum(v * v) / dh + 1.e-6f);
    v = v * inv * gain[lane];
    if (row >= 1 && row <= 90) {
        int a = ((row - 1) * heads + head) * dh + 2 * (lane % (dh / 2));
        float other = __shfl_xor_sync(0xffffffff, v, dh / 2);
        float sign = lane < dh / 2 ? -1.f : 1.f;
        v = fmaf(sign * other, angles[a + 1], v * angles[a]);
    }
    return __float2half_rn(v);
}

// first points at this channel of the first board cell, in either global or shared memory.
__device__ __forceinline__ half depthwise_value(half att, const half *first, int stride,
                                                const float *weights, int cell) {
    float value = __half2float(att);
    if (unsigned(cell) < 90) {
        float sum = 0;
        for (int kr = 0; kr < 3; kr++)
            for (int kc = 0; kc < 3; kc++) {
                int rr = cell / 9 + kr - 1, cc = cell % 9 + kc - 1;
                if (unsigned(rr) < 10 && unsigned(cc) < 9)
                    sum = fmaf(__half2float(first[(rr * 9 + cc) * stride]),
                               weights[kr * 3 + kc], sum);
            }
        value += __half2float(__float2half_rn(sum));
    }
    return __float2half_rn(value);
}
