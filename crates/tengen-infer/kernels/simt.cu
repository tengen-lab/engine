#include <cuda_fp16.h>
// Pascal lacks tensor cores. Use a register-blocked 128x128x8 double-buffered SIMT GEMM with FP32
// accumulation and the same FP16 operand/alignment contract as gemm.cu (n % 8 == 0, k % 8 == 0,
// 16-byte aligned buffers, arbitrary m >= 1).

__device__ __forceinline__ void unpack8(uint4 v, float out[8]) {
    float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&v.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&v.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&v.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&v.w));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

extern "C" __global__ __launch_bounds__(256, 2) void simt(half *__restrict__ dst,
                                                          const half *__restrict__ a,
                                                          const half *__restrict__ w,
                                                          const half *__restrict__ bias, int m,
                                                          int n, int k) {
    // Double-buffered transposed Kx128 tiles in FP32 (16 KB total) for bank-conflict-free float4
    // loads and zero repeated half->float conversions in the inner FMA loop.
    __shared__ __align__(16) float As[2][8][128];
    __shared__ __align__(16) float Bs[2][8][128];

    int tid = threadIdx.x;
    int bm = blockIdx.x * 128;
    int bn = blockIdx.y * 128;

    // 8 warps arranged 4x2 (each 32x64); 32 lanes arranged 4x8 (each 2x2 tiles of 4x4 = 8x8).
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = (warp >> 1) * 32;
    int wn = (warp & 1) * 64;
    int rm0 = wm + (lane >> 3) * 4;
    int rm1 = rm0 + 16;
    int cn0 = wn + (lane & 7) * 4;
    int cn1 = cn0 + 32;

    // Threads 0..127 stream A[bm..bm+127, t..t+7]; threads 128..255 stream W[bn..bn+127, t..t+7].
    int is_b = tid >> 7;
    int load_idx = tid & 127;
    int load_row = (is_b ? bn : bm) + load_idx;
    bool valid_load = load_row < (is_b ? n : m);
    const half *src_ptr = (is_b ? w : a) + static_cast<size_t>(load_row) * k;

    float c[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
            c[i][j] = 0.0f;

    uint4 gval = make_uint4(0, 0, 0, 0);
    if (valid_load && k > 0)
        gval = *reinterpret_cast<const uint4 *>(src_ptr);
    float tmp[8];
    unpack8(gval, tmp);
    if (is_b) {
#pragma unroll
        for (int j = 0; j < 8; j++)
            Bs[0][j][load_idx] = tmp[j];
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++)
            As[0][j][load_idx] = tmp[j];
    }
    __syncthreads();

    int buf = 0;
    for (int t = 0; t < k; t += 8) {
        int next_t = t + 8;
        int next_buf = buf ^ 1;
        uint4 next_gval = make_uint4(0, 0, 0, 0);
        if (next_t < k && valid_load)
            next_gval = *reinterpret_cast<const uint4 *>(src_ptr + next_t);

#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            float4 a0 = *reinterpret_cast<const float4 *>(&As[buf][kk][rm0]);
            float4 a1 = *reinterpret_cast<const float4 *>(&As[buf][kk][rm1]);
            float4 b0 = *reinterpret_cast<const float4 *>(&Bs[buf][kk][cn0]);
            float4 b1 = *reinterpret_cast<const float4 *>(&Bs[buf][kk][cn1]);
            float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    c[i][j] = fmaf(av[i], bv[j], c[i][j]);
        }

        if (next_t < k) {
            unpack8(next_gval, tmp);
            if (is_b) {
#pragma unroll
                for (int j = 0; j < 8; j++)
                    Bs[next_buf][j][load_idx] = tmp[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++)
                    As[next_buf][j][load_idx] = tmp[j];
            }
            __syncthreads();
        }
        buf = next_buf;
    }

    int col0 = bn + cn0;
    int col1 = bn + cn1;
    float bv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (bias) {
        if (col0 + 3 < n) {
            uint2 bh = *reinterpret_cast<const uint2 *>(bias + col0);
            float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&bh.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&bh.y));
            bv[0] = f0.x;
            bv[1] = f0.y;
            bv[2] = f1.x;
            bv[3] = f1.y;
        }
        if (col1 + 3 < n) {
            uint2 bh = *reinterpret_cast<const uint2 *>(bias + col1);
            float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&bh.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&bh.y));
            bv[4] = f0.x;
            bv[5] = f0.y;
            bv[6] = f1.x;
            bv[7] = f1.y;
        }
    }

#pragma unroll
    for (int gi = 0; gi < 2; gi++) {
        int base_r = bm + (gi == 0 ? rm0 : rm1);
#pragma unroll
        for (int ii = 0; ii < 4; ii++) {
            int row = base_r + ii;
            if (row < m) {
                int r_idx = gi * 4 + ii;
                size_t row_off = static_cast<size_t>(row) * n;
                if (col0 + 3 < n) {
                    half2 h0 = __floats2half2_rn(c[r_idx][0] + bv[0], c[r_idx][1] + bv[1]);
                    half2 h1 = __floats2half2_rn(c[r_idx][2] + bv[2], c[r_idx][3] + bv[3]);
                    uint2 out2 = {*reinterpret_cast<unsigned int *>(&h0),
                                  *reinterpret_cast<unsigned int *>(&h1)};
                    *reinterpret_cast<uint2 *>(dst + row_off + col0) = out2;
                }
                if (col1 + 3 < n) {
                    half2 h0 = __floats2half2_rn(c[r_idx][4] + bv[4], c[r_idx][5] + bv[5]);
                    half2 h1 = __floats2half2_rn(c[r_idx][6] + bv[6], c[r_idx][7] + bv[7]);
                    uint2 out2 = {*reinterpret_cast<unsigned int *>(&h0),
                                  *reinterpret_cast<unsigned int *>(&h1)};
                    *reinterpret_cast<uint2 *>(dst + row_off + col1) = out2;
                }
            }
        }
    }
}
