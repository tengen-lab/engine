// Build-time source for the embedded CUDA Driver API modules. No CUDA runtime is linked by the
// client.
#include <cuda_fp16.h>
#include <math_constants.h>
#include "attention.cuh"

#define KERNEL extern "C" __global__
__device__ inline float low(float v) { return __half2float(__float2half_rn(v)); }
__device__ inline float siluf(float v) { return v * __frcp_rn(1.f + __expf(-v)); }
__device__ inline int index1() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ inline float read_value(const void *p, int i, bool fp16) {
    return fp16 ? __half2float(static_cast<const half *>(p)[i]) : static_cast<const float *>(p)[i];
}
__device__ inline void write_value(void *p, int i, float v, bool fp16) {
    if (fp16)
        static_cast<half *>(p)[i] = __float2half_rn(v);
    else
        static_cast<float *>(p)[i] = v;
}
KERNEL void embed(float *y, const unsigned char *tokens, const float *table, const float *pos,
                  int n, int rows, int d) {
    int i = index1();
    if (i >= n * rows * d)
        return;
    int row = i / d % rows, ch = i % d;
    y[i] = pos[row * d + ch] +
           ((row >= 1 && row <= 90) ? table[tokens[(i / d / rows) * 90 + row - 1] * d + ch] : 0);
}
__device__ __forceinline__ float2 read_pair(const void *x, int i, bool fp16) {
    return fp16 ? __half22float2(*reinterpret_cast<const half2 *>(static_cast<const half *>(x) + i))
                : *reinterpret_cast<const float2 *>(static_cast<const float *>(x) + i);
}

// With a residual, retain the rounded pairs across the warp reduction. Fixed bounds let NVRTC
// unroll their indices into registers. The ordinary RMS path can reread its immutable input.
template <int Pairs = 0>
__device__ __forceinline__ void rms_row(void *y, const void *x, const float *w, int base, int d,
                                        bool half_input, bool half_output, half *res = nullptr,
                                        const half *delta_row = nullptr) {
    half2 saved[Pairs ? Pairs : 1];
    int count = Pairs ? Pairs : (d + 63) / 64;
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < count; ++t) {
        int j = threadIdx.x * 2 + t * 64;
        if (j < d) {
            float2 v = read_pair(x, base + j, half_input);
            if constexpr (Pairs != 0) {
                if (delta_row) {
                    float2 z = read_pair(delta_row, j, true);
                    v.x += z.x;
                    v.y += z.y;
                }
                saved[t] = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<half2 *>(res + base + j) = saved[t];
                v = __half22float2(saved[t]);
            }
            sum += v.x * v.x + v.y * v.y;
        }
    }
    float inv = rsqrtf(warp_sum(sum) / d + 1.e-6f);
#pragma unroll
    for (int t = 0; t < count; ++t) {
        int j = threadIdx.x * 2 + t * 64;
        if (j < d) {
            float2 v;
            if constexpr (Pairs != 0)
                v = __half22float2(saved[t]);
            else
                v = read_pair(x, base + j, half_input);
            float2 g = *reinterpret_cast<const float2 *>(w + j);
            float ox = v.x * inv * g.x, oy = v.y * inv * g.y;
            if (half_output)
                *reinterpret_cast<half2 *>(static_cast<half *>(y) + base + j) = __floats2half2_rn(ox, oy);
            else
                *reinterpret_cast<float2 *>(static_cast<float *>(y) + base + j) = make_float2(ox, oy);
        }
    }
}

KERNEL void residual_rms(half *res, half *norm, const half *x, const half *delta, const float *w,
                         int rows, int seq, int d, int start, int span) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows)
        return;
    int cell = row % seq - start;
    const half *delta_row = unsigned(cell) < unsigned(span)
                                ? delta + (row / seq * span + cell) * d : nullptr;
    if (d <= 256)
        rms_row<4>(norm, x, w, row * d, d, true, true, res, delta_row);
    else if (d <= 512)
        rms_row<8>(norm, x, w, row * d, d, true, true, res, delta_row);
    else if (d <= 1024)
        rms_row<16>(norm, x, w, row * d, d, true, true, res, delta_row);
    else // Model::load caps the inner width at 2048.
        rms_row<32>(norm, x, w, row * d, d, true, true, res, delta_row);
}

KERNEL void rms(void *y, const void *x, const float *w, int rows, int d, int half_input,
                int half_output) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows)
        return;
    if ((d & 1) == 0) {
        rms_row(y, x, w, row * d, d, half_input, half_output);
        return;
    }
    float sum = 0;
    for (int j = threadIdx.x; j < d; j += 32) {
        float v = read_value(x, row * d + j, half_input);
        sum += v * v;
    }
    float inv = rsqrtf(warp_sum(sum) / d + 1.e-6f);
    for (int j = threadIdx.x; j < d; j += 32) {
        float z = read_value(x, row * d + j, half_input) * inv;
        write_value(y, row * d + j, z * w[j], half_output);
    }
}
KERNEL void narrow_linear(void *y, const half *x, const half *w, const float *bias, int m, int n,
                          int k, int half_output) {
    int row = blockIdx.x, col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n)
        return;
    float v = 0;
    for (int j = threadIdx.x; j < k; j += 32)
        v = fmaf(__half2float(x[row * k + j]), __half2float(w[col * k + j]), v);
    v = warp_sum(v);
    if (threadIdx.x == 0)
        // Keep the FP32 accumulator for the WDL head. Other outputs round when stored as half.
        write_value(y, row * n + col, v + (bias ? low(bias[col]) : 0), half_output);
}
KERNEL void slice_rows(void *y, const void *x, int len, int inrows, int outrows, int c, int start,
                       int half_input, int half_output) {
    int i = index1();
    if (i < len)
        write_value(
            y, i,
            read_value(x, (i / (outrows * c) * inrows + start) * c + i % (outrows * c), half_input),
            half_output);
}
KERNEL void residual(void *y, const void *x, const half *delta, const half *ctl, int len, int rows,
                     int c, int start, int span, int fp16) {
    int i = index1();
    if (i >= len)
        return;
    int row = i / c % rows, b = i / c / rows;
    float v = read_value(x, i, fp16);
    if (row >= start && row < start + span) {
        float z = delta[(b * span + row - start) * c + i % c];
        if (ctl)
            z *= 1.f + __half2float(ctl[(b * 3 + 2) * c + i % c]);
        v += z;
    }
    write_value(y, i, v, fp16);
}
KERNEL void modulate(half *y, const float *x, const half *ctl, const float *gain, int rows, int seq,
                     int c) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows)
        return;
    int b = row / seq;
    if ((c & 1) == 0) {
        int base = row * c;
        float sum = 0;
        for (int j = threadIdx.x * 2; j < c; j += 64) {
            float2 v = *reinterpret_cast<const float2 *>(x + base + j);
            sum += v.x * v.x + v.y * v.y;
        }
        float inv = rsqrtf(warp_sum(sum) / c + 1.e-6f);
        for (int j = threadIdx.x * 2; j < c; j += 64) {
            float2 v = *reinterpret_cast<const float2 *>(x + base + j);
            float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(ctl + b * 3 * c + j));
            float2 s0 =
                __half22float2(*reinterpret_cast<const half2 *>(ctl + (b * 3 + 1) * c + j));
            float2 gn = *reinterpret_cast<const float2 *>(gain + j);
            float ox = fmaf(v.x * inv * gn.x, 1.f + g0.x, s0.x);
            float oy = fmaf(v.y * inv * gn.y, 1.f + g0.y, s0.y);
            *reinterpret_cast<half2 *>(y + base + j) = __floats2half2_rn(ox, oy);
        }
        return;
    }
    float sum = 0;
    for (int j = threadIdx.x; j < c; j += 32) {
        float v = x[row * c + j];
        sum += v * v;
    }
    float inv = rsqrtf(warp_sum(sum) / c + 1.e-6f);
    for (int j = threadIdx.x; j < c; j += 32) {
        float g = 1.f + __half2float(ctl[b * 3 * c + j]);
        float v = x[row * c + j] * inv * gain[j];
        y[row * c + j] = __float2half_rn(fmaf(v, g, __half2float(ctl[(b * 3 + 1) * c + j])));
    }
}
KERNEL void activation(half *y, const half *x, int rows, int c, int gate) {
    int row = blockIdx.y, ch = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (ch >= c)
        return;
    const half *src = x + row * (gate ? 2 * c : c);
    if ((c & 1) == 0) {
        float2 a = __half22float2(*reinterpret_cast<const half2 *>(src + ch));
        float av = siluf(a.x), bv = siluf(a.y);
        if (gate) {
            float2 v = __half22float2(*reinterpret_cast<const half2 *>(src + c + ch));
            av *= v.x;
            bv *= v.y;
        }
        *reinterpret_cast<half2 *>(y + row * c + ch) = __floats2half2_rn(av, bv);
    } else {
        for (int j = ch; j < min(ch + 2, c); j++)
            y[row * c + j] =
                __float2half_rn(siluf(src[j]) * (gate ? __half2float(src[c + j]) : 1.f));
    }
}
KERNEL void rope(half *y, const half *x, const float *gain_q, const float *gain_k,
                 const float *angles, int rows, int seq, int d, int heads) {
    int hrow = blockIdx.x * blockDim.y + threadIdx.y;
    if (hrow >= rows * heads)
        return;
    int row = hrow / heads, head = hrow % heads, dh = d / heads, j = threadIdx.x;
    int base = row * 3 * d + head * dh;
    int s = row % seq;
    y[base + j] = rope_channel(x[base + j], gain_q, angles, s, head, heads, dh, j);
    y[base + d + j] = rope_channel(x[base + d + j], gain_k, angles, s, head, heads, dh, j);
    y[base + 2 * d + j] = x[base + 2 * d + j];
}
KERNEL void attention(half *y, const half *x, int n, int seq, int d, int heads) {
    // One block stages the keys and values of one head for all its queries.
    extern __shared__ float kv[];
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, warp = threadIdx.y;
    int dh = d / heads, base = b * seq * 3 * d + h * dh;
    for (int t = warp; t < seq; t += blockDim.y) {
        kv[t * dh + lane] = x[base + t * 3 * d + d + lane];
        kv[(seq + t) * dh + lane] = x[base + t * 3 * d + 2 * d + lane];
    }
    __syncthreads();
    for (int row = warp; row < seq; row += blockDim.y) {
        float q = x[base + row * 3 * d + lane], max_score = -CUDART_INF_F, den = 0, acc = 0;
        for (int t = 0; t < seq; t++) {
            float score = warp_sum(q * kv[t * dh + lane]) * rsqrtf(float(dh));
            float next = fmaxf(score, max_score);
            float old = expf(max_score - next), p = expf(score - next);
            den = den * old + p;
            acc = acc * old + p * kv[(seq + t) * dh + lane];
            max_score = next;
        }
        y[(b * seq + row) * d + h * dh + lane] = low(acc / den);
    }
}
KERNEL void depthwise(half *y, const half *att, const half *qkv, const float *w, int len, int s,
                      int d) {
    int i = index1();
    if (i >= len)
        return;
    int row = i / d % s - 1, ch = i % d, b = i / d / s;
    y[i] = depthwise_value(att[i], qkv + ((b * s + 1) * 3 + 2) * d + ch, 3 * d,
                           w + ch * 9, row);
}
KERNEL void ray(half *y, const half *vgd, int scan_len, int d, int groups, int src_rows, int start) {
    int i = index1();
    if (i >= scan_len)
        return;
    int ch = i % d;
    int line = (i / d) % 18;
    int b = (i / d) / 18;
    int width = 8 * groups;
    int stride = 2 * d + width;
    int group = ch / (d / width);
    int dir = group / groups;
    const int dr[8] = {0, 0, 1, -1, 1, -1, 1, -1}, dc[8] = {1, -1, 0, 0, 1, -1, -1, 1};
    int r = 0, c = 0;
    if (dir == 0) {
        if (line >= 10)
            return;
        r = line;
        c = 0;
    } else if (dir == 1) {
        if (line >= 10)
            return;
        r = line;
        c = 8;
    } else if (dir == 2) {
        if (line >= 9)
            return;
        r = 0;
        c = line;
    } else if (dir == 3) {
        if (line >= 9)
            return;
        r = 9;
        c = line;
    } else if (dir == 4) {
        r = line < 9 ? 0 : line - 8;
        c = line < 9 ? line : 0;
    } else if (dir == 5) {
        r = line < 9 ? 9 : 17 - line;
        c = line < 9 ? line : 8;
    } else if (dir == 6) {
        r = line < 9 ? 0 : line - 8;
        c = line < 9 ? line : 8;
    } else {
        r = line < 9 ? 9 : 17 - line;
        c = line < 9 ? line : 0;
    }
    float running = 0.f;
    while (unsigned(r) < 10 && unsigned(c) < 9) {
        int cell = r * 9 + c;
        int idx = b * 90 + cell;
        int cur = (b * src_rows + start + cell) * stride;
        y[idx * d + ch] =
            __float2half_rn(running * siluf(__half2float(vgd[cur + d + ch])));
        float dec = 1.f / (1.f + __expf(-__half2float(vgd[cur + 2 * d + group])));
        running = fmaf(running, dec, __half2float(vgd[cur + ch]));
        r += dr[dir];
        c += dc[dir];
    }
}
KERNEL void pool(float *y, const float *cells, int len, int d) {
    int i = index1();
    if (i >= len)
        return;
    int j = i % d, b = i / (2 * d);
    float sum = 0, mx = -CUDART_INF_F;
    for (int k = 0; k < 90; k++) {
        float x = cells[(b * 90 + k) * d + j];
        sum += x;
        mx = fmaxf(mx, x);
    }
    y[i] = i / d % 2 ? mx : sum / 90.f;
}
KERNEL void policy_log_softmax(float *y, const half *qk, const unsigned char *legal,
                               const unsigned short *moves, const float *tau_ptr, int actions,
                               int d) {
    __shared__ unsigned short s_acts[2062];
    __shared__ float s_logits[2062];
    __shared__ int s_n_legal;
    __shared__ float s_warp[8];
    __shared__ float s_bcast;

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (tid == 0)
        s_n_legal = 0;
    __syncthreads();

    int row_off = b * actions;
    for (int a = tid; a < actions; a += 256) {
        if (legal[row_off + a]) {
            int idx = atomicAdd(&s_n_legal, 1);
            s_acts[idx] = static_cast<unsigned short>(a);
        } else {
            y[row_off + a] = -CUDART_INF_F;
        }
    }
    __syncthreads();

    int nl = s_n_legal;
    if (nl == 0)
        return;

    int stride = 2 * d;
    float scale = rsqrtf(float(d));
    for (int idx = warp; idx < nl; idx += 8) {
        int a = s_acts[idx];
        const half *q = qk + (b * 90 + moves[a * 2]) * stride;
        const half *k = qk + (b * 90 + moves[a * 2 + 1]) * stride + d;
        float sum = 0.f;
        if ((d & 1) == 0) {
            for (int ch = lane * 2; ch < d; ch += 64) {
                float2 qf = __half22float2(*reinterpret_cast<const half2 *>(q + ch));
                float2 kf = __half22float2(*reinterpret_cast<const half2 *>(k + ch));
                sum = fmaf(qf.x, kf.x, sum);
                sum = fmaf(qf.y, kf.y, sum);
            }
        } else {
            for (int ch = lane; ch < d; ch += 32)
                sum = fmaf(__half2float(q[ch]), __half2float(k[ch]), sum);
        }
        sum = warp_sum(sum);
        if (lane == 0)
            s_logits[idx] = sum * scale;
    }
    __syncthreads();

    float tau = *tau_ptr;
    float tmax = -CUDART_INF_F;
    for (int idx = tid; idx < nl; idx += 256)
        tmax = fmaxf(tmax, s_logits[idx]);
    for (int s = 16; s; s >>= 1)
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, s));
    if (lane == 0)
        s_warp[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? s_warp[lane] : -CUDART_INF_F;
        for (int s = 16; s; s >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, s));
        if (lane == 0)
            s_bcast = v;
    }
    __syncthreads();

    float raw_max = s_bcast;
    float tsum = 0.f;
    for (int idx = tid; idx < nl; idx += 256)
        tsum += expf((s_logits[idx] - raw_max) / tau);
    for (int s = 16; s; s >>= 1)
        tsum += __shfl_xor_sync(0xffffffff, tsum, s);
    if (lane == 0)
        s_warp[warp] = tsum;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? s_warp[lane] : 0.f;
        for (int s = 16; s; s >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, s);
        if (lane == 0)
            s_bcast = logf(v);
    }
    __syncthreads();

    float log_z = s_bcast;
    for (int idx = tid; idx < nl; idx += 256) {
        int a = s_acts[idx];
        y[row_off + a] = (s_logits[idx] - raw_max) / tau - log_z;
    }
}
KERNEL void wdl_finish(float *value, float *draw, const float *wdl, int n) {
    int i = index1();
    if (i >= n)
        return;
    float l0 = wdl[3 * i];
    float l1 = wdl[3 * i + 1];
    float l2 = wdl[3 * i + 2];
    float mx = fmaxf(l0, fmaxf(l1, l2));
    float loss = expf(l0 - mx);
    float tie = expf(l1 - mx);
    float win = expf(l2 - mx);
    float sum = loss + tie + win;
    value[i] = (win - loss) / sum;
    draw[i] = tie / sum;
}
