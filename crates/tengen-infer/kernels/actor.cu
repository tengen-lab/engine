// Build-time source for the embedded CUDA Driver API modules. No CUDA runtime is linked by the
// client.
#include <cuda_fp16.h>
#include <math_constants.h>

#define KERNEL extern "C" __global__
__device__ inline float low(float v) { return __half2float(__float2half_rn(v)); }
__device__ inline float siluf(float v) { return v * __frcp_rn(1.f + __expf(-v)); }
__device__ inline int index1() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ inline float warp_sum(float v) {
    for (int s = 16; s; s >>= 1)
        v += __shfl_down_sync(0xffffffff, v, s);
    return __shfl_sync(0xffffffff, v, 0);
}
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
KERNEL void rms(void *y, const void *x, const float *w, int rows, int d, int half_input,
                int half_output) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows)
        return;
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
    float sum = 0;
    for (int j = threadIdx.x; j < c; j += 32) {
        float v = x[row * c + j];
        sum += v * v;
    }
    float inv = rsqrtf(warp_sum(sum) / c + 1.e-6f);
    int b = row / seq;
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
    float q = x[base + j], k = x[base + d + j];
    float qi = rsqrtf(warp_sum(q * q) / dh + 1e-6f), ki = rsqrtf(warp_sum(k * k) / dh + 1e-6f);
    q = q * qi * gain_q[j];
    k = k * ki * gain_k[j];
    if (s >= 1 && s <= 90) {
        int a = ((s - 1) * heads + head) * dh + 2 * (j % (dh / 2));
        float cs = angles[a], sn = angles[a + 1];
        float qp = __shfl_xor_sync(0xffffffff, q, dh / 2),
              kp = __shfl_xor_sync(0xffffffff, k, dh / 2);
        float sign = j < dh / 2 ? -1.f : 1.f;
        q = fmaf(sign * qp, sn, q * cs);
        k = fmaf(sign * kp, sn, k * cs);
    }
    y[base + j] = q;
    y[base + d + j] = k;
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
    float v = att[i];
    if (row >= 0 && row < 90) {
        float sum = 0;
        for (int kr = 0; kr < 3; kr++)
            for (int kc = 0; kc < 3; kc++) {
                int rr = row / 9 + kr - 1, cc = row % 9 + kc - 1;
                if (unsigned(rr) < 10 && unsigned(cc) < 9)
                    sum = fmaf(qkv[((b * s + rr * 9 + cc + 1) * 3 + 2) * d + ch],
                               w[ch * 9 + kr * 3 + kc], sum);
            }
        v = low(v + low(sum));
    }
    y[i] = v;
}
KERNEL void ray(half *y, const half *v, const half *gate, const half *decay, int len, int d,
                int groups) {
    int i = index1();
    if (i >= len)
        return;
    int cell = i / d % 90, ch = i % d, b = i / d / 90;
    int group = ch / (d / (8 * groups)), dir = group / groups;
    const int dr[8] = {0, 0, 1, -1, 1, -1, 1, -1}, dc[8] = {1, -1, 0, 0, 1, -1, -1, 1};
    int r = cell / 9 - dr[dir], c = cell % 9 - dc[dir];
    float sum = 0, factor = 1;
    while (unsigned(r) < 10 && unsigned(c) < 9) {
        int prev = (b * 90 + r * 9 + c);
        sum = fmaf(factor, v[prev * d + ch], sum);
        factor *= 1.f / (1.f + __expf(-__half2float(decay[prev * 8 * groups + group])));
        r -= dr[dir];
        c -= dc[dir];
    }
    y[i] = __float2half_rn(sum * siluf(gate[i]));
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
KERNEL void policy(float *y, const half *q, const half *k, const unsigned char *legal,
                   const unsigned short *moves, int n, int actions, int d) {
    int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= n * actions)
        return;
    if (!legal[i]) {
        if (threadIdx.x == 0)
            y[i] = -CUDART_INF_F;
        return;
    }
    int j = i % actions, b = i / actions;
    int src = (b * 90 + moves[j * 2]) * d, dst = (b * 90 + moves[j * 2 + 1]) * d;
    float sum = 0;
    for (int ch = threadIdx.x; ch < d; ch += 32)
        sum = fmaf(q[src + ch], k[dst + ch], sum);
    sum = warp_sum(sum);
    if (threadIdx.x == 0)
        y[i] = sum * rsqrtf(float(d));
}
