// CUTLASS is used at release build time only. All parameter blocks are formed on the GPU.
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
using F = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Mma = cutlass::gemm::GemmShape<16, 8, 8>;
using Out = cutlass::epilogue::thread::LinearCombination<F, 8, float, float>;
template <int Width>
using Product = typename cutlass::gemm::kernel::DefaultGemm<
    F, Row, 8, F, Col, 8, F, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<64, Width, 32>, cutlass::gemm::GemmShape<32, Width / 2, 32>, Mma, Out,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, 2, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;
template <int Width>
__device__ inline void product(F *out, F *a, F *w, F *bias, int m, int n, int k) {
    using K = Product<Width>;
    __shared__ typename K::SharedStorage storage;
    cutlass::gemm::GemmCoord shape(m, n, k), grid((m + 63) / 64, (n + Width - 1) / Width, 1);
    typename K::Params p(shape, grid, {a, Row(k)}, {w, Col(k)},
                         {bias ? bias : out, Row(bias ? 0 : n)}, {out, Row(n)},
                         Out::Params(1.f, bias ? 1.f : 0.f));
    K{}(p, storage);
}
extern "C" __global__ __launch_bounds__(128) void gemm(F *out, F *a, F *w, F *bias, int m, int n,
                                                       int k) {
    product<64>(out, a, w, bias, m, n, k);
}
extern "C" __global__ __launch_bounds__(128) void wide_gemm(F *out, F *a, F *w, F *bias, int m,
                                                            int n, int k) {
    product<128>(out, a, w, bias, m, n, k);
}

#include <mma.h>
#include <math_constants.h>
using namespace nvcuda;
extern "C" __global__ void tiled_attention(half *y, const half *qkv, int n, int seq, int d,
                                           int heads) {
    // Each block reuses its keys and values for 32 queries. Both products accumulate in FP32.
    constexpr int L = 112, D = 32, Q = 32;
    union Rows {
        float score[L];
        half probability[2 * L];
    };
    union WorkArea {
        Rows weights[Q];
        float partial[Q][D];
    };
    union Query {
        half q[Q][D];
        float result[Q][D];
    };
    __shared__ __align__(32) Query work;
    __shared__ __align__(32) half k[L][D], v[L][D];
    __shared__ __align__(32) WorkArea shared_scratch;
    Rows *weights = shared_scratch.weights;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, b = blockIdx.x, h = blockIdx.y,
        begin = blockIdx.z * Q;
    int end = (seq + 15) / 16 * 16, offset = b * seq * 3 * d + h * D;
    for (int i = tid; i < end * D; i += blockDim.x) {
        int row = i / D, j = i % D;
        k[row][j] = row < seq ? qkv[offset + row * 3 * d + d + j] : __float2half_rn(0);
        v[row][j] = row < seq ? qkv[offset + row * 3 * d + 2 * d + j] : __float2half_rn(0);
    }
    for (int i = tid; i < Q * D; i += blockDim.x) {
        int row = begin + i / D;
        work.q[i / D][i % D] = row < seq ? qkv[offset + row * 3 * d + i % D] : __float2half_rn(0);
    }
    __syncthreads();
    const int tiles = end / 16;
    for (int tile = warp; tile < 2 * tiles; tile += 8) {
        int qr = 16 * (tile / tiles), kr = 16 * (tile % tiles);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        for (int j = 0; j < D; j += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bmat;
            wmma::load_matrix_sync(a, &work.q[qr][j], D);
            wmma::load_matrix_sync(bmat, &k[kr][j], D);
            wmma::mma_sync(acc, a, bmat, acc);
        }
        wmma::store_matrix_sync(&weights[qr].score[kr], acc, L, wmma::mem_row_major);
    }
    __syncthreads();
    for (int row = warp; row < Q; row += 8) {
        float vals[4];
        float mx = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = lane + 32 * i;
            vals[i] = t < seq ? weights[row].score[t] * 0.1767766952966369f : -CUDART_INF_F;
            mx = fmaxf(mx, vals[i]);
        }
        for (int s = 16; s; s >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
        float den = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            vals[i] = __expf(vals[i] - mx);
            den += vals[i];
        }
        for (int s = 16; s; s >>= 1)
            den += __shfl_xor_sync(0xffffffff, den, s);
        float inv = __frcp_rn(den);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = lane + 32 * i;
            if (t < end)
                weights[row].probability[t] = __float2half_rn(vals[i] * inv);
        }
    }
    __syncthreads();
    {
        int w = warp & 3;
        int qr = (w / 2) * 16, j = (w % 2) * 16;
        int t_start = (warp >> 2) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        for (int t = t_start; t < end; t += 32) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bmat;
            wmma::load_matrix_sync(a, &weights[qr].probability[t], 2 * L);
            wmma::load_matrix_sync(bmat, &v[t][j], D);
            wmma::mma_sync(acc, a, bmat, acc);
        }
        // Synchronize before warps 4..7 repurpose shared_scratch.partial over weights.
        __syncthreads();
        if (warp < 4) {
            wmma::store_matrix_sync(&work.result[qr][j], acc, D, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync(&shared_scratch.partial[qr][j], acc, D, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int i = tid; i < Q * D; i += blockDim.x) {
        int r = i / D, c = i % D, row = begin + r;
        if (row < seq)
            y[(b * seq + row) * d + h * D + c] =
                __float2half_rn(work.result[r][c] + shared_scratch.partial[r][c]);
    }
}

extern "C" __global__ void tiled_attention_full(half *y, const half *qkv, int n, int seq, int d,
                                                int heads) {
    // Stage K and V once for seq <= 96 and loop over all Q tiles with all 8 warps active.
    constexpr int L = 96, D = 32, Q = 32;
    union Rows {
        float score[L];
        half probability[2 * L];
    };
    union WorkArea {
        Rows weights[Q];
        float partial[Q][D];
    };
    union Query {
        half q[Q][D];
        float result[Q][D];
    };
    __shared__ __align__(32) Query work;
    __shared__ __align__(32) half k[L][D], v[L][D];
    __shared__ __align__(32) WorkArea shared_scratch;
    Rows *weights = shared_scratch.weights;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, b = blockIdx.x, h = blockIdx.y;
    int end = (seq + 15) / 16 * 16, offset = b * seq * 3 * d + h * D;
    for (int i = tid; i < end * D; i += blockDim.x) {
        int row = i / D, j = i % D;
        k[row][j] = row < seq ? qkv[offset + row * 3 * d + d + j] : __float2half_rn(0);
        v[row][j] = row < seq ? qkv[offset + row * 3 * d + 2 * d + j] : __float2half_rn(0);
    }
    const int tiles = end / 16;
    for (int begin = 0; begin < seq; begin += Q) {
        for (int i = tid; i < Q * D; i += blockDim.x) {
            int row = begin + i / D;
            work.q[i / D][i % D] = row < seq ? qkv[offset + row * 3 * d + i % D] : __float2half_rn(0);
        }
        __syncthreads();
        for (int tile = warp; tile < 2 * tiles; tile += 8) {
            int qr = 16 * (tile / tiles), kr = 16 * (tile % tiles);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
            for (int j = 0; j < D; j += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bmat;
                wmma::load_matrix_sync(a, &work.q[qr][j], D);
                wmma::load_matrix_sync(bmat, &k[kr][j], D);
                wmma::mma_sync(acc, a, bmat, acc);
            }
            wmma::store_matrix_sync(&weights[qr].score[kr], acc, L, wmma::mem_row_major);
        }
        __syncthreads();
        for (int row = warp; row < Q; row += 8) {
            float vals[3];
            float mx = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 3; i++) {
                int t = lane + 32 * i;
                vals[i] = t < seq ? weights[row].score[t] * 0.1767766952966369f : -CUDART_INF_F;
                mx = fmaxf(mx, vals[i]);
            }
            for (int s = 16; s; s >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
            float den = 0;
#pragma unroll
            for (int i = 0; i < 3; i++) {
                vals[i] = __expf(vals[i] - mx);
                den += vals[i];
            }
            for (int s = 16; s; s >>= 1)
                den += __shfl_xor_sync(0xffffffff, den, s);
            float inv = __frcp_rn(den);
#pragma unroll
            for (int i = 0; i < 3; i++) {
                int t = lane + 32 * i;
                if (t < end)
                    weights[row].probability[t] = __float2half_rn(vals[i] * inv);
            }
        }
        __syncthreads();
        {
            int w = warp & 3;
            int qr = (w / 2) * 16, j = (w % 2) * 16;
            int t_start = (warp >> 2) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
            for (int t = t_start; t < end; t += 32) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bmat;
                wmma::load_matrix_sync(a, &weights[qr].probability[t], 2 * L);
                wmma::load_matrix_sync(bmat, &v[t][j], D);
                wmma::mma_sync(acc, a, bmat, acc);
            }
            __syncthreads();
            if (warp < 4) {
                wmma::store_matrix_sync(&work.result[qr][j], acc, D, wmma::mem_row_major);
            } else {
                wmma::store_matrix_sync(&shared_scratch.partial[qr][j], acc, D, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int i = tid; i < Q * D; i += blockDim.x) {
            int r = i / D, c = i % D, row = begin + r;
            if (row < seq)
                y[(b * seq + row) * d + h * D + c] =
                    __float2half_rn(work.result[r][c] + shared_scratch.partial[r][c]);
        }
        __syncthreads();
    }
}
