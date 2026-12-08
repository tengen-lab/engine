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
#include "attention.cuh"
using namespace nvcuda;
// Matrix tiles begin at multiples of 16 rows/columns. D_PAD and 2*L_PAD are
// multiples of eight halves, and L_PAD and D are multiples of four floats.
template <int L, bool Full>
__device__ __forceinline__ void attention_tiles(half *y, const half *qkv, int seq, int d,
                                                int heads, const float *gain_q, const float *gain_k,
                                                const float *angles, const float *dw,
                                                int board_rows, int board_cols) {
    constexpr int L_PAD = L + 4, D = 32, D_PAD = 40, Q = 32, Steps = (L + 31) / 32;
    union Rows {
        float score[L_PAD];
        half probability[2 * L_PAD];
    };
    union WorkArea {
        Rows weights[Q];
        float partial[Q][D];
    };
    union Query {
        half q[Q][D_PAD];
        float result[Q][D];
    };
    __shared__ __align__(32) Query work;
    __shared__ __align__(32) half k[L][D_PAD], v[L][D_PAD];
    __shared__ __align__(32) WorkArea shared_scratch;
    static_assert(sizeof(Query) == Q * D * sizeof(float), "Q staging must fit inside result storage");
    static_assert(sizeof(WorkArea) == Q * L_PAD * sizeof(float), "unexpected weight row padding");
    static_assert(!Full || sizeof(work) + sizeof(k) + sizeof(v) + sizeof(shared_scratch) == 32256,
                  "full-sequence attention shared memory budget");
    Rows *weights = shared_scratch.weights;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, b = blockIdx.x, h = blockIdx.y;
    int end = (seq + 15) / 16 * 16, offset = b * seq * 3 * d + h * D;
    int n_cells = board_rows * board_cols;
    constexpr int vectors = D / 8;
    for (int i = tid; i < end * vectors; i += blockDim.x) {
        int row = i / vectors, j = (i % vectors) * 8;
        int src = offset + row * 3 * d + j;
        *reinterpret_cast<uint4 *>(&k[row][j]) =
            row < seq ? *reinterpret_cast<const uint4 *>(qkv + src + d) : uint4{};
        *reinterpret_cast<uint4 *>(&v[row][j]) =
            row < seq ? *reinterpret_cast<const uint4 *>(qkv + src + 2 * d) : uint4{};
    }
    if (gain_k) {
        __syncthreads();
        for (int row = warp; row < seq; row += 8)
            k[row][lane] = rope_channel(k[row][lane], gain_k, angles, row, h, heads, D, lane, n_cells);
    }
    const int tiles = end / 16;
    int first = Full ? 0 : blockIdx.z * Q;
    int last = Full ? seq : first + Q;
    for (int begin = first; begin < last; begin += Q) {
        for (int i = tid; i < Q * vectors; i += blockDim.x) {
            int r = i / vectors, j = (i % vectors) * 8, row = begin + r;
            *reinterpret_cast<uint4 *>(&work.q[r][j]) =
                row < seq ? *reinterpret_cast<const uint4 *>(qkv + offset + row * 3 * d + j) : uint4{};
        }
        __syncthreads();
        if (gain_q) {
            for (int r = warp; r < Q && begin + r < seq; r += 8) {
                work.q[r][lane] = rope_channel(work.q[r][lane], gain_q, angles, begin + r,
                                               h, heads, D, lane, n_cells);
            }
            __syncthreads();
        }
        for (int tile = warp; tile < 2 * tiles; tile += 8) {
            int qr = 16 * (tile / tiles), kr = 16 * (tile % tiles);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
            for (int j = 0; j < D; j += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bmat;
                wmma::load_matrix_sync(a, &work.q[qr][j], D_PAD);
                wmma::load_matrix_sync(bmat, &k[kr][j], D_PAD);
                wmma::mma_sync(acc, a, bmat, acc);
            }
            wmma::store_matrix_sync(&weights[qr].score[kr], acc, L_PAD, wmma::mem_row_major);
        }
        __syncthreads();
        for (int row = warp; row < Q; row += 8) {
            float vals[Steps];
            float mx = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < Steps; i++) {
                int t = lane + 32 * i;
                vals[i] = t < seq ? weights[row].score[t] * 0.1767766952966369f : -CUDART_INF_F;
                mx = fmaxf(mx, vals[i]);
            }
            for (int s = 16; s; s >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
            float den = 0;
#pragma unroll
            for (int i = 0; i < Steps; i++) {
                vals[i] = __expf(vals[i] - mx);
                den += vals[i];
            }
            for (int s = 16; s; s >>= 1)
                den += __shfl_xor_sync(0xffffffff, den, s);
            float inv = __frcp_rn(den);
#pragma unroll
            for (int i = 0; i < Steps; i++) {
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
                wmma::load_matrix_sync(a, &weights[qr].probability[t], 2 * L_PAD);
                wmma::load_matrix_sync(bmat, &v[t][j], D_PAD);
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
            if (row < seq) {
                int ch = h * D + c;
                half att = __float2half_rn(work.result[r][c] + shared_scratch.partial[r][c]);
                y[(b * seq + row) * d + ch] = dw
                    ? depthwise_value(att, &v[1][c], D_PAD, dw + ch * 9, row - 1, board_rows, board_cols)
                    : att;
            }
        }
        if constexpr (Full)
            __syncthreads();
    }
}

// At small batches the query tiles run in separate CTAs to expose more parallel work.
extern "C" __global__ void tiled_attention(half *y, const half *qkv, int n, int seq, int d,
                                           int heads, const float *gain_q, const float *gain_k,
                                           const float *angles, const float *dw,
                                           int board_rows, int board_cols) {
    attention_tiles<112, false>(y, qkv, seq, d, heads, gain_q, gain_k, angles, dw, board_rows, board_cols);
}

extern "C" __global__ void tiled_attention_full(half *y, const half *qkv, int n, int seq, int d,
                                                int heads, const float *gain_q, const float *gain_k,
                                                const float *angles, const float *dw,
                                                int board_rows, int board_cols) {
    attention_tiles<96, true>(y, qkv, seq, d, heads, gain_q, gain_k, angles, dw, board_rows, board_cols);
}

// Long-sequence (112 < seq <= 256, e.g. 15x15 Gomoku) tiled attention fitting in 39,168 B static SMEM
// by aliasing K and V staging across the two phases and processing Q=16 query rows per CTA.
// Launch grid is (q_tiles, heads, batch) so all Q-tiles of a board co-schedule while QKV stays L2-hot.
extern "C" __global__ void tiled_attention_256(half *y, const half *qkv, int n, int seq, int d,
                                               int heads, const float *gain_q, const float *gain_k,
                                               const float *angles, const float *dw,
                                               int board_rows, int board_cols) {
    constexpr int L = 256, L_PAD = L + 4, D = 32, D_PAD = 40, Q = 16, Steps = L / 32;
    union Rows {
        float score[L_PAD];
        half probability[2 * L_PAD];
    };
    union WorkArea {
        Rows weights[Q];
        float partial[3][Q][D];
    };
    union Query {
        half q[Q][D_PAD];
        float result[Q][D];
    };
    union KvStage {
        half k[L][D_PAD];
        half v[L][D_PAD];
    };
    __shared__ __align__(32) Query work;
    __shared__ __align__(32) KvStage kv;
    __shared__ __align__(32) WorkArea shared_scratch;
    static_assert(sizeof(Query) == Q * D * sizeof(float), "Q staging must fit inside result storage");
    static_assert(sizeof(WorkArea) == Q * L_PAD * sizeof(float), "unexpected weight row padding");
    static_assert(sizeof(work) + sizeof(kv) + sizeof(shared_scratch) == 39168,
                  "256-token attention shared memory budget");

    Rows *weights = shared_scratch.weights;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, b = blockIdx.z, h = blockIdx.y;
    int end = (seq + 15) / 16 * 16, offset = b * seq * 3 * d + h * D;
    int n_cells = board_rows * board_cols;
    constexpr int vectors = D / 8;
    int begin = blockIdx.x * Q;

    for (int i = tid; i < end * vectors; i += blockDim.x) {
        int row = i / vectors, j = (i % vectors) * 8;
        int src = offset + row * 3 * d + j;
        *reinterpret_cast<uint4 *>(&kv.k[row][j]) =
            row < seq ? *reinterpret_cast<const uint4 *>(qkv + src + d) : uint4{};
    }
    for (int i = tid; i < Q * vectors; i += blockDim.x) {
        int r = i / vectors, j = (i % vectors) * 8, row = begin + r;
        *reinterpret_cast<uint4 *>(&work.q[r][j]) =
            row < seq ? *reinterpret_cast<const uint4 *>(qkv + offset + row * 3 * d + j) : uint4{};
    }
    __syncthreads();

    if (gain_k) {
        for (int row = warp; row < seq; row += 8)
            kv.k[row][lane] = rope_channel(kv.k[row][lane], gain_k, angles, row, h, heads, D, lane, n_cells);
    }
    if (gain_q) {
        for (int r = warp; r < Q && begin + r < seq; r += 8)
            work.q[r][lane] = rope_channel(work.q[r][lane], gain_q, angles, begin + r, h, heads, D, lane, n_cells);
    }
    if (gain_k || gain_q)
        __syncthreads();

    const int tiles = end / 16;
    for (int tile = warp; tile < tiles; tile += 8) {
        int kr = 16 * tile;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        for (int j = 0; j < D; j += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bmat;
            wmma::load_matrix_sync(a, &work.q[0][j], D_PAD);
            wmma::load_matrix_sync(bmat, &kv.k[kr][j], D_PAD);
            wmma::mma_sync(acc, a, bmat, acc);
        }
        wmma::store_matrix_sync(&weights[0].score[kr], acc, L_PAD, wmma::mem_row_major);
    }
    __syncthreads();

    for (int row = warp; row < Q; row += 8) {
        float vals[Steps];
        float mx = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < Steps; i++) {
            int t = lane + 32 * i;
            vals[i] = t < seq ? weights[row].score[t] * 0.1767766952966369f : -CUDART_INF_F;
            mx = fmaxf(mx, vals[i]);
        }
        for (int s = 16; s; s >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
        float den = 0;
#pragma unroll
        for (int i = 0; i < Steps; i++) {
            vals[i] = __expf(vals[i] - mx);
            den += vals[i];
        }
        for (int s = 16; s; s >>= 1)
            den += __shfl_xor_sync(0xffffffff, den, s);
        float inv = __frcp_rn(den);
#pragma unroll
        for (int i = 0; i < Steps; i++) {
            int t = lane + 32 * i;
            if (t < end)
                weights[row].probability[t] = __float2half_rn(vals[i] * inv);
        }
    }
    for (int i = tid; i < end * vectors; i += blockDim.x) {
        int row = i / vectors, j = (i % vectors) * 8;
        int src = offset + row * 3 * d + j;
        *reinterpret_cast<uint4 *>(&kv.v[row][j]) =
            row < seq ? *reinterpret_cast<const uint4 *>(qkv + src + 2 * d) : uint4{};
    }
    __syncthreads();

    {
        int j = (warp & 1) * 16;
        int split = warp >> 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        for (int t = split * 16; t < end; t += 64) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bmat;
            wmma::load_matrix_sync(a, &weights[0].probability[t], 2 * L_PAD);
            wmma::load_matrix_sync(bmat, &kv.v[t][j], D_PAD);
            wmma::mma_sync(acc, a, bmat, acc);
        }
        __syncthreads();
        if (split == 0) {
            wmma::store_matrix_sync(&work.result[0][j], acc, D, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync(&shared_scratch.partial[split - 1][0][j], acc, D, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int i = tid; i < Q * D; i += blockDim.x) {
        int r = i / D, c = i % D, row = begin + r;
        if (row < seq) {
            int ch = h * D + c;
            float sum = (work.result[r][c] + shared_scratch.partial[1][r][c])
                        + (shared_scratch.partial[0][r][c] + shared_scratch.partial[2][r][c]);
            half att = __float2half_rn(sum);
            y[(b * seq + row) * d + ch] = dw
                ? depthwise_value(att, &kv.v[1][c], D_PAD, dw + ch * 9, row - 1, board_rows, board_cols)
                : att;
        }
    }
}
