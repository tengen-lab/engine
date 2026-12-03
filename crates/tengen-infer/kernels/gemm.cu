// CUTLASS is used at release build time only. All parameter blocks are formed on the GPU.
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
using F = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<64, 64, 32>;
using Warp = cutlass::gemm::GemmShape<32, 32, 32>;
using Mma = cutlass::gemm::GemmShape<16, 8, 8>;
using Out = cutlass::epilogue::thread::LinearCombination<F, 8, float, float>;
using K = typename cutlass::gemm::kernel::DefaultGemm<
    F, Row, 8, F, Col, 8, F, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, Tile,
    Warp, Mma, Out, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, 2, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;
extern "C" __global__ __launch_bounds__(128) void gemm(F *out, F *a, F *w, F *bias, int m, int n,
                                                       int k) {
    __shared__ K::SharedStorage storage;
    cutlass::gemm::GemmCoord shape(m, n, k), grid((m + 63) / 64, (n + 63) / 64, 1);
    K::Params p(shape, grid, {a, Row(k)}, {w, Col(k)}, {bias ? bias : out, Row(bias ? 0 : n)},
                {out, Row(n)}, Out::Params(1.f, bias ? 1.f : 0.f));
    K{}(p, storage);
}

#include <mma.h>
#include <math_constants.h>
using namespace nvcuda;
extern "C" __global__ void tiled_attention(float *y, const float *qkv, int n, int seq, int d,
                                           int heads) {
    // A block handles 16 queries of one head. The current Xiangqi models have 32 channels per head.
    constexpr int L = 112, D = 32;
    __shared__ __align__(32) half q[16][D], k[L][D], v[L][D], p[16][L];
    __shared__ __align__(32) float scores[16][L], result[16][D];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, b = blockIdx.x, h = blockIdx.y,
        begin = blockIdx.z * 16;
    int end = (seq + 15) / 16 * 16, offset = b * seq * 3 * d + h * D;
    for (int i = tid; i < end * D; i += blockDim.x) {
        int row = i / D, j = i % D;
        k[row][j] = __float2half_rn(row < seq ? qkv[offset + row * 3 * d + d + j] : 0);
        v[row][j] = __float2half_rn(row < seq ? qkv[offset + row * 3 * d + 2 * d + j] : 0);
    }
    for (int i = tid; i < 16 * D; i += blockDim.x) {
        int row = begin + i / D, j = i % D;
        q[i / D][j] = __float2half_rn(row < seq ? qkv[offset + row * 3 * d + j] : 0);
    }
    __syncthreads();
    for (int t = warp * 16; t < end; t += blockDim.x / 32 * 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        for (int j = 0; j < D; j += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bmat;
            wmma::load_matrix_sync(a, &q[0][j], D);
            wmma::load_matrix_sync(bmat, &k[t][j], D);
            wmma::mma_sync(acc, a, bmat, acc);
        }
        wmma::store_matrix_sync(&scores[0][t], acc, L, wmma::mem_row_major);
    }
    __syncthreads();
    for (int row = warp; row < 16; row += blockDim.x / 32) {
        float vals[4];
        float mx = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = lane + 32 * i;
            vals[i] = t < seq ? scores[row][t] * 0.1767766952966369f : -CUDART_INF_F;
            mx = fmaxf(mx, vals[i]);
        }
        for (int s = 16; s; s >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s));
        float den = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            vals[i] = expf(vals[i] - mx);
            den += vals[i];
        }
        for (int s = 16; s; s >>= 1)
            den += __shfl_xor_sync(0xffffffff, den, s);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int t = lane + 32 * i;
            if (t < end)
                p[row][t] = __float2half_rn(vals[i] / den);
        }
    }
    __syncthreads();
    if (warp < 2) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        for (int t = 0; t < end; t += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bmat;
            wmma::load_matrix_sync(a, &p[0][t], L);
            wmma::load_matrix_sync(bmat, &v[t][warp * 16], D);
            wmma::mma_sync(acc, a, bmat, acc);
        }
        wmma::store_matrix_sync(&result[0][warp * 16], acc, D, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < 16 * D; i += blockDim.x) {
        int row = begin + i / D;
        if (row < seq)
            y[(b * seq + row) * d + h * D + i % D] =
                __half2float(__float2half_rn(result[i / D][i % D]));
    }
}
