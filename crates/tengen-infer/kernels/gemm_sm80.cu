// CUTLASS Sm80 (Ampere / Ada) cp.async TensorCore GEMMs compiled to PTX cleanly at build time.
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
using F = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Mma80 = cutlass::gemm::GemmShape<16, 8, 16>;
using Out = cutlass::epilogue::thread::LinearCombination<F, 8, float, float>;

template <int TbM, int TbN, int TbK, int WarpM, int WarpN, int WarpK, int Stages>
using Sm80Product = typename cutlass::gemm::kernel::DefaultGemm<
    F, Row, 8, F, Col, 8, F, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TbM, TbN, TbK>, cutlass::gemm::GemmShape<WarpM, WarpN, WarpK>, Mma80,
    Out, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, Stages, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;

template <int TbM, int TbN, int TbK, int WarpM, int WarpN, int WarpK, int Stages>
__device__ inline void run_sm80(F *out, F *a, F *w, F *bias, int m, int n, int k) {
    using K = Sm80Product<TbM, TbN, TbK, WarpM, WarpN, WarpK, Stages>;
    __shared__ typename K::SharedStorage storage;
    cutlass::gemm::GemmCoord shape(m, n, k),
        grid((m + TbM - 1) / TbM, (n + TbN - 1) / TbN, 1);
    typename K::Params p(shape, grid, {a, Row(k)}, {w, Col(k)},
                         {bias ? bias : out, Row(bias ? 0 : n)}, {out, Row(n)},
                         Out::Params(1.f, bias ? 1.f : 0.f));
    K{}(p, storage);
}

// Small-M tile (M <= 192, N < 512): 32x64 output tile maximizes SM occupancy at B=1..2.
extern "C" __global__ __launch_bounds__(128) void sm80_small_gemm(F *out, F *a, F *w, F *bias,
                                                                  int m, int n, int k) {
    run_sm80<32, 64, 32, 16, 32, 32, 4>(out, a, w, bias, m, n, k);
}

// Balanced 64x64 tile with 4-stage cp.async pipeline.
extern "C" __global__ __launch_bounds__(128) void sm80_gemm(F *out, F *a, F *w, F *bias, int m,
                                                            int n, int k) {
    run_sm80<64, 64, 32, 32, 32, 32, 4>(out, a, w, bias, m, n, k);
}

// Wide 64x128 tile for N >= 512 at small/medium M.
extern "C" __global__ __launch_bounds__(128) void sm80_wide_gemm(F *out, F *a, F *w, F *bias,
                                                                 int m, int n, int k) {
    run_sm80<64, 128, 32, 32, 64, 32, 3>(out, a, w, bias, m, n, k);
}

// Tall 128x64 tile for large M (B >= 6) with N < 512.
extern "C" __global__ __launch_bounds__(128) void sm80_tall_gemm(F *out, F *a, F *w, F *bias,
                                                                 int m, int n, int k) {
    run_sm80<128, 64, 32, 64, 32, 32, 3>(out, a, w, bias, m, n, k);
}

// Large 128x128 tile for B >= 6 and N >= 512 (32 KB shared memory).
extern "C" __global__ __launch_bounds__(128) void sm80_large_gemm(F *out, F *a, F *w, F *bias,
                                                                  int m, int n, int k) {
    run_sm80<128, 128, 32, 64, 64, 32, 2>(out, a, w, bias, m, n, k);
}
