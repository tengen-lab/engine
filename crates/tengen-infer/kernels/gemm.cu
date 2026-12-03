// CUTLASS is used at release build time only. All parameter blocks are formed on the GPU.
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
using F = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<64,64,32>;
using Warp = cutlass::gemm::GemmShape<32,32,32>;
using Mma = cutlass::gemm::GemmShape<16,8,8>;
using Out = cutlass::epilogue::thread::LinearCombination<F,8,float,float>;
using K = typename cutlass::gemm::kernel::DefaultGemm<F,Row,8,F,Col,8,F,Row,float,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,Tile,Warp,Mma,Out,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,2,false,cutlass::arch::OpMultiplyAdd>::GemmKernel;
extern "C" __global__ __launch_bounds__(128)
void gemm(F* out,F* a,F* w,F* bias,int m,int n,int k) {
    __shared__ K::SharedStorage storage;
    cutlass::gemm::GemmCoord shape(m,n,k), grid((m+63)/64,(n+63)/64,1);
    K::Params p(shape,grid,{a,Row(k)},{w,Col(k)},{bias?bias:out,Row(bias?0:n)},{out,Row(n)},Out::Params(1.f,bias?1.f:0.f));
    K{}(p,storage);
}
