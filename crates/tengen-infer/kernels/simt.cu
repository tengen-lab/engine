#include <cuda_fp16.h>
// Pascal lacks tensor cores. Use a tiled FP32 accumulator with the same FP16 operand contract.
extern "C" __global__ void simt(half *dst, const half *a, const half *w, const half *bias, int m,
                                int n, int k) {
    __shared__ float left[16][16], right[16][17];
    int x = threadIdx.x, y = threadIdx.y, row = blockIdx.x * 16 + y, col = blockIdx.y * 16 + x;
    float sum = 0;
    for (int t = 0; t < k; t += 16) {
        left[y][x] = (row < m && t + x < k) ? __half2float(a[row * k + t + x]) : 0;
        right[y][x] = (blockIdx.y * 16 + y < n && t + x < k)
                          ? __half2float(w[(blockIdx.y * 16 + y) * k + t + x])
                          : 0;
        __syncthreads();
        for (int j = 0; j < 16; j++)
            sum = fmaf(left[y][j], right[x][j], sum);
        __syncthreads();
    }
    if (row < m && col < n)
        dst[row * n + col] = __float2half_rn(sum + (bias ? __half2float(bias[col]) : 0));
}
