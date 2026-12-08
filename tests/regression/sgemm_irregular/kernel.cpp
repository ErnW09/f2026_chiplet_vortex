#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	auto A = reinterpret_cast<TYPE*>(arg->A_addr);
	auto B = reinterpret_cast<TYPE*>(arg->B_addr);
	auto C = reinterpret_cast<TYPE*>(arg->C_addr);
    uint32_t size = arg->size;

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Only the nonzero triangle is read, so a tile's work grows with its row
    // (lower-triangular A) or its column (upper-triangular B).
    uint32_t len = (arg->by_col ? col : row) + 1;

    TYPE sum(0);
    #pragma unroll 8
    for (uint32_t e = 0; e < len; ++e) {
        sum += A[row * size + e] * B[e * size + col];
    }

    C[row * size + col] = sum;
}
