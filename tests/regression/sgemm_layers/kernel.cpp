#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	auto A = reinterpret_cast<TYPE*>(arg->A_addr);
	auto B = reinterpret_cast<TYPE*>(arg->B_addr);
	auto C = reinterpret_cast<TYPE*>(arg->C_addr);
    uint32_t K = arg->K;
    uint32_t N = arg->N;

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    TYPE sum(0);
#ifdef VX_CFG_EXT_LDST_WIDE_ENABLE
    static_assert(__is_same(TYPE, float), "the wide loads read float words");
    const TYPE* a_row = A + row * K;
    const TYPE* b_col = B + col;
    uint32_t e = 0;
    for (; e + 8 <= K; e += 8) {
        vx_float4 a0 = vx_flw_q<24>(a_row + e);
        vx_float4 a1 = vx_flw_q<28, 16>(a_row + e);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum += a0[k] * *b_col;
            b_col += N;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum += a1[k] * *b_col;
            b_col += N;
        }
    }
    for (; e < K; ++e) {
        sum += a_row[e] * *b_col;
        b_col += N;
    }
#else
    #pragma unroll 8
    for (uint32_t e = 0; e < K; ++e) {
        sum += A[row * K + e] * B[e * N + col];
    }
#endif

    C[row * N + col] = sum;
}
