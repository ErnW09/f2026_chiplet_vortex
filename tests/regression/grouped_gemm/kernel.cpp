#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto offsets = reinterpret_cast<const uint32_t*>(arg->offsets_addr);
    auto tokens  = reinterpret_cast<const uint32_t*>(arg->tokens_addr);
    auto X = reinterpret_cast<const TYPE*>(arg->X_addr);
    auto W = reinterpret_cast<const TYPE*>(arg->W_addr);
    auto Y = reinterpret_cast<TYPE*>(arg->Y_addr);
    uint32_t K      = arg->K;
    uint32_t N      = arg->N;
    uint32_t tile_n = arg->tile_n;

    uint32_t expert = blockIdx.z * gridDim.x + blockIdx.x;
    uint32_t tile   = blockIdx.y;
    uint32_t begin  = offsets[expert];
    uint32_t end    = offsets[expert + 1];
    const TYPE* Wt  = W + (expert * gridDim.y + tile) * K * tile_n;

    // The CTA keeps its weight tile and walks every token routed to its
    // expert, blockDim.y rows at a time.
    for (uint32_t r = begin + threadIdx.y; r < end; r += blockDim.y) {
        const TYPE* x = X + tokens[r] * K;
        TYPE* y = Y + r * N + tile * tile_n;
        for (uint32_t j = threadIdx.x; j < tile_n; j += blockDim.x) {
            TYPE sum(0);
            #pragma unroll 8
            for (uint32_t k = 0; k < K; ++k) {
                sum += x[k] * Wt[k * tile_n + j];
            }
            y[j] = sum;
        }
    }
}
