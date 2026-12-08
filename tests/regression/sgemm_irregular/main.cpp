// sgemm_irregular — one triangular GEMM whose CTAs do unequal work.
//
//   -o row: C = L x B with L lower triangular. Output row r sums r + 1 terms,
//           so a tile's work grows with its row (block index y).
//   -o col: C = A x U with U upper triangular. Output column c sums c + 1
//           terms, so a tile's work grows with its column (block index x).
//
// The grid is walked x first, so a contiguous split of it hands each chiplet a
// band of rows and an interleaved split hands each chiplet every row and a
// residue class of columns. Work that varies by row is therefore uneven under
// contiguous dispatch and even under interleaved dispatch; work that varies by
// column is the reverse. A CTA computes one 4x4 tile (the default block), so
// the size must be a multiple of the block.
//
// Usage: [-n size] [-o row|col] [-k kernel] [-h]

#include <vortex2.h>
#include "common.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {
const char* kernel_file = "kernel.vxbin";
uint32_t    size        = 32;
uint32_t    by_col      = 0;

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "n:o:k:h")) != -1) {
        switch (c) {
            case 'n': size        = std::atoi(optarg); break;
            case 'k': kernel_file = optarg;            break;
            case 'o':
                if (!std::strcmp(optarg, "row")) {
                    by_col = 0;
                } else if (!std::strcmp(optarg, "col")) {
                    by_col = 1;
                } else {
                    std::cerr << "-o takes row or col" << std::endl;
                    std::exit(-1);
                }
                break;
            default:
                std::cout << "Usage: [-k kernel] [-n size] [-o row|col] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
}

bool close_enough(float a, float b) {
    return std::abs(a - b) <= 1e-4f * std::abs(b) + 1e-6f;
}

void matmul_cpu(TYPE* out, const TYPE* A, const TYPE* B, uint32_t n) {
    for (uint32_t r = 0; r < n; ++r)
        for (uint32_t c = 0; c < n; ++c) {
            TYPE s(0);
            for (uint32_t e = 0; e < n; ++e) s += A[r*n + e] * B[e*n + c];
            out[r*n + c] = s;
        }
}
} // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);
    std::srand(50);

    const uint32_t size_sq  = size * size;
    const uint64_t buf_size = uint64_t(size_sq) * sizeof(TYPE);
    std::cout << "sgemm_irregular vortex2: " << size << "x" << size
              << ", work varies by " << (by_col ? "column" : "row") << std::endl;

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    const uint32_t global_dim[2] = {size, size};
    uint32_t grid[2], block[2];
    CHECK(vx_device_max_occupancy_grid(dev, 2, global_dim, grid, block));
    if (size == 0 || (size % block[0]) || (size % block[1])) {
        std::cerr << "matrix size " << size << " must be a positive multiple of the block "
                  << block[0] << "x" << block[1] << std::endl;
        return -1;
    }
    std::cout << "grid " << grid[0] << "x" << grid[1] << " ("
              << grid[0] * grid[1] << " CTAs), block "
              << block[0] << "x" << block[1] << std::endl;

    vx_buffer_h A_buf = nullptr, B_buf = nullptr, C_buf = nullptr;
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_READ,  &A_buf));
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_READ,  &B_buf));
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_WRITE, &C_buf));

    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    kernel_arg_t arg{};
    arg.size   = size;
    arg.by_col = by_col;
    CHECK(vx_buffer_address(A_buf, &arg.A_addr));
    CHECK(vx_buffer_address(B_buf, &arg.B_addr));
    CHECK(vx_buffer_address(C_buf, &arg.C_addr));

    // The triangle the kernel skips is zero, so the full product is the
    // reference.
    std::vector<TYPE> h_A(size_sq), h_B(size_sq), h_C(size_sq);
    for (uint32_t r = 0; r < size; ++r)
        for (uint32_t c = 0; c < size; ++c) {
            TYPE a = static_cast<TYPE>(std::rand()) / RAND_MAX;
            TYPE b = static_cast<TYPE>(std::rand()) / RAND_MAX * (2.0f / size);
            h_A[r*size + c] = (!by_col && c > r) ? TYPE(0) : a;
            h_B[r*size + c] = (by_col && r > c) ? TYPE(0) : b;
        }

    auto t0 = std::chrono::high_resolution_clock::now();

    CHECK(vx_enqueue_write(q, A_buf, 0, h_A.data(), buf_size, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, B_buf, 0, h_B.data(), buf_size, 0, nullptr, nullptr));

    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel      = kern;
    li.args_host   = &arg;
    li.args_size   = sizeof(kernel_arg_t);
    li.ndim        = 2;
    li.grid_dim[0] = grid[0];  li.grid_dim[1] = grid[1];
    li.block_dim[0]= block[0]; li.block_dim[1]= block[1];
    vx_event_h launch_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));

    vx_event_h read_ev = nullptr;
    CHECK(vx_enqueue_read(q, h_C.data(), C_buf, 0, buf_size, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::printf("Elapsed: %ld ms\n",
        (long)std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count());

    std::vector<TYPE> ref(size_sq);
    matmul_cpu(ref.data(), h_A.data(), h_B.data(), size);
    int errors = 0;
    for (uint32_t i = 0; i < size_sq; ++i) {
        if (!close_enough(h_C[i], ref[i])) {
            if (errors < 16)
                std::printf("*** [%u] expected=%f actual=%f\n", i, ref[i], h_C[i]);
            ++errors;
        }
    }

    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(C_buf);
    vx_buffer_release(B_buf);
    vx_buffer_release(A_buf);
    vx_kernel_release(kern);
    vx_module_release(mod);
    vx_queue_release(q);
    vx_device_dump_perf(dev, stdout);
    vx_device_release(dev);

    if (errors) {
        std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
        return errors != 0;
    }
    std::cout << "PASSED!" << std::endl;
    return 0;
}
