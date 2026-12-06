// sgemm_chain — a chain of K dependent small GEMMs (launch-overhead workload).
//
//   X1 = X0 x B,  X2 = X1 x B,  ...,  XK = X(K-1) x B
//
// Each product is its own kernel launch, and launch i+1 waits on launch i,
// so every kernel boundary pays the full end-of-kernel / next-launch gap.
// Two buffers ping-pong (X0 -> X1 -> X0 ...), so memory stays flat in K.
// B is scaled by 2/n so values stay near 0.5 and the chain does not blow up.
//
// Usage: [-n size] [-c chain_length] [-k kernel] [-h]

#include <vortex2.h>
#include "common.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
uint32_t    size        = 16;
uint32_t    chain_len   = 3;

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "n:c:k:h")) != -1) {
        switch (c) {
            case 'n': size        = std::atoi(optarg); break;
            case 'c': chain_len   = std::atoi(optarg); break;
            case 'k': kernel_file = optarg;            break;
            default:
                std::cout << "Usage: [-k kernel] [-n size] [-c chain_length] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
    if (chain_len < 1) chain_len = 1;
}

// Chained products round differently from the CPU order, so compare with a
// relative tolerance rather than ulps.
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
    const uint64_t buf_size = size_sq * sizeof(TYPE);
    std::cout << "sgemm_chain vortex2: " << size << "x" << size
              << ", chain=" << chain_len << std::endl;

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    const uint32_t global_dim[2] = {size, size};
    uint32_t grid[2], block[2];
    CHECK(vx_device_max_occupancy_grid(dev, 2, global_dim, grid, block));
    if ((size % block[0]) || (size % block[1])) {
        std::cerr << "matrix size " << size << " must divide block "
                  << block[0] << "x" << block[1] << std::endl;
        return -1;
    }
    std::cout << "grid " << grid[0] << "x" << grid[1] << " ("
              << grid[0] * grid[1] << " CTAs/kernel), block "
              << block[0] << "x" << block[1] << std::endl;

    vx_buffer_h X_buf[2] = {nullptr, nullptr}, B_buf = nullptr;
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_READ_WRITE, &X_buf[0]));
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_READ_WRITE, &X_buf[1]));
    CHECK(vx_buffer_create(dev, buf_size, VX_MEM_READ,       &B_buf));

    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    uint64_t X_addr[2], B_addr;
    CHECK(vx_buffer_address(X_buf[0], &X_addr[0]));
    CHECK(vx_buffer_address(X_buf[1], &X_addr[1]));
    CHECK(vx_buffer_address(B_buf, &B_addr));

    // One arg block per launch, kept alive until the end of the run.
    std::vector<kernel_arg_t> args(chain_len);
    for (uint32_t i = 0; i < chain_len; ++i) {
        args[i].size   = size;
        args[i].A_addr = X_addr[i & 1];        // input
        args[i].B_addr = B_addr;
        args[i].C_addr = X_addr[(i + 1) & 1];  // output
    }

    std::vector<TYPE> h_X0(size_sq), h_B(size_sq), h_out(size_sq);
    for (uint32_t i = 0; i < size_sq; ++i) {
        h_X0[i] = static_cast<TYPE>(std::rand()) / RAND_MAX;
        h_B[i]  = static_cast<TYPE>(std::rand()) / RAND_MAX * (2.0f / size);
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    CHECK(vx_enqueue_write(q, X_buf[0], 0, h_X0.data(), buf_size, 0,nullptr,nullptr));
    CHECK(vx_enqueue_write(q, B_buf,    0, h_B.data(),  buf_size, 0,nullptr,nullptr));

    std::vector<vx_event_h> launch_ev(chain_len, nullptr);
    for (uint32_t i = 0; i < chain_len; ++i) {
        vx_launch_info_t li{};
        li.struct_size = sizeof(li);
        li.kernel      = kern;
        li.args_host   = &args[i];
        li.args_size   = sizeof(kernel_arg_t);
        li.ndim        = 2;
        li.grid_dim[0] = grid[0];  li.grid_dim[1] = grid[1];
        li.block_dim[0]= block[0]; li.block_dim[1]= block[1];
        // Launch i+1 depends on launch i (true data dependence).
        if (i == 0)
            CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev[i]));
        else
            CHECK(vx_enqueue_launch(q, &li, 1, &launch_ev[i-1], &launch_ev[i]));
    }

    vx_event_h read_ev = nullptr;
    CHECK(vx_enqueue_read(q, h_out.data(), X_buf[chain_len & 1], 0, buf_size,
                          1, &launch_ev[chain_len-1], &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::printf("Elapsed: %ld ms\n",
        (long)std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count());

    // CPU reference: apply the same chain.
    std::vector<TYPE> cur = h_X0, nxt(size_sq);
    for (uint32_t i = 0; i < chain_len; ++i) {
        matmul_cpu(nxt.data(), cur.data(), h_B.data(), size);
        cur.swap(nxt);
    }
    int errors = 0;
    for (uint32_t i = 0; i < size_sq; ++i) {
        if (!close_enough(h_out[i], cur[i])) {
            if (errors < 16)
                std::printf("*** [%u] expected=%f actual=%f\n", i, cur[i], h_out[i]);
            ++errors;
        }
    }

    vx_event_release(read_ev);
    for (auto e : launch_ev) vx_event_release(e);
    vx_buffer_release(B_buf);
    vx_buffer_release(X_buf[1]);
    vx_buffer_release(X_buf[0]);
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
