// sgemm_layers — a chain of dependent GEMMs whose shapes change from layer to
// layer, like the layers of an MLP.
//
//   X(i+1) (M x d(i+1)) = X(i) (M x d(i)) x W(i) (d(i) x d(i+1)),  i = 0..L-1
//
// Each layer is its own kernel launch, and launch i+1 waits on launch i. Every
// layer has its own read-only weight buffer; two activation buffers, each
// sized for the widest layer, ping-pong. A CTA computes one output tile of
// block_x x block_y elements (4x4 by default), so M must be a multiple of the
// block's y size and every d(i) of its x size. W(i) is scaled by 2/d(i) so
// values stay near 0.5 down the chain.
//
// Usage: [-p mlp|decode|mixed] [-m M] [-d d0,d1,...,dL] [-k kernel] [-h]
//   A preset sets M and the dims; -m and -d given as well override it.

#include <vortex2.h>
#include "common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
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
uint32_t    M           = 16;
std::vector<uint32_t> dims = {16, 32, 16};

void usage() {
    std::cout << "Usage: [-p mlp|decode|mixed] [-m M] [-d d0,d1,...,dL] [-k kernel] [-h]\n"
                 "  mlp:    M=32, dims 64,256,64,256,64\n"
                 "  decode: M=8,  dims 64,256,64,256,64\n"
                 "  mixed:  M=32, dims 64,128,16,256,8,64\n"
                 "  default: M=16, dims 16,32,16" << std::endl;
}

bool parse_dims(const char* s, std::vector<uint32_t>* out) {
    std::vector<uint32_t> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) return false;
        v.push_back(uint32_t(std::atoi(tok.c_str())));
    }
    if (v.size() < 2) return false;
    *out = v;
    return true;
}

void parse_args(int argc, char** argv) {
    const char* preset = nullptr;
    const char* m_arg  = nullptr;
    const char* d_arg  = nullptr;
    int c;
    while ((c = getopt(argc, argv, "p:m:d:k:h")) != -1) {
        switch (c) {
            case 'p': preset      = optarg; break;
            case 'm': m_arg       = optarg; break;
            case 'd': d_arg       = optarg; break;
            case 'k': kernel_file = optarg; break;
            default:
                usage();
                std::exit(c == 'h' ? 0 : -1);
        }
    }
    if (preset) {
        if (!std::strcmp(preset, "mlp")) {
            M = 32; dims = {64, 256, 64, 256, 64};
        } else if (!std::strcmp(preset, "decode")) {
            M = 8;  dims = {64, 256, 64, 256, 64};
        } else if (!std::strcmp(preset, "mixed")) {
            M = 32; dims = {64, 128, 16, 256, 8, 64};
        } else {
            std::cerr << "unknown preset '" << preset << "'" << std::endl;
            usage();
            std::exit(-1);
        }
    }
    if (m_arg) M = uint32_t(std::atoi(m_arg));
    if (d_arg && !parse_dims(d_arg, &dims)) {
        std::cerr << "bad dims list '" << d_arg << "': need at least two comma-separated sizes" << std::endl;
        std::exit(-1);
    }
}

// Chained products round differently from the CPU order, so compare with a
// relative tolerance rather than ulps.
bool close_enough(float a, float b) {
    return std::abs(a - b) <= 1e-4f * std::abs(b) + 1e-6f;
}

void matmul_cpu(TYPE* out, const TYPE* A, const TYPE* B, uint32_t m, uint32_t k, uint32_t n) {
    for (uint32_t r = 0; r < m; ++r)
        for (uint32_t c = 0; c < n; ++c) {
            TYPE s(0);
            for (uint32_t e = 0; e < k; ++e) s += A[r*k + e] * B[e*n + c];
            out[r*n + c] = s;
        }
}
} // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);
    std::srand(50);

    const uint32_t layers = uint32_t(dims.size()) - 1;
    const uint32_t dmax   = *std::max_element(dims.begin(), dims.end());
    std::cout << "sgemm_layers vortex2: M=" << M << ", dims";
    for (uint32_t i = 0; i <= layers; ++i) std::cout << (i ? "," : " ") << dims[i];
    std::cout << ", layers=" << layers << std::endl;

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    // One CTA per output tile: grid = N/block_x x M/block_y for each layer.
    std::vector<uint32_t> grid_x(layers), grid_y(layers);
    uint32_t block[2] = {0, 0};
    for (uint32_t i = 0; i < layers; ++i) {
        const uint32_t global_dim[2] = {dims[i+1], M};
        uint32_t grid[2];
        CHECK(vx_device_max_occupancy_grid(dev, 2, global_dim, grid, block));
        if (M == 0 || dims[i] == 0 || (M % block[1]) || (dims[i] % block[0]) || (dims[i+1] % block[0])) {
            std::cerr << "M and every dim must be positive multiples of the block "
                      << block[0] << "x" << block[1] << " (M of " << block[1]
                      << ", dims of " << block[0] << "); layer " << i << " is "
                      << M << "x" << dims[i] << " -> " << dims[i+1] << std::endl;
            return -1;
        }
        grid_x[i] = grid[0];
        grid_y[i] = grid[1];
        std::cout << "layer " << i << ": " << M << "x" << dims[i] << " x "
                  << dims[i] << "x" << dims[i+1] << ", grid " << grid[0] << "x" << grid[1]
                  << " (" << grid[0] * grid[1] << " CTAs)" << std::endl;
    }
    std::cout << "block " << block[0] << "x" << block[1] << std::endl;

    const uint64_t act_size = uint64_t(M) * dmax * sizeof(TYPE);
    vx_buffer_h X_buf[2] = {nullptr, nullptr};
    CHECK(vx_buffer_create(dev, act_size, VX_MEM_READ_WRITE, &X_buf[0]));
    CHECK(vx_buffer_create(dev, act_size, VX_MEM_READ_WRITE, &X_buf[1]));
    std::vector<vx_buffer_h> W_buf(layers, nullptr);
    for (uint32_t i = 0; i < layers; ++i) {
        CHECK(vx_buffer_create(dev, uint64_t(dims[i]) * dims[i+1] * sizeof(TYPE),
                               VX_MEM_READ, &W_buf[i]));
    }

    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    uint64_t X_addr[2];
    CHECK(vx_buffer_address(X_buf[0], &X_addr[0]));
    CHECK(vx_buffer_address(X_buf[1], &X_addr[1]));

    // One arg block per launch, kept alive until the end of the run.
    std::vector<kernel_arg_t> args(layers);
    for (uint32_t i = 0; i < layers; ++i) {
        uint64_t W_addr;
        CHECK(vx_buffer_address(W_buf[i], &W_addr));
        args[i].M      = M;
        args[i].K      = dims[i];
        args[i].N      = dims[i+1];
        args[i].A_addr = X_addr[i & 1];        // input
        args[i].B_addr = W_addr;
        args[i].C_addr = X_addr[(i + 1) & 1];  // output
    }

    std::vector<TYPE> h_X0(size_t(M) * dims[0]);
    std::vector<std::vector<TYPE>> h_W(layers);
    for (auto& x : h_X0) x = static_cast<TYPE>(std::rand()) / RAND_MAX;
    for (uint32_t i = 0; i < layers; ++i) {
        h_W[i].resize(size_t(dims[i]) * dims[i+1]);
        for (auto& w : h_W[i]) w = static_cast<TYPE>(std::rand()) / RAND_MAX * (2.0f / dims[i]);
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    CHECK(vx_enqueue_write(q, X_buf[0], 0, h_X0.data(), h_X0.size() * sizeof(TYPE), 0, nullptr, nullptr));
    for (uint32_t i = 0; i < layers; ++i) {
        CHECK(vx_enqueue_write(q, W_buf[i], 0, h_W[i].data(), h_W[i].size() * sizeof(TYPE), 0, nullptr, nullptr));
    }

    std::vector<vx_event_h> launch_ev(layers, nullptr);
    for (uint32_t i = 0; i < layers; ++i) {
        vx_launch_info_t li{};
        li.struct_size = sizeof(li);
        li.kernel      = kern;
        li.args_host   = &args[i];
        li.args_size   = sizeof(kernel_arg_t);
        li.ndim        = 2;
        li.grid_dim[0] = grid_x[i]; li.grid_dim[1] = grid_y[i];
        li.block_dim[0]= block[0];  li.block_dim[1]= block[1];
        // Launch i+1 depends on launch i (true data dependence).
        if (i == 0)
            CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev[i]));
        else
            CHECK(vx_enqueue_launch(q, &li, 1, &launch_ev[i-1], &launch_ev[i]));
    }

    const size_t out_elems = size_t(M) * dims[layers];
    std::vector<TYPE> h_out(out_elems);
    vx_event_h read_ev = nullptr;
    CHECK(vx_enqueue_read(q, h_out.data(), X_buf[layers & 1], 0, out_elems * sizeof(TYPE),
                          1, &launch_ev[layers-1], &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::printf("Elapsed: %ld ms\n",
        (long)std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count());

    // CPU reference: apply the same layers.
    std::vector<TYPE> cur = h_X0, nxt;
    for (uint32_t i = 0; i < layers; ++i) {
        nxt.assign(size_t(M) * dims[i+1], TYPE(0));
        matmul_cpu(nxt.data(), cur.data(), h_W[i].data(), M, dims[i], dims[i+1]);
        cur.swap(nxt);
    }
    int errors = 0;
    for (size_t i = 0; i < out_elems; ++i) {
        if (!close_enough(h_out[i], cur[i])) {
            if (errors < 16)
                std::printf("*** [%zu] expected=%f actual=%f\n", i, cur[i], h_out[i]);
            ++errors;
        }
    }

    vx_event_release(read_ev);
    for (auto e : launch_ev) vx_event_release(e);
    for (auto b : W_buf) vx_buffer_release(b);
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
