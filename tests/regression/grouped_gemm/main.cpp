// grouped_gemm — one grouped GEMM launch shaped like an MoE expert layer, whose
// CTAs do unequal work.
//
// S tokens each pick A distinct experts out of E. Expert popularity follows a
// Zipf-Mandelbrot law (rank r weighs 1/(r + z)), and a seeded shuffle places
// the ranks on expert ids, so a few hot experts land at arbitrary ids. For
// each expert e with T_e tokens: Y_e (T_e x N) = X_e (T_e x K) x W_e (K x N).
//
// One CTA per (expert, N-tile) walks all of its expert's tokens, so its work
// is ceil(T_e / block_y) row tiles: proportional to the expert's load. The
// grid is G x NT x E/G (-g G experts per group): x = expert within its group,
// y = N-tile, z = group. The KMU walks x first, so a contiguous split hands
// each chiplet a band of groups and an interleaved split hands each chiplet a
// residue class of experts within every group: two different expert sets, and
// a hot expert overloads one chiplet under both. -g 1 (expert-major, which an
// interleaved split balances) and -g E (tile-major, which a contiguous split
// balances) are the plain orders.
//
// The host draws the routing with splitmix64, so scripts can replay it. It
// prints the tokens per expert and every CTA group's work in walk order:
//   GGEMM_TOKENS: t0,t1,...
//   GGEMM_WORK: grid=x,y,z rows_per_tile=b work=w0,w1,...
//
// Usage: [-e experts] [-g experts per group] [-t N-tiles] [-n N] [-d K]
//        [-s tokens] [-a experts per token] [-z zipf shift] [-r seed]
//        [-k kernel] [-h]

#include <vortex2.h>
#include "common.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>
#include <utility>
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
uint32_t num_experts = 16;
uint32_t group       = 4;
uint32_t num_tiles   = 16;
uint32_t N           = 64;
uint32_t K           = 64;
uint32_t tokens      = 64;
uint32_t topk        = 2;
uint32_t zipf_shift  = 2;
uint64_t seed        = 1;

constexpr uint32_t kMaxDim = 4096;
constexpr uint64_t kMaxElems = uint64_t(1) << 24;

void usage() {
    std::cout << "Usage: [-e experts] [-g experts per group] [-t N-tiles per expert] [-n N] [-d K]\n"
                 "       [-s tokens] [-a experts per token] [-z zipf shift] [-r seed] [-k kernel] [-h]\n"
                 "  defaults: -e 16 -g 4 -t 16 -n 64 -d 64 -s 64 -a 2 -z 2 -r 1\n"
                 "  grid: g x t x e/g (x = expert in group, y = N-tile, z = group)" << std::endl;
}

[[noreturn]] void refuse(const std::string& msg) {
    std::cerr << "Error: " << msg << std::endl;
    std::exit(-1);
}

// Decimal digits only: no sign, no blanks, no empty field, no overflow.
uint64_t parse_uint(char opt, const char* s, uint64_t lo, uint64_t hi) {
    std::string what = std::string("-") + opt;
    if (s == nullptr || *s == '\0')
        refuse(what + " needs a number");
    uint64_t v = 0;
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9')
            refuse(what + " takes a whole number from " + std::to_string(lo) + " to "
                   + std::to_string(hi) + ", got '" + s + "'");
        uint64_t d = uint64_t(*p - '0');
        if (v > (UINT64_MAX - d) / 10)
            refuse(what + " value '" + s + "' is too large");
        v = v * 10 + d;
    }
    if (v < lo || v > hi)
        refuse(what + " takes a whole number from " + std::to_string(lo) + " to "
               + std::to_string(hi) + ", got '" + s + "'");
    return v;
}

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "e:g:t:n:d:s:a:z:r:k:h")) != -1) {
        switch (c) {
            case 'e': num_experts = uint32_t(parse_uint('e', optarg, 1, 1024)); break;
            case 'g': group       = uint32_t(parse_uint('g', optarg, 1, 1024)); break;
            case 't': num_tiles   = uint32_t(parse_uint('t', optarg, 1, kMaxDim)); break;
            case 'n': N           = uint32_t(parse_uint('n', optarg, 1, kMaxDim)); break;
            case 'd': K           = uint32_t(parse_uint('d', optarg, 1, kMaxDim)); break;
            case 's': tokens      = uint32_t(parse_uint('s', optarg, 1, 65536)); break;
            case 'a': topk        = uint32_t(parse_uint('a', optarg, 1, 1024)); break;
            case 'z': zipf_shift  = uint32_t(parse_uint('z', optarg, 1, 1u << 16)); break;
            case 'r': seed        = parse_uint('r', optarg, 0, UINT64_MAX); break;
            case 'k': kernel_file = optarg; break;
            default:
                usage();
                std::exit(c == 'h' ? 0 : -1);
        }
    }
    if (optind < argc)
        refuse(std::string("unexpected argument '") + argv[optind] + "'");
    if (num_experts % group)
        refuse("-g " + std::to_string(group) + " must divide the expert count "
               + std::to_string(num_experts));
    if (N % num_tiles)
        refuse("-t " + std::to_string(num_tiles) + " must divide N = " + std::to_string(N));
    if (topk > num_experts)
        refuse("-a " + std::to_string(topk) + " is more than the " + std::to_string(num_experts)
               + " experts");
    const uint64_t sizes[3] = {uint64_t(num_experts) * K * N, uint64_t(tokens) * K,
                               uint64_t(tokens) * topk * N};
    const char* names[3] = {"the weights (experts x K x N)", "the tokens (S x K)",
                            "the outputs (S x A x N)"};
    for (int i = 0; i < 3; ++i)
        if (sizes[i] > kMaxElems)
            refuse(std::string(names[i]) + " would hold " + std::to_string(sizes[i])
                   + " elements, more than " + std::to_string(kMaxElems));
}

// splitmix64: scripts/grouped_gemm_gate.py replays the same stream.
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) { return next() % n; }
    float unit() { return float(next() >> 40) / float(1u << 24); }
};

// Each token's experts, in token order, drawn without repeats.
std::vector<std::vector<uint32_t>> route(SplitMix64& rng) {
    std::vector<uint32_t> perm(num_experts);
    for (uint32_t i = 0; i < num_experts; ++i) perm[i] = i;
    for (uint32_t i = num_experts - 1; i > 0; --i) {
        uint32_t j = uint32_t(rng.below(i + 1));
        std::swap(perm[i], perm[j]);
    }
    std::vector<uint64_t> pop(num_experts);
    uint64_t total = 0;
    for (uint32_t r = 0; r < num_experts; ++r) {
        pop[perm[r]] = (uint64_t(1) << 20) / (r + zipf_shift);
        total += pop[perm[r]];
    }
    std::vector<std::vector<uint32_t>> per_expert(num_experts);
    std::vector<uint32_t> chosen;
    for (uint32_t t = 0; t < tokens; ++t) {
        chosen.clear();
        while (chosen.size() < topk) {
            uint64_t u = rng.below(total);
            uint32_t e = 0;
            uint64_t acc = pop[0];
            while (u >= acc) acc += pop[++e];
            bool dup = false;
            for (uint32_t x : chosen) dup |= (x == e);
            if (dup) continue;
            chosen.push_back(e);
            per_expert[e].push_back(t);
        }
    }
    return per_expert;
}

bool close_enough(float a, float b) {
    return std::abs(a - b) <= 1e-4f * std::abs(b) + 1e-6f;
}
} // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);

    const uint32_t tile_n = N / num_tiles;
    const uint32_t groups = num_experts / group;
    std::cout << "grouped_gemm vortex2: experts=" << num_experts << " (groups of " << group
              << "), tokens=" << tokens << ", top-" << topk << ", zipf shift " << zipf_shift
              << ", seed " << seed << "; K=" << K << ", N=" << N << " in " << num_tiles
              << " tiles of " << tile_n << std::endl;

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    const uint32_t probe_dim[2] = {tile_n, 1};
    uint32_t probe_grid[2], block[2];
    CHECK(vx_device_max_occupancy_grid(dev, 2, probe_dim, probe_grid, block));
    if (tile_n % block[0]) {
        std::cerr << "Error: the tile width N/t = " << tile_n
                  << " must be a multiple of the block's x size " << block[0] << std::endl;
        return -1;
    }
    const uint32_t grid[3] = {group, num_tiles, groups};
    const uint32_t num_ctas = grid[0] * grid[1] * grid[2];
    std::cout << "grid " << grid[0] << "x" << grid[1] << "x" << grid[2] << " (" << num_ctas
              << " CTAs), block " << block[0] << "x" << block[1] << std::endl;

    SplitMix64 rng(seed);
    auto per_expert = route(rng);
    std::vector<uint32_t> offsets(num_experts + 1, 0), row_token;
    row_token.reserve(size_t(tokens) * topk);
    for (uint32_t e = 0; e < num_experts; ++e) {
        offsets[e + 1] = offsets[e] + uint32_t(per_expert[e].size());
        row_token.insert(row_token.end(), per_expert[e].begin(), per_expert[e].end());
    }
    const uint32_t rows = offsets[num_experts];

    std::cout << "GGEMM_TOKENS: ";
    for (uint32_t e = 0; e < num_experts; ++e)
        std::cout << (e ? "," : "") << per_expert[e].size();
    std::cout << "\nGGEMM_WORK: grid=" << grid[0] << "," << grid[1] << "," << grid[2]
              << " rows_per_tile=" << block[1] << " work=";
    for (uint32_t z = 0, g = 0; z < grid[2]; ++z)
        for (uint32_t y = 0; y < grid[1]; ++y)
            for (uint32_t x = 0; x < grid[0]; ++x, ++g) {
                uint32_t t = uint32_t(per_expert[z * group + x].size());
                std::cout << (g ? "," : "") << (t + block[1] - 1) / block[1];
            }
    std::cout << std::endl;

    SplitMix64 data(seed ^ 0xD1B54A32D192ED03ull);
    std::vector<TYPE> h_X(size_t(tokens) * K), h_W(size_t(num_experts) * K * N);
    for (auto& x : h_X) x = data.unit();
    for (auto& w : h_W) w = data.unit() * (2.0f / K);
    // Pack W by (expert, tile): each CTA's K x tile_n block is contiguous.
    std::vector<TYPE> h_Wp(h_W.size());
    for (uint32_t e = 0; e < num_experts; ++e)
        for (uint32_t t = 0; t < num_tiles; ++t)
            for (uint32_t k = 0; k < K; ++k)
                for (uint32_t j = 0; j < tile_n; ++j)
                    h_Wp[((size_t(e) * num_tiles + t) * K + k) * tile_n + j] =
                        h_W[(size_t(e) * K + k) * N + t * tile_n + j];

    const uint64_t Y_size = uint64_t(rows) * N * sizeof(TYPE);
    const uint64_t T_size = uint64_t(rows) * sizeof(uint32_t);
    vx_buffer_h off_buf = nullptr, tok_buf = nullptr, X_buf = nullptr, W_buf = nullptr, Y_buf = nullptr;
    CHECK(vx_buffer_create(dev, offsets.size() * sizeof(uint32_t), VX_MEM_READ, &off_buf));
    CHECK(vx_buffer_create(dev, T_size, VX_MEM_READ, &tok_buf));
    CHECK(vx_buffer_create(dev, h_X.size() * sizeof(TYPE), VX_MEM_READ, &X_buf));
    CHECK(vx_buffer_create(dev, h_Wp.size() * sizeof(TYPE), VX_MEM_READ, &W_buf));
    CHECK(vx_buffer_create(dev, Y_size, VX_MEM_WRITE, &Y_buf));

    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    kernel_arg_t arg{};
    arg.K      = K;
    arg.N      = N;
    arg.tile_n = tile_n;
    CHECK(vx_buffer_address(off_buf, &arg.offsets_addr));
    CHECK(vx_buffer_address(tok_buf, &arg.tokens_addr));
    CHECK(vx_buffer_address(X_buf, &arg.X_addr));
    CHECK(vx_buffer_address(W_buf, &arg.W_addr));
    CHECK(vx_buffer_address(Y_buf, &arg.Y_addr));

    auto t0 = std::chrono::high_resolution_clock::now();

    CHECK(vx_enqueue_write(q, off_buf, 0, offsets.data(), offsets.size() * sizeof(uint32_t), 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, tok_buf, 0, row_token.data(), T_size, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, X_buf, 0, h_X.data(), h_X.size() * sizeof(TYPE), 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, W_buf, 0, h_Wp.data(), h_Wp.size() * sizeof(TYPE), 0, nullptr, nullptr));

    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel      = kern;
    li.args_host   = &arg;
    li.args_size   = sizeof(kernel_arg_t);
    li.ndim        = 3;
    li.grid_dim[0] = grid[0];  li.grid_dim[1] = grid[1];  li.grid_dim[2] = grid[2];
    li.block_dim[0]= block[0]; li.block_dim[1]= block[1]; li.block_dim[2]= 1;
    vx_event_h launch_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));

    std::vector<TYPE> h_Y(size_t(rows) * N);
    vx_event_h read_ev = nullptr;
    CHECK(vx_enqueue_read(q, h_Y.data(), Y_buf, 0, Y_size, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    auto t1 = std::chrono::high_resolution_clock::now();
    std::printf("Elapsed: %ld ms\n",
        (long)std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count());

    int errors = 0;
    for (uint32_t e = 0; e < num_experts; ++e) {
        const TYPE* W_e = h_W.data() + size_t(e) * K * N;
        for (uint32_t r = offsets[e]; r < offsets[e + 1]; ++r) {
            const TYPE* x = h_X.data() + size_t(row_token[r]) * K;
            for (uint32_t c = 0; c < N; ++c) {
                TYPE s(0);
                for (uint32_t k = 0; k < K; ++k) s += x[k] * W_e[size_t(k) * N + c];
                TYPE got = h_Y[size_t(r) * N + c];
                if (!close_enough(got, s)) {
                    if (errors < 16)
                        std::printf("*** expert %u row %u col %u: expected=%f actual=%f\n", e, r, c, s, got);
                    ++errors;
                }
            }
        }
    }

    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(Y_buf);
    vx_buffer_release(W_buf);
    vx_buffer_release(X_buf);
    vx_buffer_release(tok_buf);
    vx_buffer_release(off_buf);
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
