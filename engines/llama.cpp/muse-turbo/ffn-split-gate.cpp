// Compare the same Q4_K FFN bytes on one GPU and across two independent GPU branches.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-q4u.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

constexpr int H = 6656;
constexpr int F = 19968;
constexpr int L = 13312;

static void check(bool condition, const char * what) {
    if (!condition) throw std::runtime_error(what);
}

struct weights {
    std::vector<uint8_t> gate, up, down;
};

static std::vector<uint8_t> random_q4k(int k, int rows, std::mt19937 & rng) {
    std::vector<uint8_t> data(size_t(k/256)*rows*Q4K_BLOCK_SIZE);
    for (size_t i = 0; i < data.size(); i += Q4K_BLOCK_SIZE) {
        uint8_t * p = data.data() + i;
        const uint16_t d = ggml_fp32_to_fp16(0.003f), dm = ggml_fp32_to_fp16(0.003f);
        memcpy(p, &d, 2);
        memcpy(p+2, &dm, 2);
        const uint8_t m = 8;
        for (int r = 0; r < 4; ++r) {
            p[4+r] = 1;
            p[8+r] = m;
            p[12+r] = 16*m+1;
        }
        for (int r = 16; r < 144; ++r) p[r] = rng() & 255;
    }
    return data;
}

static void check_slices() {
    std::mt19937 rng(7);
    constexpr int k = 512, n = 768, local = 512;
    auto gate = random_q4k(k, n, rng);
    auto ga = q4u_slice_q4k(gate.data(), k/256, k/256, local, 0, 0);
    auto gb = q4u_slice_q4k(gate.data(), k/256, k/256, n-local, 0, local);
    ga.insert(ga.end(), gb.begin(), gb.end());
    check(ga == gate, "gate blocks changed during row split");

    auto down = random_q4k(n, k, rng);
    auto da = q4u_slice_q4k(down.data(), n/256, local/256, k, 0, 0);
    auto db = q4u_slice_q4k(down.data(), n/256, (n-local)/256, k, local, 0);
    std::vector<uint8_t> combined;
    for (int r = 0; r < k; ++r) {
        const size_t a = local/256*Q4K_BLOCK_SIZE;
        const size_t b = (n-local)/256*Q4K_BLOCK_SIZE;
        combined.insert(combined.end(), da.data()+r*a, da.data()+(r+1)*a);
        combined.insert(combined.end(), db.data()+r*b, db.data()+(r+1)*b);
    }
    check(combined == down, "down blocks changed during column split");
    std::printf("Q4_K gate/up row splits and down column splits: bitwise\n");
}

struct part {
    ggml_context_ptr ctx { ggml_init({ggml_tensor_overhead()*3, nullptr, true}) };
    ggml_tensor * gate, * up, * down;
    ggml_backend_buffer_ptr buf;
    ggml_backend_t backend;

    part(ggml_backend_t gpu, const weights & raw, int begin, int n) : backend(gpu) {
        gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_U, H, n);
        up = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_U, H, n);
        down = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_U, n, H);
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
        check(bool(buf), "allocate shard weights");
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bool amd = std::string(ggml_backend_dev_name(ggml_backend_get_device(gpu))) == "ROCm0";
        auto load = [&](ggml_tensor * t, const std::vector<uint8_t> & src, bool is_down) {
            int64_t nu = t->ne[0]/256, rows = t->ne[1], blocks = nu*rows;
            auto slice = q4u_slice_q4k(src.data(), is_down ? F/256 : H/256,
                    nu, rows, is_down ? begin : 0, is_down ? 0 : begin);
            check(q4u_is_uniform(slice.data(), blocks), "uniform shard data");
            std::vector<uint8_t> packed(blocks*133);
            q4u_from_q4k(slice.data(), nu, rows/16, reinterpret_cast<uint32_t *>(packed.data()),
                    reinterpret_cast<uint32_t *>(packed.data()+blocks*128), packed.data()+blocks*132, amd);
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
        };
        load(gate, raw.gate, false);
        load(up, raw.up, false);
        load(down, raw.down, true);
    }
};

static std::vector<float> run(ggml_backend_t amd, ggml_backend_t nv, ggml_backend_t cpu,
        part & local, part * peer, const std::vector<float> & x, int n) {
    ggml_backend_t backends[] = { amd, nv, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 3, 64, false, false));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead()*32+ggml_graph_overhead_custom(64,false), nullptr, true}));
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    auto * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, H, n);
    ggml_set_input(inp);
    // Repeated graph executions in this gate use the same input values.
    ggml_set_output(inp);
    ggml_backend_sched_set_tensor_backend(sched.get(), inp, amd);
    auto branch = [&](part & p, const char * label) {
        auto place = [&](ggml_tensor * t, const char * op) {
            ggml_format_name(t, "muse_ffn_%s_%s-0", label, op);
            ggml_backend_sched_set_tensor_backend(sched.get(), t, p.backend);
            return t;
        };
        auto * u = place(ggml_mul_mat(ctx.get(), p.up, inp), "up");
        auto * g = place(ggml_mul_mat(ctx.get(), p.gate, inp), "gate");
        auto * a = place(ggml_swiglu_split(ctx.get(), g, u), "act");
        auto * y = place(ggml_mul_mat(ctx.get(), p.down, a), "down");
        ggml_build_forward_expand(graph, y);
        return y;
    };
    auto * a = peer ? branch(*peer, "peer") : nullptr;
    auto * b = branch(local, "local");
    auto * out = a ? ggml_add(ctx.get(), b, a) : b;
    if (a) ggml_set_name(out, "muse_ffn_sum-0");
    ggml_backend_sched_set_tensor_backend(sched.get(), out, amd);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    check(ggml_backend_sched_alloc_graph(sched.get(), graph), "allocate FFN graph");
    ggml_backend_tensor_set(inp, x.data(), 0, x.size()*sizeof(float));
    for (int i = 0; i < 2; ++i) check(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS, "FFN warmup");
    const auto start = std::chrono::steady_clock::now();
    constexpr int repetitions = 8;
    for (int i = 0; i < repetitions; ++i) check(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS, "FFN compute");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()/repetitions;
    std::printf("%s rows=%d %.3f ms\n", peer ? "mixed" : "single", n, ms);
    std::vector<float> y(H*n);
    ggml_backend_tensor_get(out, y.data(), 0, y.size()*sizeof(float));
    size_t finite = 0;
    double largest = 0.0;
    for (float v : y) {
        if (std::isfinite(v)) {
            ++finite;
            largest = std::max(largest, double(std::abs(v)));
        }
    }
    std::printf("%s finite=%zu/%zu max_abs=%.7g first=%.7g\n", peer ? "mixed" : "single", finite, y.size(), largest, y.front());
    return y;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("pass the directory containing the rebuilt GPU backend libraries");
        check_slices();
        if (std::string(argv[1]) == "--slice-only") return 0;
        setenv("MUSE_FFN_SPLIT", "26", 1);
        setenv("GGML_CUDA_U4_BITS", "fp16", 1);
        ggml_backend_load_all_from_path(argv[1]);
        ggml_backend_ptr amd(ggml_backend_init_by_name("ROCm0", nullptr));
        ggml_backend_ptr nv(ggml_backend_init_by_name("CUDA0", nullptr));
        ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        check(bool(amd) && bool(nv) && bool(cpu), "initialize both GPUs and CPU");
        std::mt19937 rng(42);
        weights raw { random_q4k(H,F,rng), random_q4k(H,F,rng), random_q4k(F,H,rng) };
        part full(amd.get(), raw, 0, F);
        part local(amd.get(), raw, 0, L);
        part peer(nv.get(), raw, L, F-L);
        std::normal_distribution<float> dist(0.0f,0.25f);
        for (int n : {1, 8, 16, 32}) {
            std::vector<float> x(H*n);
            for (float & v : x) v = dist(rng);
            auto y = run(amd.get(), nv.get(), cpu.get(), full, nullptr, x, n);
            auto z = run(amd.get(), nv.get(), cpu.get(), local, &peer, x, n);
            double sq = 0, norm = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                check(std::isfinite(y[i]) && std::isfinite(z[i]), "nonfinite FFN output");
                sq += double(y[i]-z[i])*(y[i]-z[i]);
                norm += double(y[i])*y[i];
            }
            const double rms = std::sqrt(sq/norm);
            std::printf("rows=%d relative RMS %.7g\n", n, rms);
            check(rms < 0.002, "mixed FFN differs from FP16 baseline beyond rounding");
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
