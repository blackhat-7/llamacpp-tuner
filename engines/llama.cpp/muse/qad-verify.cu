// gfx1100 WMMA verification for the audited uniform QAD Q4_K target.
// Called by r563's existing no-fusion dense WMMA dispatch, after its Q8_1
// activation cache. The min correction uses the exact integer sum of the
// quantized activations (not the rounded block_q8_1.s shortcut). All target
// weight codes and scales are unchanged; FP32 reduction order differs.
// The 4/8/16-column and 8/16-wave geometry follows the RDNA3 verifier in
// https://github.com/ushotmireal/muse-glimmer-rdna3, adapted to r563 Q8_1.
#include "common-context.cuh"
#include "common-math.cuh"
#include "mmvq-wmma.cuh"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <string>
#include <type_traits>

namespace {
using Frag = int __attribute__((ext_vector_type(4)));
using Acc = int __attribute__((ext_vector_type(8)));
using U4 = unsigned int __attribute__((ext_vector_type(4), aligned(4)));
#if defined(__gfx1100__)
__device__ __forceinline__ Frag as_frag(U4 v) {
    return __builtin_bit_cast(Frag, v);
}
__device__ __forceinline__ Acc wmma(Frag a, Frag b, Acc c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ Frag unpack(U4 v, int sh) {
    constexpr uint32_t mask = 0x0f0f0f0fu;
    return as_frag(U4{(v[0] >> sh) & mask, (v[1] >> sh) & mask, (v[2] >> sh) & mask, (v[3] >> sh) & mask});
}
__device__ __forceinline__ int sum8(U4 a, U4 b) {
    constexpr int ones = 0x01010101;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        s = ggml_cuda_dp4a(ones, int(a[i]), s);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        s = ggml_cuda_dp4a(ones, int(b[i]), s);
    return s;
}
#endif

// C^T = X^T * W^T: each low/high lane pair holds the same weight row l16
// and activation row l16, as required by gfx11 WMMA's replicated operand layout.
// Its output elements are token column 2*e+hi, weight row l16. The min term
// is shared across all 16 weight rows, and computed once per activation row.
template <int WIDTH, int WAVES>
__launch_bounds__(32 * WAVES, 1) __global__
    void qad_verify(const block_q4_K *__restrict__ weights, const block_q8_1 *__restrict__ acts,
                    float *__restrict__ dst, int blocks_per_row, int stride_w, int stride_y, int stride_dst, int N) {
#if defined(__gfx1100__)
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int row = int(blockIdx.x) * 16 + l16;
    const bool active = l16 < N;
    const block_q4_K *w = weights + size_t(row) * stride_w;
    const block_q8_1 *y = acts + size_t(active ? l16 : 0) * stride_y;
    float acc[WIDTH / 2] = {}; // output columns for this physical half of the wave
    for (int sb = wave; sb < blocks_per_row; sb += WAVES) {
        const block_q4_K *wb = w + sb;
        const float2 dm = __half22float2(wb->dm);
        const float min = dm.y * float(wb->scales[4] & 63u);
        float sum_d[WIDTH / 2] = {}, sum_m[WIDTH / 2] = {};
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const U4 *wp = reinterpret_cast<const U4 *>(wb->qs + 32 * part);
            const U4 w0 = wp[0], w1 = wp[1];
#pragma unroll
            for (int half_group = 0; half_group < 2; ++half_group) {
                const int group = 2 * part + half_group, sh = 4 * half_group;
                U4 a0{}, a1{};
                float d8 = 0;
                if (active) {
                    const block_q8_1 *ab = y + 8 * sb + group;
                    const U4 *ap = reinterpret_cast<const U4 *>(ab->qs);
                    a0 = ap[0];
                    a1 = ap[1];
                    d8 = __low2float(ab->ds);
                }
                const float sm = d8 * float(sum8(a0, a1));
                Acc c{};
                c = wmma(as_frag(a0), unpack(w0, sh), c);
                c = wmma(as_frag(a1), unpack(w1, sh), c);
#pragma unroll
                for (int e = 0; e < WIDTH / 2; ++e) {
                    const int t = 2 * e + hi;
                    sum_d[e] += __shfl(d8, t, 32) * float(c[e]);
                    sum_m[e] += __shfl(sm, t, 32);
                }
            }
        }
#pragma unroll
        for (int e = 0; e < WIDTH / 2; ++e) {
            acc[e] += dm.x * sum_d[e] - min * sum_m[e];
        }
    }
    __shared__ float partial[WAVES][WIDTH / 2][32];
#pragma unroll
    for (int e = 0; e < WIDTH / 2; ++e)
        partial[wave][e][lane] = acc[e];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < WIDTH / 2; ++e) {
            float s = partial[0][e][lane];
#pragma unroll
            for (int v = 1; v < WAVES; ++v)
                s += partial[v][e][lane];
            const int t = 2 * e + hi;
            if (t < N)
                dst[size_t(t) * stride_dst + row] = s;
        }
    }
#else
    (void)weights;
    (void)acts;
    (void)dst;
    (void)blocks_per_row;
    (void)stride_w;
    (void)stride_y;
    (void)stride_dst;
    (void)N;
#endif
}

int backend_callback(dl_phdr_info *i, size_t, void *out) {
    std::string p = i->dlpi_name;
    auto slash = p.find_last_of('/');
    if ((slash == std::string::npos ? p : p.substr(slash + 1)) != "libggml-hip-gfx1100.so")
        return 0;
    *static_cast<std::string *>(out) = p;
    return 1;
}
using Original = bool (*)(ggml_type, const void *, const void *, float *, int64_t, int64_t, int64_t, int, int64_t,
                          int64_t, cudaStream_t);
Original original_verify() {
    std::string p;
    dl_iterate_phdr(backend_callback, &p);
    void *handle = p.empty() ? nullptr : dlopen(p.c_str(), RTLD_NOLOAD | RTLD_NOW);
    auto f = handle ? reinterpret_cast<Original>(
                          dlsym(handle, "_Z19ggml_cuda_mmvq_wmma9ggml_typePKvS1_PflllillP12ihipStream_t"))
                    : nullptr;
    if (!f) {
        std::fprintf(stderr, "muse-qad-wide-wmma: original symbol missing\n");
        std::abort();
    }
    return f;
}
int minimum_cols() {
    static const int v = [] {
        const char *e = std::getenv("MUSE_QAD_WIDE_WMMA");
        return e ? atoi(e) : 0;
    }();
    return v;
}
std::atomic<unsigned> calls{0};
} // namespace

bool ggml_cuda_mmvq_wmma(ggml_type type, const void *w, const void *y, float *dst, int64_t K, int64_t M,
                         int64_t stride_w, int N, int64_t stride_y, int64_t stride_dst, cudaStream_t stream) {
    const int floor = minimum_cols();
    if (floor >= 2 && N >= floor && N <= 16 && type == GGML_TYPE_Q4_K && K > 0 && K % 256 == 0 && M > 0 &&
        M % 16 == 0 && stride_w == K / 256 && stride_y >= K / 32 && stride_dst >= M) {
        const unsigned count = ++calls;
        if (count <= 16 && std::getenv("MUSE_QAD_WIDE_WMMA_TRACE")) {
            std::fprintf(stderr, "muse-qad-wide-wmma: WMMA M=%lld K=%lld N=%d\n", (long long)M, (long long)K, N);
        }
        const int blocks = int(K / 256);
        // The upstream RDNA3 implementation uses 8/16 waves to divide K.
        // This adapts that geometry to r563's existing Q8_1 activation cache.
        const auto launch = [&](auto width, auto waves) {
            constexpr int W = decltype(waves)::value, C = decltype(width)::value;
            qad_verify<C, W><<<dim3(M / 16), 32 * W, 0, stream>>>((const block_q4_K *)w, (const block_q8_1 *)y, dst,
                                                                  blocks, int(stride_w), int(stride_y), int(stride_dst),
                                                                  N);
        };
        const auto dispatch = [&](auto width) {
            if (M <= 2048 && blocks >= 16)
                launch(width, std::integral_constant<int, 16>{});
            else
                launch(width, std::integral_constant<int, 8>{});
        };
        if (N <= 4)
            dispatch(std::integral_constant<int, 4>{});
        else if (N <= 8)
            dispatch(std::integral_constant<int, 8>{});
        else
            dispatch(std::integral_constant<int, 16>{});
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    static Original f = original_verify();
    return f(type, w, y, dst, K, M, stride_w, N, stride_y, stride_dst, stream);
}

using WideRoute = bool (*)(ggml_type, int, int64_t);
WideRoute original_wide_route() {
    std::string p;
    dl_iterate_phdr(backend_callback, &p);
    void *handle = p.empty() ? nullptr : dlopen(p.c_str(), RTLD_NOLOAD | RTLD_NOW);
    auto f = handle ? reinterpret_cast<WideRoute>(dlsym(handle, "_Z25ggml_cuda_should_use_mmvq9ggml_typeil")) : nullptr;
    if (!f) {
        std::fprintf(stderr, "muse-qad-wide-wmma: original MMVQ route missing\n");
        std::abort();
    }
    return f;
}
bool ggml_cuda_should_use_mmvq(ggml_type type, int cc, int64_t columns) {
    if (minimum_cols() >= 2 && type == GGML_TYPE_Q4_K && columns >= 9 && columns <= 16)
        return true;
    static WideRoute f = original_wide_route();
    return f(type, cc, columns);
}
