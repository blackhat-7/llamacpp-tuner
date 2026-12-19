#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include "u4-kernels.cuh"
#include "llama-q4u.h"
#define GGML_COMMON_DECL_HIP
#include "ggml-common.h"
static __global__ void u4_unpack_q4k(const char * w, block_q4_K * x, int nu, int tiles) {
    const int64_t unit = blockIdx.x, tile = unit/nu, u = unit%nu;
    const int row = threadIdx.x%16, strip = threadIdx.x/16;
    const int64_t nblocks = (int64_t) tiles*16*nu;
    const uint2 * q = reinterpret_cast<const uint2 *>(w) + unit*256 + strip*16 + row;
    const uint2 v = *q;
    block_q4_K * b = x + (tile*16 + row)*nu + u;
    const int j = strip/4, word = (strip%4)/2, t = 2*(strip%2);
    uint32_t * qs = reinterpret_cast<uint32_t *>(b->qs);
    qs[j*8 + word*4 + t] = v.x ^ 0x88888888u;
    qs[j*8 + word*4 + t + 1] = v.y ^ 0x88888888u;
    if (strip == 0) {
        const uint32_t * d = reinterpret_cast<const uint32_t *>(w + nblocks*128);
        const int m = reinterpret_cast<const uint8_t *>(w + nblocks*132)[unit*16 + row];
        *reinterpret_cast<uint32_t *>(b) = d[unit*16 + row];
        uint32_t * s = reinterpret_cast<uint32_t *>(b->scales);
        constexpr uint32_t repeat = 0x01010101u;
        s[0] = repeat;
        s[1] = repeat*((m >> 4)*64 + m);
        s[2] = repeat*((m & 15)*16 + 1);
    }
}


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { auto err = (x); if (err != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(err)); std::exit(2); } } while (0)

static void * device(size_t bytes, const void * data = nullptr) {
    void * p;
    CHECK(hipMalloc(&p, bytes));
    if (data) {
        CHECK(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice));
    }
    return p;
}

struct matrix {
    std::vector<uint8_t> raw;
    std::vector<uint8_t> packed;
    char * gpu;
    matrix(int M, int K, std::mt19937 & rng) : raw(size_t(M)*K/256*144), packed(size_t(M)*K/256*133) {
        int blocks = M*K/256;
        for (int i = 0; i < blocks; ++i) {
            uint8_t * p = raw.data() + 144*size_t(i);
            const int d = 0x2400 + 64*(rng()%8), dmin = 0x2000 + 64*(rng()%8), m = rng()%64;
            p[0] = d & 255;
            p[1] = d >> 8;
            p[2] = dmin & 255;
            p[3] = dmin >> 8;
            for (int r = 0; r < 4; ++r) {
                p[4+r] = 1;
                p[8+r] = ((m >> 4)*64) | m;
                p[12+r] = 16*(m&15) + 1;
            }
            for (int r = 16; r < 144; ++r) {
                p[r] = rng() & 255;
            }
        }
        if (!q4u_is_uniform(raw.data(), blocks)) {
            std::fprintf(stderr, "gate packing fixture invalid\n");
            std::exit(2);
        }
        q4u_from_q4k(raw.data(), K/256, M/16, (uint32_t *) packed.data(), (uint32_t *) (packed.data() + 128*size_t(blocks)), packed.data() + 132*size_t(blocks), true);
        gpu = (char *) device(packed.size(), packed.data());
    }
    ~matrix() {
        CHECK(hipFree(gpu));
    }
};

static bool roundtrip(int M, int K, std::mt19937 & rng) {
    matrix a(M,K,rng);
    auto expanded = (block_q4_K *) device(a.raw.size());
    u4_unpack_q4k<<<M*K/4096,256>>>(a.gpu,expanded,K/256,M/16);
    CHECK(hipGetLastError());
    std::vector<uint8_t> out(a.raw.size());
    CHECK(hipMemcpy(out.data(),expanded,out.size(),hipMemcpyDeviceToHost));
    CHECK(hipFree(expanded));
    const bool equal = out == a.raw;
    std::printf("Unpack %d x %d, %zu bytes: %s\n",M,K,out.size(),equal ? "BITWISE" : "FAIL");
    return equal;
}

template <int P>
static float expected(const matrix & w, const float * x, int r, int K, int units = 0) {
    double result = 0;
    for (int u = 0; u < K/256; ++u) {
        if (units && ((units >> u) & 1) == 0) continue;
        const uint8_t * b = w.raw.data() + (size_t(r)*(K/256) + u)*144;
        const double d = (1024 + ((b[0] + 256*b[1]) & 1023))/65536.;
        const double dmin = (1024 + ((b[2] + 256*b[3]) & 1023))/131072.;
        const int min = b[8] & 63;
        const float * src = x + u*256;
        float amax = 0;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::abs(src[i]));
        constexpr int qmax = P > 0 ? (1<<(4*P-1))-1 : 1;
        const float scale = amax/qmax, is = amax > 0 ? qmax/amax : 0;
        for (int i = 0; i < 256; ++i) {
            const int q = (b[16 + i/64*32 + i%32] >> (4*((i/32)%2))) & 15;
            float a;
            if constexpr (P == 0) {
                a = src[i];
            } else if constexpr (P == 2) {
                a = amax > 0 ? float((_Float16)(src[i]*(1.0f/amax)))*amax : 0;
            } else {
                a = std::nearbyint(src[i]*is)*scale;
            }
            result += (d*q - dmin*min)*a;
        }
    }
    return result;
}

template <int P, int CG, bool FUSED = false>
static bool check(int M, int K, int N, std::mt19937 & rng) {
    constexpr int W = CG == 4 && FUSED ? 4 : 8;
    matrix a(M,K,rng);
    matrix b(FUSED ? M : 16, FUSED ? K : 256,rng);
    std::vector<float> host_x(size_t(K)*N), out(size_t(M)*N);
    for (auto & v : host_x) {
        v = float(int(rng()%20001)-10000)/8192;
    }
    const float * x = (float *) device(host_x.size()*sizeof(float), host_x.data());
    float * dst = (float *) device(out.size()*sizeof(float));
    int nu = K/256, nsets = (N+8*CG-1)/(8*CG), groups = nsets*CG;
    auto act = (u4_act<P> *) device(size_t(nu)*groups*sizeof(u4_act<P>));
    u4_mats mats{};
    mats.w[0] = a.gpu;
    mats.dst[0] = dst;
    mats.tiles[0] = M/16;
    mats.n = 1;
    if constexpr (FUSED) {
        mats.w[1] = b.gpu;
        mats.tiles[1] = M/16;
        mats.n = 2;
    }
    u4_quantize<P><<<dim3(nu,groups),dim3(32,8)>>>(x,K,nullptr,act,nu,CG,N);
    CHECK(hipGetLastError());
    hipEvent_t begin, end;
    CHECK(hipEventCreate(&begin));
    CHECK(hipEventCreate(&end));
    CHECK(hipEventRecord(begin,0));
    constexpr int nt = FUSED?2:1;
    u4_mul_mat<P, CG, nt, W, 1, false, FUSED, false><<<dim3(nsets,M/16),dim3(32,W),(W-1)*nt*CG*4*32*sizeof(float)>>>(mats,act,nullptr,0,nu,N);
    CHECK(hipGetLastError());
    CHECK(hipEventRecord(end,0));
    CHECK(hipEventSynchronize(end));
    float ms;
    CHECK(hipEventElapsedTime(&ms,begin,end));
    CHECK(hipMemcpy(out.data(),dst,out.size()*sizeof(float),hipMemcpyDeviceToHost));
    double norm=0, error=0, worst=0, raw_norm=0, raw_error=0;
    for (int c = 0; c < N; ++c) {
        for (int r = 0; r < M; r += std::max(1,M/64)) {
            double want = expected<P>(a,&host_x[c*K],r,K);
            double raw = expected<0>(a,&host_x[c*K],r,K);
            if constexpr (FUSED) {
                want = want/(1+std::exp(-want))*expected<P>(b,&host_x[c*K],r,K);
                raw = raw/(1+std::exp(-raw))*expected<0>(b,&host_x[c*K],r,K);
            }
            const double e = out[c*M+r]-want;
            raw_norm += raw*raw;
            raw_error += (out[c*M+r]-raw)*(out[c*M+r]-raw);
            norm += want*want;
            error += e*e;
            worst = std::max(worst,std::abs(e));
        }
    }
    double rel = std::sqrt(error/norm);
    const double rel_raw = std::sqrt(raw_error/raw_norm);
    std::printf("P=%d M=%d K=%d N=%d swiglu=%d rms=%g raw_rms=%g worst=%g ms=%.3f %s\n",P,M,K,N,FUSED,rel,rel_raw,worst,ms,(rel < 0.0003 && (P!=2 || rel_raw < 0.001)) ? "PASS" : "FAIL");
    CHECK(hipEventDestroy(begin));
    CHECK(hipEventDestroy(end));
    CHECK(hipFree((void *)x)); CHECK(hipFree(dst)); CHECK(hipFree(act));
    return rel < 0.0003 && (P!=2 || rel_raw < 0.001);
}

int main() {
    std::mt19937 rng(149);
    bool ok = true;
    ok &= roundtrip(16,256,rng);
    ok &= roundtrip(2048,4096,rng);
    ok &= roundtrip(4096,6656,rng);
    ok &= roundtrip(128,19968,rng);
    ok &= check<2,1>(128,4096,4,rng);
    ok &= check<2,1>(128,6656,7,rng);
    ok &= check<2,2>(128,6656,16,rng);
    ok &= check<2,4>(128,19968,27,rng);
    ok &= check<2,2,true>(128,6656,15,rng);
    ok &= check<2,4,true>(128,4096,32,rng);
    ok &= check<2,2>(4096,6656,16,rng);
    ok &= check<2,4>(4096,6656,32,rng);
    ok &= check<4,1>(128,4096,4,rng);
    ok &= check<4,1>(128,6656,7,rng);
    ok &= check<4,2>(128,6656,16,rng);
    ok &= check<4,4>(128,19968,27,rng);
    ok &= check<4,2,true>(128,6656,15,rng);
    ok &= check<4,4,true>(128,4096,32,rng);
    ok &= check<3,1>(128,4096,8,rng);
    ok &= check<3,2>(128,6656,15,rng);
    ok &= check<3,4>(128,19968,29,rng);
    ok &= check<4,2>(4096,6656,16,rng);
    ok &= check<4,4>(4096,6656,32,rng);
    return ok ? 0 : 1;
}
