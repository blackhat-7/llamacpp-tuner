#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include "u4-prefill.cuh"
#include "llama-q4u.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { auto err = (x); if (err != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(err)); std::exit(2); } } while (0)

static void * device(size_t bytes, const void * data = nullptr) {
    void * p;
    CHECK(hipMalloc(&p, bytes));
    if (data) CHECK(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice));
    return p;
}

struct fixture {
    int M, K, T;
    std::vector<uint8_t> raw;
    std::vector<float> x;
    char * w_gpu;
    float * x_gpu;
    uint4 * packed_x;
    float * out_gpu;
    fixture(int M_,int K_,int T_, std::mt19937 & rng)
        : M(M_),K(K_),T(T_), raw(size_t(M)*K/256*144),x(size_t(T)*K) {
        int64_t blocks = (int64_t) M*K/256;
        for (int64_t i = 0; i < blocks; ++i) {
            uint8_t * p = raw.data() + 144*i;
            const int d = 0x2400 + 64*(rng()%8), dmin = 0x2000 + 64*(rng()%8), m = rng()%64;
            p[0] = d & 255; p[1] = d >> 8;
            p[2] = dmin & 255; p[3] = dmin >> 8;
            for (int r = 0; r < 4; ++r) {
                p[4+r] = 1;
                p[8+r] = ((m >> 4)*64) | m;
                p[12+r] = 16*(m&15) + 1;
            }
            for (int r = 16; r < 144; ++r) p[r] = rng() & 255;
        }
        std::vector<uint8_t> packed(blocks*133);
        if (!q4u_is_uniform(raw.data(),blocks)) std::exit(2);
        q4u_from_q4k(raw.data(),K/256,M/16,(uint32_t *)packed.data(),
                      (uint32_t *)(packed.data()+blocks*128),packed.data()+blocks*132,true);
        for (float & v : x) v = float(int(rng()%20001)-10000)/8192;
        w_gpu = (char *) device(packed.size(),packed.data());
        x_gpu = (float *) device(x.size()*sizeof(float),x.data());
        packed_x = (uint4 *) device(x.size()*sizeof(uint16_t));
        out_gpu = (float *) device((size_t) M*T*sizeof(float));
    }
    ~fixture() {
        CHECK(hipFree(w_gpu));
        CHECK(hipFree(x_gpu));
        CHECK(hipFree(packed_x));
        CHECK(hipFree(out_gpu));
    }
    std::pair<float,float> expected(int row,int token) const {
        double f16=0, f32=0;
        for (int u = 0; u < K/256; ++u) {
            const uint8_t * b = raw.data() + ((size_t) row*(K/256) + u)*144;
            const float d = (1024 + ((b[0] + 256*b[1]) & 1023))/65536.;
            const float dmin = (1024 + ((b[2] + 256*b[3]) & 1023))/131072.;
            const float m = dmin*(b[8]&63);
            const float * in = x.data() + (size_t) token*K + u*256;
            for (int i=0;i<256;++i) {
                const int q = (b[16+i/64*32+i%32] >> (4*((i/32)%2)))&15;
                const float w = std::fma(d,float(q),-m);
                f16 += double(float((_Float16) w))*float((_Float16) in[i]);
                f32 += double(w)*in[i];
            }
        }
        return {float(f16),float(f32)};
    }
};

static float elapsed(hipEvent_t begin,hipEvent_t end) {
    CHECK(hipEventRecord(end,0));
    CHECK(hipEventSynchronize(end));
    float ms;
    CHECK(hipEventElapsedTime(&ms,begin,end));
    return ms;
}

template<int BM,int BN,int NW>
static bool run(fixture & f,hipEvent_t begin,hipEvent_t end) {
    const auto launch = [&] {
        const dim3 grid((f.M+BM-1)/BM,(f.T+BN-1)/BN);
        if (f.K > 8192) {
            u4_wide_gemm<BM,BN,NW,true><<<grid,NW*32>>>(f.w_gpu,f.packed_x,f.out_gpu,f.M,f.K,f.T);
        } else {
            u4_wide_gemm<BM,BN,NW><<<grid,NW*32>>>(f.w_gpu,f.packed_x,f.out_gpu,f.M,f.K,f.T);
        }
        CHECK(hipGetLastError());
    };
    launch();
    CHECK(hipDeviceSynchronize());
    std::vector<float> times;
    for (int trial=0;trial<3;++trial) {
        CHECK(hipEventRecord(begin,0));
        launch();
        times.push_back(elapsed(begin,end));
    }
    std::sort(times.begin(),times.end());
    std::vector<float> out((size_t) f.M*f.T);
    CHECK(hipMemcpy(out.data(),f.out_gpu,out.size()*sizeof(float),hipMemcpyDeviceToHost));
    double norm=0,error=0,raw_norm=0,raw_error=0,maxerr=0;
    for (int t=0;t<17;++t) {
        const int token = (int64_t) t*(f.T-1)/16;
        for (int r=0;r<33;++r) {
            const int row = (int64_t) r*(f.M-1)/32;
            const auto [ref,raw] = f.expected(row,token);
            const float got = out[(size_t) token*f.M+row];
            norm += double(ref)*ref;
            error += double(got-ref)*(got-ref);
            raw_norm += double(raw)*raw;
            raw_error += double(got-raw)*(got-raw);
            maxerr = std::max(maxerr,std::abs(double(got-ref)));
        }
    }
    const double rms = std::sqrt(error/norm), raw_rms = std::sqrt(raw_error/raw_norm);
    const bool ok = rms < 0.00005 && raw_rms < 0.001;
    const double tf = 2.0*f.M*f.K*f.T/(times[1]*1e9);
    std::printf("tile=%dx%d W%d M%d K%d T%d %.3fms %.2f TF/s RMS %.3g raw %.3g max %.3g %s\n",
                BM,BN,NW,f.M,f.K,f.T,times[1],tf,rms,raw_rms,maxerr,ok?"PASS":"FAIL");
    std::fflush(stdout);
    return ok;
}

static bool test(int M,int K,int T,std::mt19937 & rng) {
    fixture f(M,K,T,rng);
    hipEvent_t begin,end;
    CHECK(hipEventCreate(&begin)); CHECK(hipEventCreate(&end));
    CHECK(hipEventRecord(begin,0));
    u4_wide_pack_x<<<dim3(K/256,(T+7)/8),256>>>(f.x_gpu,f.packed_x,K,T);
    CHECK(hipGetLastError());
    std::printf("M%d K%d T%d pack %.3fms\n",M,K,T,elapsed(begin,end));
    bool ok = true;
    ok &= run<64,128,8>(f,begin,end);
    ok &= run<64,256,16>(f,begin,end);
    ok &= run<128,128,16>(f,begin,end);
    ok &= run<128,256,16>(f,begin,end);
    CHECK(hipEventDestroy(begin)); CHECK(hipEventDestroy(end));
    return ok;
}

int main(int argc,char ** argv) {
    std::mt19937 rng(78);
    bool ok = test(80,512,133,rng);
    if (argc == 1) {
        ok &= test(6656,6656,2048,rng);
        ok &= test(19968,6656,2048,rng);
        ok &= test(6656,19968,2048,rng);
        ok &= test(4096,4096,2048,rng);
    }
    return ok ? 0 : 1;
}
