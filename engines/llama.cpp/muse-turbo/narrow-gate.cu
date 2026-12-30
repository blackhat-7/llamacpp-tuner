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


struct run_case {
    int M,K,N;
    bool fused;
    matrix a,b;
    std::vector<float> host_x,ref, raw;
    const float * x;
    float * dst;
    u4_act<2> * act;
    u4_mats mats{};
    hipEvent_t begin,end;
    run_case(int M_,int K_,int N_,bool fused_,std::mt19937 & rng) : M(M_),K(K_),N(N_),fused(fused_),
      a(M,K,rng),b(fused?M:16,fused?K:256,rng),host_x(size_t(K)*N),ref(11*17),raw(11*17) {
        for(float & v : host_x) v=float(int(rng()%20001)-10000)/8192;
        x = (float *)device(host_x.size()*sizeof(float),host_x.data());
        dst = (float *)device(size_t(M)*N*sizeof(float));
        act = (u4_act<2> *)device(size_t(K/256)*4*sizeof(u4_act<2>));
        mats.w[0]=a.gpu; mats.dst[0]=dst; mats.tiles[0]=M/16; mats.n=1;
        if(fused) { mats.w[1]=b.gpu; mats.tiles[1]=M/16; mats.n=2; }
        CHECK(hipEventCreate(&begin));CHECK(hipEventCreate(&end));
        for(int c=0;c<11;++c)for(int r=0;r<17;++r) {
            int cc=c*(N-1)/10,rr=r*(M-1)/16;
            float v=expected<2>(a,host_x.data()+cc*K,rr,K), f=expected<0>(a,host_x.data()+cc*K,rr,K);
            if(fused){v=v/(1+std::exp(-v))*expected<2>(b,host_x.data()+cc*K,rr,K);f=f/(1+std::exp(-f))*expected<0>(b,host_x.data()+cc*K,rr,K);}
            ref[c*17+r]=v;raw[c*17+r]=f;
        }
    }
    ~run_case(){CHECK(hipFree((void *)x));CHECK(hipFree(dst));CHECK(hipFree(act));CHECK(hipEventDestroy(begin));CHECK(hipEventDestroy(end));}
    template<int CG, int NW, int NV, int PF, bool SW>
    bool check() {
        constexpr int NT=SW?2:1;
        constexpr int ns=NT*((CG+1)/2)*(CG==1?4:8);
        constexpr int sh=std::max(1,(NW-1)*NV*ns*32)*sizeof(float);
        u4_quantize<2><<<dim3(K/256,CG),dim3(32,8)>>>(x,K,nullptr,act,K/256,CG,N);
        const auto launch=[&]{u4_mul_mat<2,CG,NT,NW,NV,false,SW,false,false,PF><<<dim3(1,(M/16+NV-1)/NV),dim3(32,NW*NV),sh>>>(mats,act,nullptr,0,K/256,N);CHECK(hipGetLastError());};
        launch();CHECK(hipDeviceSynchronize());
        CHECK(hipEventRecord(begin));for(int i=0;i<5;++i)launch();CHECK(hipEventRecord(end));CHECK(hipEventSynchronize(end));
        float ms;CHECK(hipEventElapsedTime(&ms,begin,end));ms/=5;
        std::vector<float> out(size_t(M)*N);CHECK(hipMemcpy(out.data(),dst,out.size()*sizeof(float),hipMemcpyDeviceToHost));
        double norm=0,err=0,rawnorm=0,rawerr=0;
        for(int c=0;c<11;++c)for(int r=0;r<17;++r){int cc=c*(N-1)/10,rr=r*(M-1)/16;float got=out[size_t(cc)*M+rr],want=ref[c*17+r],f=raw[c*17+r];norm+=double(want)*want;err+=double(got-want)*(got-want);rawnorm+=double(f)*f;rawerr+=double(got-f)*(got-f);}
        const auto rel=std::sqrt(err/norm), rr=std::sqrt(rawerr/rawnorm);bool ok=rel<0.0003&&rr<0.001;
        std::printf("M%d K%d N%d sw%d NW%d NV%d PF%d %.3fms %.1fGB/s ref%.2g raw%.2g %s\n",M,K,N,SW,NW,NV,PF,ms,double(M)*K*133/256*(SW?2:1)/(ms*1e6),rel,rr,ok?"PASS":"FAIL");std::fflush(stdout);return ok;
    }
};
template<int CG, bool SW> bool sweep(run_case & c) {
    bool ok=true;
    #define TEST(NW,NV,PF) ok &= c.check<CG,NW,NV,PF,SW>()
    TEST(8,1,1); TEST(4,1,1); TEST(2,1,1); TEST(1,1,1); TEST(4,2,1); TEST(2,4,1); TEST(1,4,1);
    TEST(8,1,4); TEST(4,1,4); TEST(2,1,4); TEST(4,2,4); TEST(4,1,8);
    if constexpr (CG <= 2) TEST(8,1,16);
    #undef TEST
    return ok;
}
int main(){std::mt19937 rng(547);bool ok=true;
    {run_case c(4096,6656,6,false,rng);ok &= sweep<1,false>(c);}
    {run_case c(19968,6656,8,true,rng);ok &= sweep<1,true>(c);}
    {run_case c(6656,19968,12,false,rng);ok &= sweep<2,false>(c);}
    {run_case c(6656,19968,24,false,rng);ok &= sweep<4,false>(c);}
    {run_case c(19968,6656,12,true,rng);ok &= sweep<2,true>(c);}
    {run_case c(19968,6656,24,true,rng);ok &= sweep<4,true>(c);}
    return ok?0:1;
}
