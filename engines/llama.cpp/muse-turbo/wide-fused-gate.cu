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

static __global__ void combine(float * g,const float * u,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){float v=g[i];g[i]=v/(1+expf(-v))*u[i];}}
template<int BM,int BN,int NW,bool FUSED>
static bool run(fixture &g,fixture &u,hipEvent_t begin,hipEvent_t end){
    const auto launch=[&]{
        dim3 grid((g.M+BM-1)/BM,(g.T+BN-1)/BN);
        if constexpr(FUSED){u4_wide_gemm<BM,BN,NW,false,true><<<grid,NW*32>>>(g.w_gpu,g.packed_x,g.out_gpu,g.M,g.K,g.T,u.w_gpu);}
        else{u4_wide_gemm<BM,BN,NW><<<grid,NW*32>>>(g.w_gpu,g.packed_x,g.out_gpu,g.M,g.K,g.T);u4_wide_gemm<BM,BN,NW><<<grid,NW*32>>>(u.w_gpu,g.packed_x,u.out_gpu,g.M,g.K,g.T);combine<<<(size_t(g.M)*g.T+255)/256,256>>>(g.out_gpu,u.out_gpu,size_t(g.M)*g.T);}
        CHECK(hipGetLastError());
    };
    launch();CHECK(hipDeviceSynchronize());CHECK(hipEventRecord(begin));for(int i=0;i<3;++i)launch();float ms=elapsed(begin,end)/3;
    std::vector<float> out(size_t(g.M)*g.T);CHECK(hipMemcpy(out.data(),g.out_gpu,out.size()*sizeof(float),hipMemcpyDeviceToHost));
    double n=0,e=0,nr=0,er=0;
    for(int t=0;t<11;++t)for(int r=0;r<17;++r){int tt=int64_t(t)*(g.T-1)/10,rr=int64_t(r)*(g.M-1)/16;auto [a,ar]=g.expected(rr,tt);auto[b,br]=u.expected(rr,tt);float ref=a/(1+expf(-a))*b,raw=ar/(1+expf(-ar))*br,v=out[size_t(tt)*g.M+rr];n+=double(ref)*ref;e+=double(v-ref)*(v-ref);nr+=double(raw)*raw;er+=double(v-raw)*(v-raw);}
    double rms=sqrt(e/n),raw=sqrt(er/nr);bool ok=rms<0.00005&&raw<0.001;
    std::printf("fused%d %dx%d W%d M%d K%d T%d %.3fms %.2f TF/s RMS%.3g raw%.3g %s\n",FUSED,BM,BN,NW,g.M,g.K,g.T,ms,4.*g.M*g.K*g.T/(ms*1e9),rms,raw,ok?"PASS":"FAIL");std::fflush(stdout);return ok;
}
static bool test(int M,int K,int T,std::mt19937&rng){fixture g(M,K,T,rng),u(M,K,T,rng);u.x=g.x;hipEvent_t b,e;CHECK(hipEventCreate(&b));CHECK(hipEventCreate(&e));u4_wide_pack_x<<<dim3(K/256,(T+7)/8),256>>>(g.x_gpu,g.packed_x,K,T);CHECK(hipDeviceSynchronize());bool ok=true;ok&=run<64,128,8,false>(g,u,b,e);ok&=run<64,128,8,true>(g,u,b,e);ok&=run<32,128,8,true>(g,u,b,e);ok&=run<64,64,8,true>(g,u,b,e);CHECK(hipEventDestroy(b));CHECK(hipEventDestroy(e));return ok;}
int main(){std::mt19937 rng(985);bool ok=test(80,512,133,rng);ok&=test(19968,6656,1536,rng);return ok?0:1;}
