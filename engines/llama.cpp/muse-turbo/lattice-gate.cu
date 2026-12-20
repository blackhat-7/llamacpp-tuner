// Candidate ordering and selector scoring for native and expanded
// DFlash2 widths, including the dense-tie shortlist path.
#include "dflash2.cu"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <numeric>

// The same gate also builds against the earlier RDNA3 rollback source.
#ifdef DFLASH2_REFINEMENT_AVAILABLE
#define REFINE_ARG ,refine
#else
#define REFINE_ARG
#endif

#define HIP_OK(x) do { if (hipError_t err = (x); err != hipSuccess) { std::fprintf(stderr,"%s: %s\n", #x, hipGetErrorString(err)); return false; } } while (0)
template<class T> struct gpu_array {
    T * p=nullptr;
    ~gpu_array(){if(p)(void)hipFree(p);}
    bool allocate(size_t n){return hipMalloc(&p,n*sizeof(T))==hipSuccess;}
    bool write(const std::vector<T>&src){return hipMemcpy(p,src.data(),src.size()*sizeof(T),hipMemcpyHostToDevice)==hipSuccess;}
    bool read(std::vector<T>&dst){return hipMemcpy(dst.data(),p,dst.size()*sizeof(T),hipMemcpyDeviceToHost)==hipSuccess;}
};
template<int K, int rank=64>
static bool check(bool tied, bool refine = false) {
    constexpr int vocab=16384,tokens=5,n_out=6656;
    constexpr int ng=(vocab+DFLASH2_GROUP-1)/DFLASH2_GROUP;
    constexpr int n_tot=ng*tokens;
    std::mt19937 rng(8891);
    std::uniform_real_distribution<float> dist(-0.5,0.5);
    std::vector<float> logits(vocab*tokens),gate(rank*tokens),out(tokens*n_out);
    std::vector<nv_bfloat16> prev(vocab*rank),next(vocab*rank);
    std::vector<int> tok=refine ? std::vector<int>{105,72,304,0,0} : std::vector<int>{105,0,0,0,0};
    for(float &v:logits)v=tied?0:dist(rng);
    for(float &v:gate)v=dist(rng);
    for(auto &v:prev)v=nv_bfloat16(dist(rng));
    for(auto &v:next)v=nv_bfloat16(dist(rng));
    std::vector<std::vector<int>> ids(tokens);
    for(int t=0;t<tokens;++t) {
        auto &ix=ids[t];ix.resize(vocab);std::iota(ix.begin(),ix.end(),0);
        std::partial_sort(ix.begin(),ix.begin()+K,ix.end(),[&](int a,int b) {
            float av=logits[t*vocab+a],bv=logits[t*vocab+b];
            return av==bv?a<b:av>bv;
        });
        ix.resize(K);
    }
    gpu_array<float> dl,dg,dout;
    gpu_array<dflash2_best> dm,dt;
    gpu_array<nv_bfloat16> dp,dn;
    gpu_array<int> dk;
    if(!dl.allocate(logits.size())||!dl.write(logits)||!dg.allocate(gate.size())||!dg.write(gate)||!dout.allocate(out.size())||
        !dm.allocate(n_tot)||!dt.allocate(tokens*K)||!dp.allocate(prev.size())||!dp.write(prev)||!dn.allocate(next.size())||!dn.write(next)||!dk.allocate(tok.size())||!dk.write(tok))return false;
    dflash2_group_max<<<(n_tot+7)/8,256>>>(dl.p,dm.p,vocab,ng,n_tot);
    dflash2_top_k<K><<<tokens,256>>>(dl.p,dm.p,dt.p,vocab,ng,K);
    if constexpr (K*rank <= 4096) {
        dflash2_score<<<tokens,256,2*K*rank*sizeof(float)>>>(dt.p,dg.p,dp.p,dn.p,dk.p,dout.p,rank,K,tokens,n_out,0.0f REFINE_ARG);
    } else {
        constexpr size_t smem = rank*(DFLASH2_PRED_PER_BLOCK*sizeof(float) + K*sizeof(nv_bfloat16));
        dflash2_score_wide<<<dim3(tokens,(K+DFLASH2_PRED_PER_BLOCK-1)/DFLASH2_PRED_PER_BLOCK),DFLASH2_SCORE_THREADS,smem>>>(
            dt.p,dg.p,dp.p,dn.p,dk.p,dout.p,rank,K,tokens,n_out,0.0f REFINE_ARG);
    }
    HIP_OK(hipDeviceSynchronize());
    if(!dout.read(out))return false;
    float max_error=0;
    int misorder=0;
    for(int t=1;t<tokens;++t) {
        for(int j=0;j<K;++j)if((int)out[t*n_out+j]!=ids[t][j])++misorder;
        for(int i=0;i<K;++i)for(int j=0;j<K;++j) {
            const int old=t==1||(refine&&tok[t-1]!=tok.back())?tok[t-1]:ids[t-1][i],cur=ids[t][j];
            float f=0;
            for(int r=0;r<rank;++r)f+=float(prev[old*rank+r])*gate[t*rank+r]*float(next[cur*rank+r]);
            f+=logits[t*vocab+cur];
            const float e=std::abs(f-out[t*n_out+K+i*K+j]);
            if(!std::isfinite(e))return false;
            max_error=std::max(max_error,e);
        }
    }
    bool pass=misorder==0&&max_error<1e-5f;
    std::printf("selector k=%d rank=%d tied=%d refine=%d misorder=%d max_error=%.8g %s\n",K,rank,int(tied),int(refine),misorder,max_error,pass?"PASS":"FAIL");
    return pass;
}
int main(){bool ok=true;ok&=check<16>(false);ok&=check<16>(true);ok&=check<32>(false);ok&=check<32>(true);ok&=check<16,256>(false);ok&=check<16,256>(true);ok&=check<32,256>(false);ok&=check<32,256>(true);
#ifdef DFLASH2_REFINEMENT_AVAILABLE
    ok&=check<16,256>(false,true);ok&=check<32,256>(false,true);
#endif
    return ok?0:1;
}
