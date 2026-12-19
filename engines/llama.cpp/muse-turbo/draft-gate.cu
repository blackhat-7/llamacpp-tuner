// Standalone check of the AMD BF16 projection and split DFlash2 F16 attention
// against direct CPU calculations. Run once with the test server stopped.
#include "dflash2-attn.cu"
#include "bf16.cuh"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

#define HIP_OK(x) do { if (hipError_t err = (x); err != hipSuccess) { std::fprintf(stderr,"%s: %s\n", #x, hipGetErrorString(err)); return false; } } while (0)

template<class T> struct gpu_array {
    T * p = nullptr;
    ~gpu_array() { if (p) (void) hipFree(p); }
    bool allocate(size_t n) { return hipMalloc(&p,n*sizeof(T)) == hipSuccess; }
    bool write(const std::vector<T> & src) { return hipMemcpy(p,src.data(),src.size()*sizeof(T),hipMemcpyHostToDevice) == hipSuccess; }
    bool read(std::vector<T> & dst) { return hipMemcpy(dst.data(),p,dst.size()*sizeof(T),hipMemcpyDeviceToHost) == hipSuccess; }
};
static bool compare(const char * label, const std::vector<float> & x, const std::vector<float> & y, double tol) {
    double sq = 0, norm = 0, mx = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(y[i])) {
            std::fprintf(stderr, "%s nonfinite at %zu\n", label, i);
            return false;
        }
        const double e = double(x[i])-y[i];
        sq += e*e;
        norm += double(x[i])*x[i];
        mx = std::max(mx,std::abs(e));
    }
    const double nrms = std::sqrt(sq/std::max(norm,1e-30));
    std::printf("%s nrms %.8g max %.8g %s\n",label,nrms,mx,nrms<tol?"PASS":"FAIL");
    return nrms < tol;
}
static bool check_bf16(int ncol) {
    constexpr int K=6656,M=128,nu=K/64;
    std::mt19937 rng(203);
    std::uniform_real_distribution<float> dist(-0.25,0.25);
    std::vector<float> x(ncol*K),ref(ncol*M),out(ncol*M);
    std::vector<short> w(M*K);
    for (float & v:x) v=dist(rng);
    for (short & v:w) v=__bfloat16_as_short(nv_bfloat16(dist(rng)));
    for (int t=0;t<ncol;++t) for(int r=0;r<M;++r) {
        double sum=0;
        for (int k=0;k<K;++k) sum+=double(float(nv_bfloat16(x[t*K+k])))*float(__short_as_bfloat16(w[r*K+k]));
        ref[t*M+r]=float(sum);
    }
    gpu_array<float> dx,dy;
    gpu_array<short> dw;
    gpu_array<bf16_act> da;
    if(!dx.allocate(x.size())||!dx.write(x)||!dy.allocate(out.size())||!dw.allocate(w.size())||!dw.write(w)||!da.allocate(nu)) return false;
    bf16_convert<<<dim3((K+255)/256,16),256>>>(dx.p,K,da.p,nu,ncol);
    bf16_mul_mat<8><<<M/16,dim3(32,8)>>>(dw.p,da.p,dy.p,nu,M,ncol);
    HIP_OK(hipDeviceSynchronize());
    return dy.read(out)&&compare("BF16",ref,out,2e-5);
}
static bool check_attn(int nctx,int n_tokens) {
    constexpr int H=4,KV=1,D=128;
    std::mt19937 rng(233);
    std::uniform_real_distribution<float> dist(-0.5,0.5);
    std::vector<float> q(H*n_tokens*D),ref(H*n_tokens*D),out(H*n_tokens*D);
    std::vector<_Float16> k(KV*nctx*D),v(k.size()),mask(n_tokens*nctx);
    for(float & x:q)x=dist(rng);
    for(auto & x:k)x=(_Float16)dist(rng);
    for(auto & x:v)x=(_Float16)dist(rng);
    for(int t=0;t<n_tokens;++t) for(int c=0;c<nctx;++c) mask[t*nctx+c]=c<=nctx-n_tokens+t?0:-INFINITY;
    const float scale=1.0f/std::sqrt(float(D));
    for(int h=0;h<H;++h) for(int t=0;t<n_tokens;++t) {
        std::vector<double> p(nctx);
        double max=-1e30,s=0;
        for(int c=0;c<nctx;++c) {
            double f=0;
            for(int d=0;d<D;++d) f+=double((_Float16)q[(h*n_tokens+t)*D+d])*float(k[c*D+d]);
            p[c]=f*scale+float(mask[t*nctx+c]);
            max=std::max(max,p[c]);
        }
        for(auto & f:p){f=std::exp(f-max);s+=f;}
        for(int d=0;d<D;++d){double o=0;for(int c=0;c<nctx;++c)o+=p[c]*float(v[c*D+d]);ref[(t*H+h)*D+d]=float(o/s);}
    }
    const int steps=nctx/DA_C,np=std::min(steps,DA_PARTS);
    gpu_array<float> dq,part,dy;
    gpu_array<float2> meta;
    gpu_array<_Float16> dk,dv,dm;
    if(!dq.allocate(q.size())||!dq.write(q)||!dk.allocate(k.size())||!dk.write(k)||!dv.allocate(v.size())||!dv.write(v)||!dm.allocate(mask.size())||!dm.write(mask)||!part.allocate(H*np*DA_T*D)||!meta.allocate(H*np*DA_T)||!dy.allocate(out.size()))return false;
    const da_args a={(char*)dq.p,D*4,n_tokens*D*4,(char*)dk.p,D*2,nctx*D*2,(char*)dv.p,D*2,nctx*D*2,(char*)dm.p,nctx*2,part.p,meta.p,scale,n_tokens,steps,np};
    dflash2_attn_hip<<<dim3(np,KV),128>>>(a);
    dflash2_combine_hip<<<dim3(H,n_tokens),D>>>(part.p,meta.p,dy.p,np,H);
    HIP_OK(hipDeviceSynchronize());
    return dy.read(out)&&compare("DFlash2 attention",ref,out,0.002);
}
int main() {
    bool ok=true;
    ok &= check_bf16(5); ok &= check_bf16(16);
    ok &= check_attn(224,7); ok &= check_attn(2048,16);
    return ok?0:1;
}
