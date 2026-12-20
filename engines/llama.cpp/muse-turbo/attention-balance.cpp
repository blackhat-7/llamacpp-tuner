#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <stdexcept>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all_from_path(argv[1]);
    for (const char * device : {"ROCm0", "CUDA0"}) {
        ggml_backend_ptr gpu(ggml_backend_init_by_name(device, nullptr));
        if (!gpu) return 1;
        for (int nkv : {65536, 196608}) {
            constexpr int nq=1536, d=128, h=32, kh=2;
            ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead_custom(8,false),nullptr,true}));
            auto * q=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,d,nq,h);
            auto * k=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F16,d,nkv,kh);
            auto * v=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F16,d,nkv,kh);
            auto * mask=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I32,nkv+nq);
            auto * out=ggml_flash_attn_ext(ctx.get(),q,k,v,mask,1/std::sqrt(float(d)),0,0);
            auto * graph=ggml_new_graph_custom(ctx.get(),8,false);
            ggml_build_forward_expand(graph,out);
            ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(),gpu.get()));
            if (!buffer) return 1;
            for (auto * t : {q,k,v}) ggml_backend_tensor_memset(t,0,0,ggml_nbytes(t));
            std::vector<int32_t> positions(nkv+nq);
            for (int i=0;i<nkv;++i) positions[i]=i;
            for(int i=0;i<nq;++i) positions[nkv+i]=nkv-nq+i;
            ggml_backend_tensor_set(mask,positions.data(),0,positions.size()*4);
            if (ggml_backend_graph_compute(gpu.get(),graph) != GGML_STATUS_SUCCESS) return 1;
            auto start=std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(gpu.get(),graph) != GGML_STATUS_SUCCESS) return 1;
            double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            const double ops=4.0*nq*(nkv-(nq-1)/2.0)*h*d;
            float first=1;ggml_backend_tensor_get(out,&first,0,sizeof(first));
            printf("%s nq%d nkv%d %.2f ms %.2f TFLOPS output %.5f\n",device,nq,nkv,sec*1000,ops/sec/1e12,first);
            if (first!=0) return 1;
        }
    }
}
