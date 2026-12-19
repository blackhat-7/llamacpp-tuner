// Host-only proposal correction calibration. This library chains with the
// existing DFlash2 temperature/verification-cap shim, uses the selector's
// optional unused lattice padding, and returns an adjusted private copy.
// Gain 1 returns the original pointer and bytes unchanged.
#include "speculative.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

namespace {
std::atomic<common_speculative *> eligible{nullptr};
std::atomic<int> noise_rows{0};
std::atomic<float> gain{1.0f};
thread_local bool active=false;
thread_local bool warned=false;
thread_local std::vector<float> private_lattice;

template<class Fn> Fn lookup(const char *name) {
    auto result=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,name));
    if (!result) { std::fprintf(stderr,"[selector-control] unresolved %s: %s\n",name,dlerror()); std::abort(); }
    return result;
}

float read_gain() {
    const char *path=std::getenv("MUSE_DFLASH_SELECTOR_GAIN_FILE");
    if (path) {
        if (FILE *file=std::fopen(path,"r")) {
            float value=1.0f;
            const bool valid=std::fscanf(file,"%f",&value)==1 && std::isfinite(value);
            std::fclose(file);
            if (valid) return value;
        }
        std::fprintf(stderr,"[selector-control] invalid or missing gain file; using 1\n");
    }
    return 1.0f;
}
} // namespace

common_speculative *common_speculative_init(common_params_speculative &params,uint32_t n_seq) {
    using Fn=decltype(&common_speculative_init);
    static const Fn original=lookup<Fn>("_Z23common_speculative_initR25common_params_speculativej");
    auto *spec=original(params,n_seq);
    if (spec && n_seq==1 && params.draft.ctx_dft && std::getenv("MUSE_DFLASH_SELECTOR_GAIN_FILE")) {
        const auto *model=llama_get_model(params.draft.ctx_dft);
        if (llama_model_dflash_selector_top_k(model)>0) {
            char field[32]{};
            int rows=params.draft.n_max+1;
            if (llama_model_meta_val_str(model,"dflash.block_size",field,sizeof(field))>=0) {
                const int trained=std::atoi(field);
                if(trained>0) rows=std::min(rows,trained);
            }
            if (rows>1) {
                noise_rows.store(rows,std::memory_order_relaxed);
                eligible.store(spec,std::memory_order_release);
                std::fprintf(stderr,"[selector-control] one-slot selector lattice %d rows\n",rows);
            }
        }
    }
    return spec;
}

void common_speculative_begin(common_speculative *spec,llama_seq_id seq,const llama_tokens &prompt) {
    using Fn=decltype(&common_speculative_begin);
    static const Fn original=lookup<Fn>("_Z24common_speculative_beginP18common_speculativeiRKSt6vectorIiSaIiEE");
    if(spec && seq==0 && spec==eligible.load(std::memory_order_acquire)) {
        const float value=read_gain();
        gain.store(value,std::memory_order_relaxed);
        std::fprintf(stderr,"[selector-control] proposal correction gain %.4f\n",value);
    }
    original(spec,seq,prompt);
}

void common_speculative_draft(common_speculative *spec) {
    using Fn=decltype(&common_speculative_draft);
    static const Fn original=lookup<Fn>("_Z24common_speculative_draftP18common_speculative");
    struct Reset { bool old; ~Reset(){active=old;} } reset{active};
    active=spec && spec==eligible.load(std::memory_order_acquire) && gain.load(std::memory_order_relaxed)!=1.0f;
    original(spec);
}

float *llama_get_embeddings_nextn(llama_context *ctx) {
    using Fn=decltype(&llama_get_embeddings_nextn);
    static const Fn original=lookup<Fn>("llama_get_embeddings_nextn");
    float *data=original(ctx);
    if(!active || !data) return data;
    const auto *model=llama_get_model(ctx);
    const int k=llama_model_dflash_selector_top_k(model);
    if(k<=0) return data;
    const int stride=llama_model_n_embd(model);
    const int rows=noise_rows.load(std::memory_order_relaxed);
    const int unary_offset=k+k*k;
    const int marker=unary_offset+k;
    if (rows<=1 || marker>=stride || data[stride+marker]!=1048573.0f) {
        if(!warned) {
            std::fprintf(stderr,"[selector-control] no marked unary lattice; using original q\n");
            warned=true;
        }
        return data;
    }
    const size_t count=size_t(rows)*stride;
    private_lattice.assign(data,data+count);
    const float g=gain.load(std::memory_order_relaxed);
    for(int i=1;i<rows;++i) {
        float *row=private_lattice.data()+size_t(i)*stride;
        if(row[marker]!=1048573.0f) continue; // cropped prefix tail is unused
        for(int pred=0;pred<k;++pred) for(int candidate=0;candidate<k;++candidate) {
            float &score=row[k+pred*k+candidate];
            const float unary=row[unary_offset+candidate];
            score=unary+g*(score-unary);
        }
    }
    return private_lattice.data();
}

void common_speculative_free(common_speculative *spec) {
    using Fn=decltype(&common_speculative_free);
    static const Fn original=lookup<Fn>("_Z23common_speculative_freeP18common_speculative");
    if(spec==eligible.load(std::memory_order_acquire)) eligible.store(nullptr,std::memory_order_release);
    original(spec);
}
