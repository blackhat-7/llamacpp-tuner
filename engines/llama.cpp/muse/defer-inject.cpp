// One-slot, text-only DFlash2 optimization for llama.cpp RDNA r563.
// The verifier's cache and target logits have already been produced when
// common_speculative_process runs. Inject the accepted prefix after target
// sampling instead of injecting all proposals and then trimming them again.
#include "speculative.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {
std::atomic<common_speculative *> eligible{nullptr};
struct Pending {
    common_speculative *spec=nullptr;
    common_batch batch;
};
thread_local Pending pending;
thread_local uint64_t deferred=0,saved_rows=0;

bool enabled() {
    const char *value=std::getenv("MUSE_DEFER_DFLASH_INJECT");
    return value && std::atoi(value)!=0;
}

template<class Fn> Fn lookup(const char *name) {
    auto original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,name));
    if (!original) {
        std::fprintf(stderr,"[defer-inject] unresolved %s: %s\n",name,dlerror());
        std::abort();
    }
    return original;
}

bool real_process(common_speculative *spec, const common_batch &batch) {
    using Fn=decltype(&common_speculative_process);
    static const Fn original=lookup<Fn>("_Z26common_speculative_processP18common_speculativeRK12common_batch");
    return original(spec,batch);
}

void flush_pending(size_t count) {
    if (!pending.spec) return;
    if (count>pending.batch.tokens.size() || count==0) {
        std::fprintf(stderr,"[defer-inject] invalid accepted row count\n");
        std::abort();
    }
    saved_rows+=pending.batch.tokens.size()-count;
    pending.batch.tokens.resize(count);
    const bool ok=real_process(pending.spec,pending.batch);
    pending.spec=nullptr;
    pending.batch.tokens.clear();
    if (!ok) {
        std::fprintf(stderr,"[defer-inject] draft injection failed\n");
        std::abort();
    }
    ++deferred;
    if (deferred==1 || deferred%128==0) {
        std::fprintf(stderr,"[defer-inject] rounds=%llu, avoided=%llu rows\n",
            static_cast<unsigned long long>(deferred),static_cast<unsigned long long>(saved_rows));
    }
}
} // namespace

common_speculative *common_speculative_init(common_params_speculative &params, uint32_t n_seq) {
    using Fn=decltype(&common_speculative_init);
    static const Fn original=lookup<Fn>("_Z23common_speculative_initR25common_params_speculativej");
    auto *spec=original(params,n_seq);
    if (!enabled() || n_seq!=1 || !spec || !params.draft.ctx_dft) return spec;
    if (llama_model_dflash_selector_top_k(llama_get_model(params.draft.ctx_dft))<=0) return spec;
    // Only DFlash2 and stateless prompt lookup may share this path. Other
    // draft architectures have hidden acceptance/rollback dependencies.
    for (auto type:params.types) {
        switch(type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                break;
            default:
                return spec;
        }
    }
    eligible.store(spec,std::memory_order_release);
    std::fprintf(stderr,"[defer-inject] enabled for single-slot DFlash2 text verification\n");
    return spec;
}

bool common_speculative_process(common_speculative *spec, const common_batch &batch) {
    if (spec!=eligible.load(std::memory_order_acquire) || !spec) return real_process(spec,batch);
    if (pending.spec) {
        // A verified batch normally reaches accept/accept_partial before the
        // next target decode. If a canceled request skipped that callback,
        // its feature buffer is no longer safe to use. Decline further
        // deferral; the original draft alignment handles the new prompt.
        std::fprintf(stderr,"[defer-inject] missing accept callback; disabling deferral\n");
        pending.spec=nullptr;
        pending.batch.tokens.clear();
        eligible.store(nullptr,std::memory_order_release);
        return real_process(spec,batch);
    }
    auto &dp=common_speculative_get_draft_params(spec,0);
    if (!dp.result || dp.result->empty() || !batch.has_token() || batch.has_embd() ||
        batch.size()!=int(dp.result->size()+1)) return real_process(spec,batch);
    for (int i=0;i<batch.size();++i) {
        const auto &token=batch.tokens[i];
        const llama_token expected=i==0 ? dp.id_last : (*dp.result)[i-1];
        if (token.seq_id!=0 || !token.seq_ids_extra.empty() || token.pos[0]!=dp.pos0+i ||
            token.id!=expected || !token.output || token.embd.data || token.state.data) {
            return real_process(spec,batch);
        }
    }
    // Own the metadata. DFlash2 process only consumes text token positions
    // and the still-live target layer input buffer; no batch pointer or
    // non-owning embedding view is retained.
    pending.spec=spec;
    pending.batch.tokens=batch.tokens;
    return true;
}

void common_speculative_accept(common_speculative *spec, llama_seq_id seq_id, uint16_t n_accepted) {
    using Fn=decltype(&common_speculative_accept);
    static const Fn original=lookup<Fn>("_Z25common_speculative_acceptP18common_speculativeit");
    if (pending.spec==spec && spec && seq_id==0) flush_pending(size_t(n_accepted)+1);
    original(spec,seq_id,n_accepted);
}

void common_speculative_accept_partial(common_speculative *spec, llama_seq_id seq_id, uint16_t n_accepted) {
    using Fn=decltype(&common_speculative_accept_partial);
    static const Fn original=lookup<Fn>("_Z33common_speculative_accept_partialP18common_speculativeit");
    // Checkpoint replay needs the original process semantics before rollback.
    if (pending.spec==spec && spec && seq_id==0) flush_pending(pending.batch.tokens.size());
    original(spec,seq_id,n_accepted);
}

void common_speculative_free(common_speculative *spec) {
    using Fn=decltype(&common_speculative_free);
    static const Fn original=lookup<Fn>("_Z23common_speculative_freeP18common_speculative");
    if (pending.spec==spec) {
        pending.spec=nullptr;
        pending.batch.tokens.clear();
    }
    if (eligible.load(std::memory_order_acquire)==spec) eligible.store(nullptr,std::memory_order_release);
    original(spec);
}
