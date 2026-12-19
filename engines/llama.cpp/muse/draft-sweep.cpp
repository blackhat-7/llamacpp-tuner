// Experiment against llama.cpp RDNA r563 (revision 41ee00549), one server slot.
// Change only the proposal's sampling temperature. The original drafter stores
// its actual proposal probabilities, and the target's rejection sampler sees them.
#include "speculative.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {
std::atomic<float> request_scale{1.0f};
std::atomic<int> request_cap{-1};
std::atomic<float> request_confidence{0.0f};
void trace_begin();

float reread_scale() {
    float scale = 1.0f;
    if (const char *value = std::getenv("MUSE_DRAFT_TEMP_SCALE")) {
        char *end = nullptr;
        const float parsed = std::strtof(value, &end);
        if (end != value && *end == '\0' && std::isfinite(parsed) && parsed > 0.0f) {
            scale = parsed;
        } else {
            std::fprintf(stderr, "[draft-temp] ignoring invalid scale: %s\n", value);
        }
    }
    if (const char *path = std::getenv("MUSE_DRAFT_TEMP_SCALE_FILE")) {
        float from_file = 0.0f;
        if (FILE *file = std::fopen(path, "r")) {
            const bool valid = std::fscanf(file, "%f", &from_file) == 1 &&
                std::isfinite(from_file) && from_file > 0.0f;
            std::fclose(file);
            if (valid) {
                scale = from_file;
            } else {
                std::fprintf(stderr, "[draft-temp] ignoring invalid scale file: %s\n", path);
            }
        } else {
            std::fprintf(stderr, "[draft-temp] cannot read scale file: %s\n", path);
        }
    }
    return scale;
}

template<class Fn>
Fn lookup(const char *symbol) {
    auto result = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, symbol));
    if (!result) {
        std::fprintf(stderr, "[draft-temp] cannot resolve %s: %s\n", symbol, dlerror());
        std::abort();
    }
    return result;
}

struct RestoreTemperature {
    float &temperature;
    float original;
    ~RestoreTemperature() { temperature = original; }
};
} // namespace

void common_speculative_begin(common_speculative *spec, llama_seq_id seq, const llama_tokens &prompt) {
    using Fn = decltype(&common_speculative_begin);
    static const Fn original = lookup<Fn>("_Z24common_speculative_beginP18common_speculativeiRKSt6vectorIiSaIiEE");
    if (spec && seq == 0) {
        const float scale = reread_scale();
        request_scale.store(scale, std::memory_order_relaxed);
        trace_begin();
        int cap = -1; float confidence = 0.0f;
        if (const char *path = std::getenv("MUSE_DRAFT_LIMIT_FILE")) {
            if (FILE *file = std::fopen(path, "r")) {
                if (std::fscanf(file, "%d%f", &cap, &confidence) != 2 || cap < 1 || confidence < 0 || confidence > 1) {
                    cap = -1; confidence = 0;
                }
                std::fclose(file);
            }
        }
        request_cap.store(cap, std::memory_order_relaxed);
        request_confidence.store(confidence, std::memory_order_relaxed);
        std::fprintf(stderr, "[draft-sweep] proposal scale %.4f cap %d confidence %.3f\n", scale, cap, confidence);
    }
    original(spec, seq, prompt);
}

void common_speculative_draft(common_speculative *spec) {
    using Fn = decltype(&common_speculative_draft);
    static const Fn original = lookup<Fn>("_Z24common_speculative_draftP18common_speculative");
    if (!spec) {
        original(spec);
        return;
    }

    auto &params = common_speculative_get_draft_params(spec, 0);
    const float scale = request_scale.load(std::memory_order_relaxed);
    const float scaled = params.temp * scale;
    if (!params.drafting || !params.result_q || params.temp <= 0.0f ||
        !std::isfinite(scaled) || scaled <= 0.0f) {
        original(spec);
        return;
    }

    RestoreTemperature restore{params.temp, params.temp};
    params.temp = scaled;
    const int original_cap = params.n_max;
    const int cap = request_cap.load(std::memory_order_relaxed);
    if (cap > 0 && (original_cap <= 0 || cap < original_cap)) params.n_max = cap;
    original(spec);
    params.n_max = original_cap;
    const float confidence = request_confidence.load(std::memory_order_relaxed);
    if (confidence > 0 && params.result && params.result_q->size() == params.result->size()) {
        // The decision uses the distribution before the proposal draw, independent of the drawn token.
        // Previous positions keep their original probabilities for target rejection sampling.
        for (size_t i = 0; i < params.result_q->size(); ++i) {
            float maximum = 0;
            for (const auto &candidate : (*params.result_q)[i]) maximum = std::max(maximum, candidate.p);
            if (maximum < confidence) {
                params.result->resize(i);
                params.result_q->resize(i);
                break;
            }
        }
    }
}

// Optional trace for plain prose (no grammar). Capture the exact candidate
// distributions already computed by the target and the drafter. No RNG or
// sampler changes. Only the p mass on q's support is needed for overlap.
#include "sampling.h"

namespace {
using DraftDistributions = std::vector<std::vector<llama_token_data>>;
thread_local struct {
    FILE *file = nullptr;
    const DraftDistributions *q = nullptr;
    const llama_tokens *tokens = nullptr;
    common_sampler *sampler = nullptr;
    size_t pos = 0;
    uint64_t round = 0;
} overlap;

void trace_begin() {
    if (overlap.file) {
        std::fclose(overlap.file);
        overlap.file = nullptr;
    }
    if (const char *path = std::getenv("MUSE_DRAFT_OVERLAP_FILE")) {
        // The file must exist. Renaming/removing it disables the next request.
        overlap.file = std::fopen(path, "r+");
        if (overlap.file) {
            std::fseek(overlap.file, 0, SEEK_END);
            std::fprintf(stderr, "[draft-temp] tracing overlap to %s\n", path);
        }
    }
}
} // namespace

llama_token_data_array *common_sampler_get_candidates(common_sampler *sampler, bool do_sort) {
    using Fn = decltype(&common_sampler_get_candidates);
    static const Fn original = lookup<Fn>("_Z29common_sampler_get_candidatesP14common_samplerb");
    auto *candidates = original(sampler, do_sort);
    if (!overlap.file || !overlap.q || overlap.sampler != sampler ||
        !do_sort || overlap.pos >= overlap.q->size() || !candidates) {
        return candidates;
    }

    const size_t pos = overlap.pos++;
    const auto &q = overlap.q->at(pos);
    std::vector<float> p(q.size(), 0.0f);
    double p_sum = 0.0;
    for (size_t i = 0; i < candidates->size; ++i) {
        const auto &item = candidates->data[i];
        if (!(item.p > 0.0f)) continue;
        p_sum += item.p;
        for (size_t j = 0; j < q.size(); ++j) {
            if (item.id == q[j].id) p[j] = item.p;
        }
    }

    std::fprintf(overlap.file,
            "{\"round\":%llu,\"pos\":%zu,\"draft\":%d,\"scale\":%.8g,\"p_sum\":%.9g,\"pairs\":[",
            static_cast<unsigned long long>(overlap.round), pos, overlap.tokens->at(pos),
            request_scale.load(std::memory_order_relaxed), p_sum);
    for (size_t i = 0; i < q.size(); ++i) {
        std::fprintf(overlap.file, "%s[%d,%.9g,%.9g]", i ? "," : "", q[i].id, p[i], q[i].p);
    }
    std::fputs("]}\n", overlap.file);
    return candidates;
}

std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(
        common_sampler *sampler, llama_context *ctx, const std::vector<int> &idxs,
        const llama_tokens &draft, const DraftDistributions &draft_q, bool grammar_first) {
    using Fn = decltype(&common_sampler_sample_and_accept_n_rejection);
    static const Fn original = lookup<Fn>("_Z44common_sampler_sample_and_accept_n_rejectionP14common_samplerP13llama_contextRKSt6vectorIiSaIiEES7_RKS3_IS3_I16llama_token_dataSaIS8_EESaISA_EEb");
    if (!overlap.file || grammar_first || overlap.q) {
        return original(sampler, ctx, idxs, draft, draft_q, grammar_first);
    }

    overlap.q = &draft_q;
    overlap.tokens = &draft;
    overlap.sampler = sampler;
    overlap.pos = 0;
    ++overlap.round;
    struct ClearTrace {
        ~ClearTrace() {
            if (overlap.file) std::fflush(overlap.file);
            overlap.q = nullptr;
            overlap.tokens = nullptr;
            overlap.sampler = nullptr;
        }
    } clear;
    return original(sampler, ctx, idxs, draft, draft_q, grammar_first);
}
