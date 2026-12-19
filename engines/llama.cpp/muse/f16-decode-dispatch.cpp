// Reuse the already compiled 8x16 prefill MMA kernel for global decode/verify.
// in the exact r563 gfx1100 backend. Stock prefill and local SWA stay intact.
#include "ggml.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <string>

struct ggml_backend_cuda_context;


namespace {
using Attention = void (*)(ggml_backend_cuda_context &, ggml_tensor *);
constexpr const char * tile_symbol =
    "_Z29ggml_cuda_flash_attn_ext_tileR25ggml_backend_cuda_contextP11ggml_tensor";
std::atomic<unsigned long> selected{0};

int find_backend(dl_phdr_info * info, size_t, void * context) {
    const std::string path = info->dlpi_name;
    const auto slash = path.find_last_of('/');
    if ((slash == std::string::npos ? path : path.substr(slash + 1)) !=
        "libggml-hip-gfx1100.so") {
        return 0;
    }
    *static_cast<std::string *>(context) = path;
    return 1;
}

Attention original_tile() {
    std::string path;
    dl_iterate_phdr(find_backend, &path);
    void * handle = path.empty() ? nullptr : dlopen(path.c_str(), RTLD_NOLOAD | RTLD_NOW);
    auto original = handle ? reinterpret_cast<Attention>(dlsym(handle, tile_symbol)) : nullptr;
    if (!original) {
        std::fprintf(stderr, "muse-f16: r563 original tile dispatcher not found\n");
        std::abort();
    }
    // Keep this reference for the process lifetime.
    return original;
}

bool flag(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

bool aligned(const ggml_tensor * tensor) {
    if (!tensor) {
        return true;
    }
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (tensor->nb[axis] % 16) {
            return false;
        }
    }
    return true;
}

bool is_target(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];

    if (!q || !k || !v ||
        q->type != GGML_TYPE_F32 ||
        k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        q->ne[0] != 128 || k->ne[0] != 128 || v->ne[0] != 128 ||
        q->ne[2] != 32 || k->ne[2] != 2 || v->ne[2] != 2 ||
        q->ne[1] < 1 || q->ne[1] > 8 ||
        k->ne[1] <= 0 || k->ne[1] % 256 || k->ne[1] != v->ne[1] ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2 ||
        k->nb[1] != 512 || v->nb[1] != 512 ||
        k->nb[2] != 256 || v->nb[2] != 256 ||
        // The allocated sequence stride is stable across verify widths.
        // Exclude the small SWA caches entirely.
        k->nb[3] % 512 || v->nb[3] % 512 ||
        k->nb[3] / 512 < 8192 || v->nb[3] / 512 < 8192) {
        return false;
    }

    // No sink, kv_rows, indexed bias or other nonstandard attention operands.
    for (int index = 4; index < GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS; ++index) {
        if (dst->src[index]) {
            return false;
        }
    }
    if (dst->src[11]) {
        return false;
    }
    const bool derived = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS] &&
                         dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO] &&
                         dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];
    if (!mask && !derived) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 ||
                 mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1])) {
        return false;
    }
    float max_bias = 0, softcap = 0;
    std::memcpy(&max_bias, &dst->op_params[1], sizeof(max_bias));
    std::memcpy(&softcap, &dst->op_params[2], sizeof(softcap));

    // All operands follow the original GQA alignment predicate.
    return max_bias == 0.0f && softcap == 0.0f && aligned(q) && aligned(k) && aligned(v) && aligned(mask);
}
} // namespace

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & context, ggml_tensor * dst) {
    static const Attention original = original_tile();
    static const bool enabled = flag("MUSE_F16_WIDE_DECODE");
    static const bool trace = flag("MUSE_F16_WIDE_DECODE_TRACE");
    static const Attention wide = reinterpret_cast<Attention>(
        dlsym(RTLD_DEFAULT, "muse_prefill_mma"));
    if (enabled && is_target(dst)) {
        if (!wide) {
            std::fprintf(stderr, "muse-f16-wide: missing prefill8x16 extension symbol\n");
            std::abort();
        }
        const auto count = ++selected;
        if (trace && count <= 10) {
            std::fprintf(stderr, "muse-f16-wide: dispatch=%lu q=%lld kv=%lld\n",
                         count, static_cast<long long>(dst->src[0]->ne[1]),
                         static_cast<long long>(dst->src[1]->ne[1]));
        }
        wide(context, dst);
        return;
    }
    original(context, dst);
}
