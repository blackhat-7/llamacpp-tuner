// Prefill uses the stock Q4_1->F16 staging arithmetic (or F16 input directly),
// while the GQA16 x 8-query tile halves the number of KV sweeps.
#define launch_fattn launch_fattn_muse_prefill
#include "fattn-mma-f16.cuh"
#undef launch_fattn

extern "C" void muse_prefill_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Bypass the original top-level FA dispatcher, so set its device first.
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_flash_attn_ext_mma_f16_case<
        128, 128, 8, 16, GGML_TYPE_F16, GGML_TYPE_F16, false>(ctx, dst);
}
