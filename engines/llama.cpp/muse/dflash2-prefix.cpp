// r563 DFlash2 selector/constructor from src/models/dflash2.cpp, with only proposal-prefix projection and padding changed.
// Use full trained block and cap actual verifier proposals at MUSE_DFLASH_HEAD_PREFIX.
#include "models.h"
#include "llama-impl.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    // The backbone still has every trained block row. Only the output
    // projection and selector are cropped to the proposal prefix.
    const int64_t full_tokens = g.n_tokens;
    const int64_t n_tokens = res->t_logits->ne[1];
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t full_tokens_per_block = full_tokens / n_blocks;
    GGML_ASSERT(full_tokens % n_blocks == 0 && tokens_per_block <= full_tokens_per_block);
    GGML_ASSERT(tokens_per_block == full_tokens_per_block || n_blocks == 1);
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const bool export_unary = std::getenv("MUSE_DFLASH_SELECTOR_GAIN_FILE") != nullptr;
    const int64_t row_used = top_k + top_k * top_k + (export_unary ? top_k + 1 : 0);
    GGML_ASSERT(row_used <= n_embd);

    // Under `-sm tensor` the draft logits are vocabulary-split: the lm_head is the target's, whose
    // placement is the target's policy (`output.weight` is split on its vocabulary axis), so a device
    // holds only its share of the vocabulary.  The selector reduces along exactly that axis -- the
    // `ggml_top_k` below picks the candidates and the `ggml_get_rows` reads their values back -- which a
    // per-device op cannot do (the Meta backend aborts on a per-row op over a row that straddles a
    // split).  All-gather the logits first: every device then holds the whole row, the selector runs
    // locally and identically on all of them, and the candidate ids keep their global vocabulary
    // positions.  Single-device/`-sm layer` graphs keep the plain path (the op is not built at all).
    ggml_tensor * logits = res->t_logits;
    // `devices` is the meta wrapper itself (one entry, `is_meta`) for a >= 2-device tensor split, so this
    // is exactly "the logits are vocab-split": a single device has no split, and a tensor split over one
    // device skips the wrapper (`llama_prepare_model_devices`).
    if (llm_split_mode_is_tensor_like(model.split_mode()) && model.devices.size() == 1 && model.devices[0].is_meta) {
        logits = ggml_all_gather(ctx0, logits);
        g.cb(logits, "dflash2_logits_gathered", -1);
    }

    ggml_tensor * candidates  = ggml_top_k(ctx0, logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits, 1, logits->ne[0], n_tokens);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    ggml_tensor * hidden = res->t_embd;
    if (n_tokens < full_tokens) {
        hidden = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_tokens, hidden->nb[1], 0);
    }
    ggml_tensor * gate = g.build_lora_mm(model.dflash_selector_hidden, hidden);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        // Proposal-only calibration: the low-rank conditional correction and
        // the shared LM-head unary logits can have different quantization
        // errors. Changing this gain changes q, never target logits or p.
        if (const char *value = std::getenv("MUSE_DFLASH_SELECTOR_GAIN")) {
            char *end = nullptr;
            const float gain = std::strtof(value, &end);
            if (end != value && *end == '\0' && std::isfinite(gain) && gain != 1.0f) {
                score = ggml_scale(ctx0, score, gain);
            }
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        if (export_unary) {
            // Extend only unused lattice padding. The stock sampler still
            // reads its original token IDs and conditional scores.
            row = ggml_concat(ctx0, row, unary_run, 0);
            ggml_tensor * marker = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_pos, n_blocks), 1048573.0f);
            row = ggml_concat(ctx0, row, marker, 0);
        }
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, full_tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    // Only the caller's retained proposal prefix is consumed. Keep the
    // existing output row ABI so the regular DFlash2 sampler can walk it.
    if (block_size < full_tokens_per_block) {
        packed = ggml_pad(ctx0, packed, 0, full_tokens_per_block - block_size, 0, 0);
    }
    packed = ggml_reshape_2d(ctx0, packed, n_embd, full_tokens_per_block * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    const char *value = std::getenv("MUSE_DFLASH_HEAD_PREFIX");
    const int cap = value ? std::atoi(value) : 0;
    if (cap > 0 && ubatch.n_seqs_unq == 1 && n_tokens == hparams.dflash_block_size && cap + 1 < n_tokens) {
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], cap + 1, cur->nb[1], 0);
        static bool announced = false;
        if (!announced) {
            std::fprintf(stderr, "[draft-head-prefix] full backbone %lld rows, head/selector %d rows\n",
                static_cast<long long>(n_tokens), cap + 1);
            announced = true;
        }
    }
    build_logits(cur);

    build_dflash2_selector(*this, model, inp_tokens);
}
