# Glimmer Turbo on RDNA3

This builds the MIT-licensed [glimmer-turbo patch](https://github.com/NevermindNilas/glimmer-turbo/tree/3e5dfe8808c09177b22c5d15e392531f2af3c576) against llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841`, with the local HIP port in `rdna3-port.patch`. Both upstream downloads are pinned by SHA-256. The build uses ROCm SDK 10.2.0 and gfx1100.

```bash
engines/llama.cpp/muse-turbo/build.sh
```

The output is `$LCT_HOME/llama.cpp-glimmer-turbo-rdna3`. The runtime uses the official Muse Glimmer 1.5 INT4 Q4_K target and matching DFlash2 INT4 draft. The profile keeps full F16 K/V, one slot and 262,144 context tokens. Target temperature, top-p and top-k stay at 1, 0.95 and 64.

The loader checks the uniform Q4_K blocks and packs them into 133 bytes per 256 weights. The AMD verification kernel reads coalesced K16 strips. `GGML_CUDA_U4_BITS=16` uses two 8-bit WMMA planes with FP32 accumulation. `GGML_CUDA_U4_BITS=fp16` uses one FP16 WMMA with FP32 accumulation. Wide prompt batches reconstruct the original Q4_K bytes and run the normal HIP matmul. The attention path groups the 16 query heads sharing each F16 cache head, with query staging in LDS.

The tree verifies several possible continuations together. Rejection uses the actual proposal distribution, and accepted residual samples can continue along verified alternate branches. The draft lattice, convolution, selector and target norm/KV/top-k fusions use HIP kernels. `DFLASH2_TOP_K=32` expands the draft candidate set, including the rank256 fused selector. `SPEC_TREE_RESIDUAL_RANK` selects the experimental residual-based branch ranking. These options change proposal efficiency only.

## Dual-GPU prefill

```bash
engines/llama.cpp/muse-turbo/build.sh prefill
```

The output is `$LCT_HOME/llama.cpp-glimmer-turbo-prefill`. This mode also needs the CUDA 13.4 toolkit and builds the CUDA backend for the RTX 4070 (`sm_89`). Set `NVCC` if the compiler is outside the default toolkit path. Both HIP and CUDA load as separate backend modules.

The `prefill.patch` enables these options for the served profile.

- `GGML_HIP_U4_WIDE=64x128` uses a dedicated wide FP16 matrix kernel with FP32 accumulation and the original compact weight codes.
- `MUSE_PREFILL_ATTENTION=3` shares each F16 KV tile across eight query positions and all sixteen grouped heads.
- `MUSE_GPU_PIPELINE=1` uses a second, prefill-only replica for cold text prompts of 16K tokens or more. The replica borrows the target's XTX weights and corresponding KV storage. `MUSE_PREFILL_CUDA_FRACTION=0.52` and `MUSE_PREFILL_UBATCH=1536` set the measured layer split and physical batch size. The target receives the other layers' KV at handoff, releases the replica and reads the final 8,192 tokens normally.
- `LCT_DFLASH2_SHORT_PREFILL=1` limits draft injection to the required windows and checks KV availability at checkpoint reuse.

The combined numerical gates are `prefill-u4-gate` and `prefill-attention-gate`. See `docs/muse-glimmer15-research.md` for the matched 200K tests. The single-GPU build remains available for rollback.

Run the following tests with the GPU idle. Use the profile's `LD_LIBRARY_PATH` for the built runtime libraries. The tree sampler tests run on CPU.

```bash
cd "$LCT_HOME/llama.cpp-glimmer-turbo-rdna3"
./u4-gate
./draft-gate
./lattice-gate
SMALLOPS_TEST_F16=1 SMALLOPS_TEST_TOPK=1 SMALLOPS=15 ./test-smallops 2560 1 1 1000 7 16 24
ROCR_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ./test-tree 42 32 200 0 0
ROCR_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ./test-tree-sampling 20000 32 1 0
```

Measurements and experimental settings are in `docs/muse-glimmer15-research.md`.

## Faster verification and compact prefill

```bash
engines/llama.cpp/muse-turbo/build.sh next
```

The output is `$LCT_HOME/llama.cpp-glimmer-turbo-next`. This adds `next.patch` to the dual-GPU build. The target retains the official INT4 weights and F16 KV.

- `GGML_HIP_U4_FAST_VERIFY=1` uses the measured narrow matrix tiles for widths up to 32. `GGML_HIP_U4_WIDE_SWIGLU=1` fuses the wide gate/up and activation steps.
- `MUSE_COMPACT_PREFILL_MASK=1` moves physical cache positions and query positions through the graph. HIP computes the exact causal mask within attention. CUDA expands a scratch mask locally for its faster existing matrix-core kernel. The target's sliding-window ring is sized for the replica's physical batch.
- `MUSE_PREFILL_AUTOBALANCE=1` uses the measured XTX and 4070 matrix and attention rates, prompt depth and available CUDA memory to choose a layer boundary. `MUSE_PREFILL_CUDA_FRACTION` caps that choice. The served profile caps the split at `MUSE_PREFILL_CUDA_FRACTION=0.52` (28 layers) and uses `MUSE_PREFILL_UBATCH=2048`. Each submission holds up to eight physical batches.
- The experimental `MUSE_FFN_SPLIT=26` (with `-dev ROCm0,CUDA0 -ts 1,0`) distributes exact FFN weight blocks across GPUs. `DFLASH2_REFINE=2`, `DFLASH2_REFINE_GATE=.20` and `DFLASH2_PROPOSAL_TEMP_SCALE=.75` test proposal-only refinement and calibration. See the research measurements before enabling these settings.

The additional gates are `narrow-gate`, `wide-fused-gate`, `compact-attention-gate`, `compact-attention-cuda-gate` and `ffn-split-gate`. The last takes the directory containing both backend libraries. `attention-balance` takes the same directory and measures the attention rates at 65K and 196K. The CPU sampler can test the refined branches with `./test-tree-sampling 20000 32 1 0 1`.

The `next` build applies `cold-prefill.patch`, `cached-prefill.patch` and `unpack.patch` before the chat patch.
For eligible text prompts of at least 16,384 tokens, replay up to one cached
microbatch (2,048 tokens in the profile) so both GPUs can read the prompt.
For longer matches, the normal checkpoint selection runs first. With DFlash2
and at least 16,384 new tokens, the second GPU imports its layers' occupied
KV rows and both cache maps. The pair reads the new text. On a failed write,
the server discards the affected state before replaying the prompt. Short
follow-ups stay on the XTX.
The XTX transposes F16 values once per attention call in temporary memory.
The 4070 handles two query heads together. The handoff copies through the last
occupied cell on each single-stream cache with row-major values.
With DFlash2 the XTX reads the last 4,100 tokens to keep a full draft window
at the checkpoint 2,052 tokens before the end. Other drafts keep the 8,192-token tail.
See `experiments/glimmer/README.md` for the cold read and follow-up test.

On gfx1100 the FP16 verifier permutes bytes before unpacking the signed
INT4 codes. This puts each pair in separate half lanes for a single mask.
The 8- and 16-column kernels use the same number of waves per reduction
as before. Run `narrow-gate` to check the selected prefetch depths.

The `next` build also applies [Glimmer Turbo's shared chat patch](https://github.com/NevermindNilas/glimmer-turbo/pull/5).
`GLIMMER_CHAT_CACHE=1` keeps separate conversations that share a long opening file
in the existing RAM cache. Set it to 0 in the profile to restore the original policy.
Replay instructions are in `experiments/glimmer/README.md`.

`SPEC_TREE_LOOKUP=1` lets the single-slot DFlash2 verifier use a span of the
original prompt after 16 matching tokens. The target samples each token. A
mismatch ends the span. With no match, normal DFlash2 drafting continues.
Set it to 0 to disable source lookup independently of the chat cache.
