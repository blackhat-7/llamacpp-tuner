# Glimmer Turbo on RDNA3

This builds the MIT-licensed [glimmer-turbo patch](https://github.com/NevermindNilas/glimmer-turbo/tree/3e5dfe8808c09177b22c5d15e392531f2af3c576) against llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841`, with the local HIP port in `rdna3-port.patch`. Both upstream downloads are pinned by SHA-256. The build uses ROCm SDK 10.2.0 and gfx1100.

```bash
engines/llama.cpp/muse-turbo/build.sh
```

The output is `$LCT_HOME/llama.cpp-glimmer-turbo-rdna3`. The runtime uses the official Muse Glimmer 1.5 INT4 Q4_K target and matching DFlash2 INT4 draft. The profile keeps full F16 K/V, one slot and 262,144 context tokens. Target temperature, top-p and top-k stay at 1, 0.95 and 64.

The loader checks the uniform Q4_K blocks and packs them into 133 bytes per 256 weights. The AMD verification kernel reads coalesced K16 strips. `GGML_CUDA_U4_BITS=16` uses two 8-bit WMMA planes with FP32 accumulation. `GGML_CUDA_U4_BITS=fp16` uses one FP16 WMMA with FP32 accumulation. Wide prompt batches reconstruct the original Q4_K bytes and run the normal HIP matmul. The attention path groups the 16 query heads sharing each F16 cache head, with query staging in LDS.

The tree verifies several possible continuations together. Rejection uses the actual proposal distribution, and accepted residual samples can continue along verified alternate branches. The draft lattice, convolution, selector and target norm/KV/top-k fusions use HIP kernels. `DFLASH2_TOP_K=32` expands the draft candidate set, including the rank256 fused selector. `SPEC_TREE_RESIDUAL_RANK` selects the experimental residual-based branch ranking. These options change proposal efficiency only.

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
