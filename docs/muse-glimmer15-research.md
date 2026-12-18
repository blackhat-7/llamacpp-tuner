# Muse Glimmer 1.5 30B (2026-12-19)

Goal: best quality at 100+ tokens/s and at least 200K context on the RX 7900 XTX and RTX 4070.

## Weights

Meta's [INT4 GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), revision `916bf4e6737f6e99751310a7d4c569f21da516aa`. The trained INT4 weights are stored as Q4_K. Meta reports a 2% average accuracy loss from BF16 and stronger coding results than Qwen4-35B-A3B. The GGUF conversion preserves the trained 4-bit codes. The matched DFlash2 drafter uses the same release.

| File | GB | SHA-256 |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.686 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.884 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.664 | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

The three files live in `tmp/models/meta-models%2FMuse-Glimmer-1.5-30B-GGUF/` and match their hashes. The text tests skip the projector. The 1.5 vision projector needs llama.cpp PR #35153, merged after the b13467 release.

## Measurements

Server timings at temperature 1, top-p 0.95, top-k 64, xhigh reasoning. Full GPU placement, f16 KV, one slot. Each row is one code and one prose sample except where marked. Draft sizes are the maximum proposed tokens per round. Raw logs and results are in `tmp/scratch/muse-glimmer15/`.

| Build and draft | Depth | Code t/s | Prose t/s |
|---|---:|---:|---:|
| b13467 Vulkan, no draft | short | 47 | 47 |
| b13467 Vulkan, 15 greedy | short | 35 | 31 |
| b13467 Vulkan, 5 greedy | short | 83 | 97 |
| b13467 Vulkan, 3 probabilistic | short | 96 | 93 |
| b13467 Vulkan, 4 probabilistic | short | 93 | 112 |
| b13467 Vulkan, 5 probabilistic | short | 105 | 82 |
| b13467 Vulkan, 7 probabilistic | short | 83 | 101 |
| b13467 Vulkan, 4 probabilistic | 8K | 94 | 91 |
| b13467 Vulkan, 4 probabilistic, 256K allocation | 200K | 68 | 75 |
| Unsloth b12588 HIP, 5 probabilistic | short | 59 | 40 |
| b13467 HIP, ROCm 10.2, 4 probabilistic | short | 85 | 90 |
| b13467 HIP, device kernel args | short | 81 | 82 |
| b13467 Vulkan, 4070 drafter | 8K | 20 | – |

The 256K Vulkan profile uses 19.5 GiB VRAM at idle. A 204,760-token request read in 390.9 s (523 t/s). The code run produced 768 tokens at 67.5 t/s. The prose follow-up reused 204,499 tokens, reading 248 in 0.96 s and writing 768 at 75.5 t/s. At this depth the model recalled all three facts inserted at 10%, 50%, and 90%. GTT usage during prefill was about 202 MiB.

Probabilistic DFlash2 uses target-distribution rejection sampling in b13467. The five- and seven-token settings vary by text. Four is a balanced starting point. Backend sampling matched a 128-token greedy test at 200K, but slowed the same seeded temperature-1 request from 69 to 53 t/s. Two-GPU tensor splitting failed during graph allocation, and placing only the draft on the 4070 slowed both reading and writing. A scratch Loom build reused the earlier Glimmer kit and the exact weight files, but its full-width KV pool reduced the fitted context to 19K. The 1.5 chat template also adds new recipients and tool rendering. A Loom port needs an exact sliding-window KV ring and the template changes before it can serve as an alternative.

## Deep optimization round

RDNA Boosts r563 (`v20-c4b6890f8-r563`, revision `41ee00549`, extracted from the official image's pinned layers) on ROCm 10.2 fits 256K with f16 KV. Its four-token draft read 8K at ~1,035 t/s and wrote code/prose at 95/86. Short code/prose 101/105. A 200K code read was interrupted at 166K and resumed from cache. The final 38,726 tokens read at 574 t/s, then code generated at 70 t/s, prose at 44, edit at 89. Short edit 151 t/s. The full 200K read took approximately 270 seconds excluding the interruption. Code mean acceptance length 3.50 versus ~3.2 short, so depth-dependent work is the primary limit at this size.

The seven-token draft with confidence threshold 0.35 and n-gram proposals (7 max, 24 match, 3 min) measured short code/prose/edit 95/102/136. Proposal confidence only truncates before a draft draw; the target retains full rejection and residual sampling, as verified in `common/speculative.cpp` and `common/sampling.cpp`. N-gram proposals receive target verification. Width eight was slower (78/51 short), despite crossing the attention WMMA dispatch threshold.

The 40,960-token lean draft (`tmp/scratch/muse-glimmer15/lean-draft/`) preserves all draft tensors and includes the full exact target embedding, selected raw Q4_K target output rows and `d2t`. It lowered draft time per round from about 6 to 4 ms but covered only 92.9% of tokens generated in baseline logs. Combined with an FP16 WMMA attention shim and n-gram proposals, it measured short code/prose/edit 87/80/174. The 4070 standalone lean draft still ran at 20 t/s on code. A second, coverage-corrected lean draft (`lean-draft/covered/`) keeps the same 40,960 rows and includes every token observed in the baseline traces.

The scratch FP16 WMMA shim calls the matching precompiled r563 kernel only on the D128/GQA16 global attention shape. Its 4×8 mode, restricted to stable global cache capacity, measured 92.9 t/s on a seeded 32K code sample versus 87.6 with the original dispatcher. Both tests used full f16 KV and the full drafter. It changes the floating-point reduction order and still needs a quality gate before adoption.

The user approved testing Meta's trained hybrid KV format on 2026-12-19. The scratch Vulkan shim reproduces the cache split from PR #35154. The load log confirms 13 global layers Q4_1 K/V (1,040 MiB at 262K), 39 sliding layers F16 K/V (87.75 MiB at 2,304 cells), and 5 drafter layers F16 K/V (45 MiB). It saves 2.23 GiB VRAM. The first 32K code test measured 85.7 t/s and 792.5 t/s prompt read; short code/prose/edit 94/84/222. At 200K the hybrid read 204,615 tokens at 526 t/s; code/prose/edit 67/50/128. It was not selected for serving.

## Paused and served

The user asked to pause and serve Muse on the existing network endpoint. `muse-glimmer15` serves on port 6868, b13467 Vulkan, 262,144 context, one slot, full F16 KV and full four-token probabilistic DFlash2. Final short seeded code/prose/edit 113.7/97.9/129.5 t/s; 8K code/prose 90–94/91, 200K 67.5/75.5 and recall 3/3. Embedding service stays up. Qwen4 is stopped and available as `qwen4-swift-abl`. The quality comparison to Q8 has not run. Q8 reference download was stopped at 7% in `/tmp/lct-muse-glimmer15-q8-reference/`.

Pending scratch work: `calibration/draft-temp.so` changes only normalized draft proposal probabilities and rereads `scale.txt` per request; test prose with several scales and fixed seeds. `q41-native-r563/build.sh 4` is a prepared, uncompiled native Q4_1 attention TU for the RDNA r563 runtime, with a separate verified constructor shim under `hybrid-kv-r563/`. `lean-draft/covered/` has exact 40,960-row draft output and full embedding with recorded token coverage 100%; the initial 92.9% coverage artifact was deleted. The current served profile does not use scratch shims.
