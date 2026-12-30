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

## Resume (2026-12-19)

Goal updated: use Meta's release-quality INT4 weights and normal temperature-1 sampling, with at least 200K context, 150+ prose t/s and faster cold prefill. User authorizes server reloads and the 90% weekly Codex usage cutoff. The original Vulkan profile is the rollback.

The r563 native Q4_1 MMA4×8 shim compiled after fixing the launcher's lambda return type and dispatched on all 13 global layers. With `-ub 512`, 32K cold read 1,060 t/s and reasoning prose 70.5 t/s (seed 42, 768 tokens, mean 2.51). At 204,747 prompt tokens, cold read 736 t/s (+41% over Vulkan), reasoning prose 50.8 (mean 2.37). Saved 32K and 200K slot states in `/tmp/lct-muse-slots/` restore in 0.1–0.3s across batch and draft-width changes. A larger `-ub 2048` read 32K at 1,064 t/s; at 200K cached with maximum draft 7 and per-request cap 3/7, 512-token reasoning prose 69.3/57.5. A proposal-confidence cutoff .35 gave 67.9/60.4, respectively. The first trace confirms temperature-only calibration has ~1% overlap headroom (mean 2.52→2.55). A separate raw completion conditioned on the model's user-visible recipient measured prose 47.7/38.9 for cap 3/7 (temperature 1, 497/509 tokens). The chat benchmark measures unrestricted reasoning, which frequently occupies the entire 768-token generation.

Full QAD audit (`tmp/scratch/muse-glimmer15/check-qad.py`): all 108,802,304 Q4_K blocks in the target use scale code 1 and a single odd min code repeated across all eight subgroups. All 9,984,000 draft blocks use min code 1. This exposes a native group-256 affine layout for exact specialized matrix kernels. Scratch `dense-qad-r563` has a native integer WMMA prefill prototype; `q41-wide-r563` builds full-GQA native attention and wide prefill, with further LDS variants in `q41-lds-r563`. `tree-prototype/tree-probe` is an exact best-first DFlash2 lattice tree driver linked against the pinned r563 libs, with a CPU mask/commit selftest. GPU gate and prefill improvements are in progress. `new-bench.py`, `visible-prose.py`, `run-test.sh`, `run-tree.sh`, `run-vk-test.sh` and `resume-results.jsonl` preserve test commands and results.

Further screening: native Q4_1 full-GQA16 WMMA 2×16 and 4×16 originally spilled heavily. Moving Q to LDS and shrinking the KV tile to 32 rows eliminates scratch (216 VGPR for 2×16). Packed affine Q4_1 2×16 and 8×16 also have zero scratch (203/210 VGPR). The native QAD DS4 prefill prototype's 128×128 tile spilled 101 registers; v2 (64×64, 144 VGPR, no spills) read 32K at 1,029 t/s versus 1,064 stock. The native W4A16 prototype (76 VGPR, FP32 accumulation, same QAD weights) was more accurate in its CPU representational check, but 32K F16 cache read 861 t/s. BLAS32 staging was stopped at 16K, ~280 t/s. Rejected as speed candidates so far.

Exact DDTree pilot against pinned Vulkan b13467: temperature-1 visible prose at short context, warm linear depth7 59.8 t/s / mean2.15; tree budgets3/7/11 55.0/56.7/29.0, mean1.87/2.13/2.42. Tree support improves little and verification width above 8 is costly. ROCm standalone driver aborts while uploading weights (the normal server works). The official reference audit confirms tap IDs, raw embedding and logits, candidate scoring; it keeps full trained 16-position draft block even when verifying a short prefix. The r563 full-block trial with cap3/5/7 measured 200K reasoning prose 56.8/68.5/55.9, visible prose 45.2/43.1/approximately 40. Draft-only target logit scale/softcap override was deliberately absent in the reference and reduced acceptance severely (33.7 t/s). Do not use it. `tree-prototype/dflash2-prefix.so` keeps 16 backbone rows but evaluates only the selected head/selector prefix; `defer-inject.so` injects accepted+anchor hidden rows only (both CPU-tested and dispatched successfully). `selector-control.so` enables request-level correction gain calibration with actual proposal probabilities passed to the verifier.

Dual GPU static offload of global KV/attention to the 4070 while weights stay on XTX dispatched all 13 layers but read only ~184 t/s by 8K; canceled. Vulkan layer split 35% 4070/65% XTX `-ub 2048` gave 630 t/s cold 32K, 30 t/s reasoning, so cross-device synchronization dominates. Mixed r563 HIP + same-source NVIDIA Vulkan backend build is pending. The exact Loom SWA-ring generation experiment is in progress (Loom recurrent row storage can hold local-window and draft rings; reserve only the 13 global pairs in the long KV arena). No scratch change is served yet.

The full-F16 r563 one-sweep global attention kernel plus 16-position DFlash2 backbone, five-token head/verification prefix and accepted-row-only injection reads 204,747 tokens at 764 t/s (F16 KV, QAD INT4 target and drafter, `-ub 2048`), reasoning prose 70.2 and visible prose continuation 44.9. Selector-correction gain sweep 0/0.5/1/1.5/2 at cached 200K gave visible prose 43.0/43.8/44.9/42.5/41.4. Keep gain1. An exact r563 GPU trace of 384 visible tokens/188 rounds found 7.91s kernel time in 8.94s wall, including Q4_K width6 MMVQ 4.47s (56.5%, 23.8ms/round), global F16 attention 1.41s (17.8%, 7.5ms/round), and width16 MMQ 0.63s (3.35ms/round). Fused unary-MUL may produce only cached Q8_1 activations; reading its unmaterialized F32 output initially corrupted the raw16 verify trial. The materialization predicate fix passed 9/9 target top1 and lower-bound KL .000492, but slower 69.9/41.3 reasoning/visible. Uniform-QAD DP4A CPU lane arithmetic matched byte-for-byte; full GPU quality 8/9 top1, KL .000388, but 58.8/40.4, so keep stock MMVQ.

The official ggml-org Q8_0 drafter (2,959,526,912 bytes, pinned revision `4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa`, SHA `b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235`) downloaded and verified. Exact target-only slot clone removes old draft state, then rewinds to the last safe 202,695-token checkpoint and replays 2,052 tokens to regenerate its 2K draft state. F16 wide r563 with 16-position backbone/five-proposal head gave 78.6/47.4 reasoning/visible at 200K; short-block max7 caps3/5/7 gave 60.6/62.3/73.1 reasoning (visible49.1/45.6 for 3/5). The width9–16 exact stock-MMVQ promotion was slower, caps7/11/15 gave 62.4/37.8/44.7. Vulkan Q8 drafter successfully restored the same F16 target-only slot across engines and replayed the suffix (0.92s restore), but 57.9/42.8. Native packed Q4_1 prefill with Q8 drafter gave 762 cold read, 53.5/43.0 reasoning/visible, code71.7/edit116.1, thus no advantage over full F16. Exact mixed r563 HIP + NVIDIA Vulkan layer split read 878 t/s at32K, slower than single HIP; host-feature path for independent 4070 lean drafter improved prior cross-device trial from 20 to 48 short reasoning, still slower than same-device. The 4096-position draft-only window trial is running on rebuilt native F16 shims to determine if more target features improve acceptance.

Loom `ring-proj8` registers at 262K / ~19.8 GB VRAM using recurrent local/draft rings, F16 global cache and original INT4 target. With the earlier exact chunk-max top-k, projection launch fusion and norm/quant fusion, short prose/code/edit 111/99/156; 8K read 1,302, recall all three and a cached key follow-up, 32K read1,202/prose58. The combined `prob-reject-qad-mma-page` package adds native QAD uniform block algebra, shared 16-head page-aligned global WMMA with F32 softmax/accumulation, parallel combine and exact probabilistic DFlash2 rejection; seven synthetic GPU sampler gates pass, 8K recall 3/3 and follow-up correct, 32K read1,386/prose92, fresh 200K read915/prose78 over 2,048 generated reasoning tokens. The truncated 200K response could not reuse its prefix on a subsequent canonical follow-up; canceled the second cold read, so 200K recall on this package remains unverified. Wider depth7/prefill2048 read1,456 at32K, prose76. The text-only template intentionally declines tools and needs the full 1.5 tool/recipient/history implementation before serving coding agents. Reproducible scratch scripts: `loom/ring*/build-*.py`, `loom/patch-prob-reject.py`, `loom/prob-reject-test.py`; keep these for future work.

Final reproducible native profile (same Q8/F16 candidate, `-ub 1024`) loaded locally and completed a fresh 204,747-token cold prompt in 272.1s (752.4 t/s). Four reasoning-prose prompts at seed42 yielded 51.2, 55.5, 59.5 and 53.9 t/s (median54.7); visible continuation43.8, code79.0, edit122.8. Direct user-recipient recall continuation returned all three synthetic strings, and 9 fixed full-context logit positions matched top1 with mean lower-bound KL .00164 (max .00868). Original Vulkan QAD profile replaying the same saved F16 context gave 53.5/58.7/58.0/63.1 reasoning (median58.3) and visible45.3; its earlier cold read was523. Native serves for the faster cold prefill, code and edit and comparable prose. The 4096-window Q8 draft was slower (cold753, reasoning63.3 on original prompt, other prose54/61/57, visible42.0); retain trained 2048. Draft-only raw16 W4A16 matched QAD draft produced one 84.1 t/s reasoning result but representative additional prompts 58.6/61.3/56.6, visible43.6. Wider MMVQ, raw16 and DP4A paths are slower overall. The mixed host-copy 4070 drafter corrected the old transfer bottleneck (short48 vs20) but still loses to XTX. Vulkan cap16 tree fixed some width cost, budget15 verify57.6ms vs earlier~77, only33 t/s visible. No tree or width override serves.

Official last trial: Meta `muse-inference` 0.1.0rc4 ROCm10.0 wheel (SHA `247284a1027ed7534b384b65a2aa12c41918eaf66f8f2009ef7668618b253d47`) installed in `/tmp/lct-muse-official/venv` and used the existing ROCm10.2 SDK. The local PTN path defaults to an incorrect 1.0 tokenizer; explicitly use `model_id = "glimmer_1_5"`, `tokenizer = "tokenizers/glimmer_1_5"`, `reasoning_efforts = ["low", "medium", "high", "xhigh"]` in a config. `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` revision `e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9`, `native-int4/model.ptn` 15,681,371,132 bytes SHA `2beb74572cfea73a4a55769229dd1b10a82105623ab5b11076b1c81e5d336ae2`, `native-int4/dflash2.ptn` 2,309,536,698 bytes SHA `3d4b1b19bfe882529045a5c0d00cdf23e7e3bb963ef90d80f509c82d00ef9aa0`. The official ROCm backend loaded gfx1100, 262144 context and Q4_1 on 13 global layers, sharing the target embedding/head with DFlash2. Normal xhigh T=1/top-p.95/top-k64 with seven drafts: short prose31.2, 32K TTFT-derived read751.1/prose41.2. Both files verified and the temporary PTNs freed after the slower test. No second large official cold prompt was warranted. Logs `muse-official-rocm-15.log`, results `loom/ring-pilot/results.jsonl`. The documented ROCm release supports this architecture experimentally ([official guide](https://github.com/meta-models/muse-inference/blob/main/docs/rocm.md)).

The selected native r563 profile is restored on the explicitly approved `0.0.0.0:6868`, `/health` OK, `/props` 262144 and one slot, alias `muse-glimmer15`, VRAM21.7 GiB. `embed` remains healthy. All GPU benchmarks, downloads and test servers stopped. Final tested profile cold 752 at 204,747 prompt tokens, prose51–60 across four representative prompts (visible43.8), code79/edit123, 200K recall3/3 and top1 9/9 with lower-bound KL .00164. Best experimental cold prefill was Loom915 and prose78 at 200K; its tool schema and deep recall need validation. The measured GPU roof and observed draft acceptance (roughly two emitted tokens per visible prose verification round) leave 150 t/s open. Further low-level sweeps did not materially improve both cold prefill and prose. The full repository suite passed 182/182, lint and pyright passed, format check still flags the two pre-existing Loom files. The requested weekly usage cutoff was 90%; the task stopped after the tested candidates and service restoration below that limit.

## Adaptive draft width trial (2026-12-19)

Ported the controller idea from `ushotmireal/muse-glimmer-rdna3` (greedy 3/7/15) to our probabilistic shim as widths 3/5/7, chosen every 16 rounds by measured round time per committed token (`tmp/scratch/muse-glimmer15/adapt/draft-sweep.cpp`, `MUSE_DFLASH_HEAD_PREFIX=7`). Short T=1, seeds 42/43, fixed 5 vs adaptive: code 92/100 -> 78/84, prose 94/90 -> 84/90, edit 156/155 -> 178/177. Code loses more than edit gains, so it was not adopted; the served profile is unchanged. Its 16-wide verify kernel targets 15-token drafts and does not apply to our 5-token cap.

## Width-specific RDNA3 verifier and hipBLASLt trial (2026-12-19)

The [3090 bug-fix report](https://www.reddit.com/r/LocalLLaMA/comments/1yocjtc/comment/19uc51ndqnrt1/) cites 221 t/s with the same QAD weights; the actual occupied context and sampling details were unstated. The [RDNA3 implementation](https://github.com/ushotmireal/muse-glimmer-rdna3) uses 4/8/16 verification columns and 8/16 waves. Its activation layout differs from r563. `next/qad-verify-widths.cu` adapts the geometry to r563 Q8_1 activations and the audited uniform QAD weight blocks; no target weight or KV precision changes. 30 synthetic matrix shapes (M128/2064, K4096/6656/19968, widths4/6/8/12/16) matched the CPU calculation at every sampled element.

Combined pilot (`next/serve.sh`, `next/pilot.sh`): F16 input conversion with FP32 accumulation/output through hipBLASLt, tuning up to 12 candidate algorithms per shape on the actual XTX. ROCm10.2 needs `HIPBLASLT_TENSILE_LIBPATH` set to the `library/gfx1100` subdirectory. Seven algorithms were available per typical 2048-row GEMM, but cold 32K read only 1,059 t/s vs 1,256 on the first run that fell back to the stock GEMM. Reject Lt. At 32K, verification with cap15 gave prose80/code84/edit239, cap7 prose102/code97/edit180. At restored 200K with a full 16-row head, caps15/7/3/5 gave reasoning52/77/65/69, visible30/40/48/45, code53/78/65/68, edit151/138/86/113 (256 tokens, T=1, seed42).

Stock prefill and a seven-proposal head (`next/validate.sh`, `-ub 4096`) fit 262K in ~23.5 GiB VRAM. At 200K, cap7 reasoning 60.5/52.8/62.7/57.7 (median59.1), visible43.9, code80.0, edit151.8. Cap5 reasoning 63.1/59.7/65.0/62.8 (median62.9), visible43.1, code68.5, edit120.4. Cap7 is the better balanced setting; cap5 favors reasoning prose. Logit gate top1 9/9, KL mean .000414/max .000816; full cold read737 (204,747 tokens), reasoning67 cap5 and recall3/3. The larger prompt batch gives no gain over the prior 752 t/s and uses more VRAM. Use 2048 for the final candidate. Raw results in `resume-results.jsonl` (`next-pilot`, `next-combined`, `next-valid`, `next-validated-cold`), source and logs in `tmp/scratch/muse-glimmer15/next/`.

Final reproducible build (`engines/llama.cpp/muse/build.sh`, `next/adopt.sh`) uses cap7, prefix7, `-b8192 -ub2048`, stock prefill and the audited width-specific verifier. Fresh 204,747-token prefill 759.3 t/s in 269.7s; four T=1 reasoning tests 56.4/60.0/57.0/56.8 (median56.9), visible41.2, code72.6, edit143.4. Relative to the prior profile: read +0.9%, reasoning median +4.0%, visible -5.9%, code -8.1%, edit +16.8%. Recall3/3; matched logit top1 9/9 and mean lower-bound KL .000390 (max .001020); rebuilt matrix gate passed all 30 cases. Serve the cap7 configuration for its edit gains and more balanced cached results. The prefill experiments have not found a material gain. Live profile :6868, ctx262144, one slot, 22.2 GiB VRAM; embed :6870 remains healthy. 182 tests pass, ruff lint and pyright pass; ruff format reports the two existing Loom files.

Matched original-drafter control (`next/thread-compare.sh`): restored original F16 32K/200K slots and ran Meta's QAD INT4 draft model with 15 proposals, target T=1/top-p.95/top-k64. The conventional argmax draft proposal mode still samples every target token from the original target distribution; the match verifier accepts only the target's sampled token. Confirmed in `common/sampling.cpp`. At 32K, argmax/probabilistic proposals gave prose70/91, code73/87, edit89/101. At 200K they gave prose45/60, code49/55, edit153/135, visible29/31. Original matched drafter offers no general gain. Q8 draft with 15 proposals gave 239 edit at 32K (12.8 emitted tokens/53.4ms round) and 151 edit at 200K (10.24/67.8ms); the 3090 report does not publish actual occupied context or round timings. Served seven-proposal profile measured 1.97 emitted visible prose tokens per 47.6ms round, meaning both round cost and speculative acceptance need work to reach 150 from the actual 200K context. Profile restored and quality rule reaffirmed by the user.

## Glimmer Turbo port to gfx1100 (2026-12-19)

The new [LocalLLM report](https://www.reddit.com/r/LocalLLM/comments/1yolme9/muse_glimmer_15_30b_at_235_toks_on_a_single_rtx/) publishes its [source and public benchmark](https://github.com/NevermindNilas/glimmer-turbo/tree/3e5dfe8808c09177b22c5d15e392531f2af3c576). The RTX 3090 result is 235 t/s on a private coding replay at 7–37K occupied context, with top-k 20 and a LoRA. Public temperature-1 results are 192 overall, 133 prose, 176 code, 253 edit and 1710 prefill with q8_0 KV. The longest tested occupied context was 46K. The user asked to port the changes and approved completing the port and tests beyond the earlier weekly usage limit.

`engines/llama.cpp/muse-turbo/build.sh` checks the upstream archive and patch hashes and rebuilds the HIP port. The target and matched DFlash2 are Meta's original INT4 Q4_K weights. F16 KV and the native target sampler stay in use. The loader checks uniform blocks and converts them to a 133-byte per 256-weight layout, with contiguous K16 strips on AMD. The wide prefill kernel reconstructs Q4_K bytes and delegates to the normal HIP matmul. The verification kernel supports FP32 accumulation with 16-bit integer activations or FP16 activations (`GGML_CUDA_U4_BITS=fp16`). The port also includes BF16 draft projections, fused draft attention and selector, GPU top-k, F16 QKV/norm fusions and the tree sampler. An RDNA3 scheduling fence reduces the global 8×16 F16 attention kernel from 249 to 207 VGPRs with zero scratch. K32 fused selector uses four predecessor rows per workgroup and 20 KiB LDS at rank256.

The compact-weight GPU gate checks four bitwise Q4_K round trips and 11 matrix cases across the full range of min codes. All pass, with normalized RMS near 1e-7 against the same quantized activation calculation. FP16 activation matrix tests pass, with about 0.0002 relative RMS against the raw F32 reference. A width-32 4096×6656 matrix takes 0.072 ms vs 0.089 for the integer variant. The multi-tile reuse trial was slower and removed. BF16/draft F16 attention geometry gates pass all four cases. Expanded rank64/rank256 selector ordering passes all eight random/tie cases, worst absolute score difference 7.2e-7. F16 fused QKV, norm and GPU top-k tests pass. The CPU tree test commits 840 tokens over 200 rounds with zero top-token differences at 1,636 logit positions (worst NMSE 5.7e-14). Rank0/rank1 tree sampling each pass 20,000 trials, zero outside target support, z=.32/−.22. Deliberately broken proposal probabilities fail (z=17.21). K32 at temperature 1 passes 20,000 trials (z=−.24).

Direct public prompt comparison (one seed, 256 output tokens, cold long prompt 25,241 tokens):

| Configuration | Overall | Prose | Code | Edit | Explain code | JSON | Long prompt read |
|---|---:|---:|---:|---:|---:|---:|---:|
| r563 served control | 103 | 85 | 79 | 98 | 196 | 110 | 1079 |
| First turbo HIP pilot | 130 | 77 | 95 | 360 | 300 | 164 | 1020 |

The first pilot restores the existing F16 slots and gives 32K reasoning/code/edit 145/128/300 and visible prose55. At 200K it gives reasoning94, code118, edit162 and visible46. Cached recall3/3, all nine target top tokens agree with r563, mean lower-bound KL .000432. At 200K the stage profile measures about 5 ms drafting and 52 ms target verification plus feature injection. `kmirror` loads successfully but intercepts zero kernel packets on this ROCm runtime, so it gives no measurable gain. The narrower trees (8/16) and the unfit branch model do not improve the balance. The Q8 draft initially failed the BF16 selector assertion. It works with a generic selector fallback and runs slower overall.

200K restored slot, seed42, 256 output tokens (t/s):

| Setting | Reasoning | Code | Edit | Visible prose |
|---|---:|---:|---:|---:|
| First pilot, tree32 | 94 | 118 | 162 | 46 |
| Tree8 | 81 | 93 | 137 | 47 |
| Tree16 | 77 | 113 | 155 | 46 |
| F16 attention fence, original ranking | 96 | 121 | 166 | 47 |
| Residual ranking, K16 | 95 | 120 | 165 | 46 |
| K32, residual ranking | 99 | 75 | 218 | 50 |
| K32, FP16 activation | 106 | 94 | 261 | 53 |
| Q8 draft, K32 | 87 | 100 | 101 | 43 |
| FP16, K16, original ranking | 104 | 91 | 271 | 53 |
| FP16, K32, original ranking, fused selector | 107 | 111 | 253 | 50 |
| FP16, K32, growth .05,.05,.05 | 90 | 116 | 101 | 49 |
| FP16, K32, fixed 32 nodes | 74 | 73 | 232 | 39 |

Representative 384-token 200K reruns use four reasoning prompts and two visible prose seeds. FP16 K16 gives reasoning median76 (70–92), code102, edit275 and visible mean51 (49/53). The fused K32 gives reasoning median79 (70–91), code93, edit281 and visible mean51 (55/46). Retain trained K16 and the original adaptive growth thresholds for the balanced serving configuration. The 150 visible-prose target remains open. A separate draft refinement experiment is outlined in `tmp/scratch/muse-glimmer15/glimmer-turbo/refinement-plan.md`. It could condition the next draft block on a deterministic predicted prefix, with exact target rejection still in use. Raw benchmarks and source experiments are in `tmp/scratch/muse-glimmer15/glimmer-turbo/` and `resume-results.jsonl`.

The same 25,241-token cold prompt at ub2048/ub4096 reads 1019/998 t/s and uses 21.6/23.6 GiB of device VRAM during the decode. Keep ub2048. The larger batch loses speed and leaves little free VRAM. The new attention kernel improves the deep-tail warm-read rate modestly. Dense prefill remains a speed limit.

Final clean rebuild, FP16 verification, original branch ranking and trained K16. The full cold 204,747-token prompt reads 728 t/s. The four 512-token reasoning prompts measure 83.5/72.2/76.2/58.7 t/s (median74.2), two visible prose seeds 48.1/50.8 (mean49.5), code81.8, edit127.0. The edit speed varies with the generated sequence, with a 275 t/s saved-context run earlier. The same final cold suite on the prior r563 profile measured read759, reasoning median56.9, visible41.2, code72.6 and edit143.4. All three long-context recall keys are correct, all nine top tokens match and mean lower-bound KL is .000379 (max .001583). The rebuilt numerical gates execute successfully. Full-precision F16 global/local/draft KV confirmed in the load log.

The final three-seed public benchmark (up to 700 tokens per answer) reaches 122 t/s pooled, median answer131, code106, edit166, explain156, math179, JSON131, shell102, prose77, advice82 and the 25K coding prompt253. Its cold prompt read is1015. The same tool-call test returns `get_temperature` with the requested city. The final live candidate uses trained K16, FP16 verification, original tree ranking, adaptive thresholds .01/.5/.8, ub2048, original INT4 target and draft and full F16 cache. The source and gate binaries were rebuilt cleanly at the final fingerprint. The r563 profile is kept as `muse-glimmer15-r563` (same endpoint, stop the active profile before switching).

The final profile responds at the existing port6868 endpoint, reports 262,144 context and one slot, and returns a normal API completion. The embedding endpoint remains healthy. Repository checks: 182/182 tests pass, lint and pyright pass. The format check still reports the two pre-existing Loom files (`engines/loom/tools/attn/attn.py`, `engines/loom/tools/dense/dense_edit.py`). The generated patch applies cleanly in the verified rebuild, and the actual patched source passes `git diff --no-index --check`.

## Concurrent dual-GPU prefill (2026-12-19)

The previous 204,747-token read took 281.17 s. Its 8,192-token segments fell from 1,042 to 566 t/s. A linear fit to time per token gives 0.903 ms plus 4.49 ns per occupied position. This estimates 185 s of depth-independent work and 94 s of growing attention work. Eliminating the growing part alone would give about 1.5×. [LocalLLaMA's same-card control](https://www.reddit.com/r/LocalLLaMA/comments/1yonl2v/) measured 921 t/s at 24.7K and 773 at 95.8K. [SculptAttention](https://github.com/fsn007fsn007/sculptattention-executorch) reported 1.93× at 260K on an RTX 4090 but missed a retrieval case at 512K. Keep full attention.

The new `prefill.patch` adds an opt-in wide compact W4A16 matrix kernel, wide F16 attention, draft-window-aware prefill and a prefill-only ROCm/CUDA model replica. The 4070 computes the first 28 layers and the XTX the remaining 24. The next chunk starts on CUDA while HIP handles the preceding chunk. The scheduler stages the activation transfer in two destination-pinned host buffers. The 6,423 MiB of XTX weights and corresponding KV storage are shared with the serving model. At handoff the other GPU's KV and cell metadata are copied to the serving cache. The target reads the final 8,192 tokens and seeds the draft window. Cold single-slot text completions use this path. Cached continuations, multimodal prompts and adapter requests use the normal engine path. The final `build.sh prefill` recipe releases the separate prefill model and compute arenas after handoff.

Matrix gate with the complete trained Q4_U layout and FP16 operands uses a double-precision CPU reference. The 64×128 tile reaches 77.6 TFLOPS for gate/up and 70.9 for down at M=2048 prompt rows. Chunked FP32 accumulation reduces long-projection relative error from 5.56e-5 to 2.28e-6. All 20 tile/shape cases pass the original gate. Full attention's six mask and split-K cases pass, with relative RMS around 0.00023. The 8-query/64-key tile reaches 50 TFLOPS at 196,608 occupied positions. The draft-window arithmetic gate covers 2,000 randomized cold schedules and 11,940 checkpoints. Server-side reuse checks inspect the actual draft KV positions before using incomplete history.

| Combined configuration | Cold tokens | Prefill t/s |
|---|---:|---:|
| Previous Glimmer Turbo HIP | 204,747 | 728 |
| 43% CUDA, ub2048, serial fallback | 32,609 | 1,439 |
| 43% CUDA, ub1024, two pipeline copies | 204,747 | 1,259 |
| 52% CUDA, ub1536, two pipeline copies | 204,747 | 1,510 |
| 52% CUDA, ub1536, retained prefill replica | 32,609 | 1,780 |

Four pipeline copies exceeded CUDA memory (4,972 MiB compute allocation). With two copies and ub1536, each prefill GPU reserves 2,091 MiB of compute space and transfers 39 MiB per physical batch across the boundary. The true concurrent run logs both staging slots and enabled pipeline parallelism. The balanced 200K run reads in 135.55 s, 2.07× the previous rate, including the replica load and KV handoff. Its 196,555-token dual-GPU prefix reads at 1,623 t/s. The retained-replica 32K run reads that prefix at 2,317 t/s. During the balanced experiment the XTX used 23.60 GiB and the 4070 about 10.86 GiB. The final recipe frees replica memory after prefill.

Balanced 200K quality gate matches all nine top tokens against the prior Glimmer Turbo run. Mean lower-bound KL .000355, max .001173. Recall 3/3 and the Delhi tool call pass. Temperature-1 output reasoning 75.7/66.0/76.2/66.4 (median71.0), visible prose 51.0/49.0 (mean50.0), code73.4 and edit102.7. The additional reasoning/code/edit runs use 384 tokens rather than the previous 512. The 32K reasoning pilot gives 137.6 t/s over 128 generated tokens. No target KV or weight precision reduction. Raw logs `tmp/scratch/muse-glimmer15/glimmer-turbo/{prefill-matrix-chunk.log,prefill-attention-gates.log,combined-validation.log,combined-quality.log,balanced-validation.log,combined-server-balanced.log}`. The 150 t/s visible prose target remains open.

The rebuilt release-after-handoff path reads the same 204,747-token prompt at 1,508 t/s in 135.76 s. After prefill, the 4070 has only 384 MiB used and the XTX uses 21.51 GiB. Its nine logits and three retrieval keys match the balanced experiment. Matched 512-token runs give reasoning 76.1/69.5/65.8/62.6, code78.4, edit91.3 and visible prose 51.2/49.4 (the second reached EOS at 461 tokens). Individual sampled outputs and draft acceptance vary with rounding. The pinned source built both GPU modules and the server from scratch. A standalone gate needed its own error handler, and the CPU tree tests needed dynamic backend loading. The recipe reused objects only after comparing the entire patched source tree against a new extraction. The SIMD-enabled CPU backend restores SSE4.2, AVX2, AVX-VNNI, FMA, F16C and BMI2 on the i5-13600K. Its tree gate matches all 1,646 top tokens and the 20,000-trial tree sampler reports z = −.22, zero samples outside the target support. Logs `repro-prefill-{build,resume,tests,native-cpu}.log`, `rebuilt-gpu-validation.log`, `native-cpu-validation.log`.

The final live profile with native CPU SIMD completes 204,747 cold tokens in 135.64 s (1,509.5 t/s), reasoning 75.8 t/s, visible prose 49.7/49.3 and recall 3/3. Fixed-position logit comparison again gives 9/9 top tokens and KL .000355. It reports 262,144 context at the existing endpoint. The 4070 returns to 384 MiB in use and 0% utilization after prefill, with the serving XTX model at 21.3 GiB. `muse-glimmer15-turbo` is the prior single-GPU rollback. All 182 repository tests pass, along with the 40 focused profile/CLI tests after switching the profile. Lint and pyright pass, and ruff format reports the same two existing Loom files. The final active-endpoint measurements are in `live-prefill-validation.log`.

## Faster narrow verification, mixed FFN and compact prefill (2026-12-20)

Additional reports from [LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1yotf7i/) and [LocalLLM](https://www.reddit.com/r/LocalLLM/comments/1yolme9/) quote 200–300 and 235 t/s on one 3090. The [new Strata branch](https://github.com/alesha-pro/Strata/tree/muse-glimmer15-sm86) uses a captured fixed-width round and native packed INT4 kernels. Its [published 236–300 t/s results](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) are greedy, with a maximum 9,216-token benchmark prompt. Its runner uses serial target decoding for positive temperature. The target verifier timing is a useful comparison. We use the native official INT4 target and exact temperature-1 sampling at actual 200K context.

`build.sh next` adds the independently tested changes to the pinned dual-GPU source. The narrow FP16 verifier replaces the previous tile choices at widths up to 32. All 60 numerical/shape gates pass (relative RMS below 6e-6 against FP16 operands). Fused gate/up M19968/K6656/N12 moves .496→.262 ms (1.89×), N24 .414→.299 ms, down at N12 .164→.124 ms. The wide fused gate/up + SwiGLU kernel reaches 81.3 vs 74.05 TFLOPS at 1536 rows. All eight gates pass. CUDA unpack + cuBLAS was twice as slow as its existing packed wide kernel, so the packed path remains. CUDA narrow verification uses the existing 16-bit integer mode under the FP16 setting, with closer raw-F32 agreement. Wide CUDA retains the original mode.

The mixed FFN experiment splits gate/up by intermediate neurons and down by the matching input columns, directly from the original Q4_K bytes. Both GPUs launch separate branches and only sum their FP32 outputs after down projection. The CPU shard reconstruction is bitwise exact. The mixed GPU gate passes for widths 1/8/16/32 (relative RMS .000137–.000199); fast single GPU .532/.498/.363/.464 ms versus mixed .411/.458/.463/.691 ms. The PCIe handoff offsets the gain at the wider verification widths. The cold prefill replica places both shards of each layer on its assigned GPU. The combined graph remains opt-in through `MUSE_FFN_SPLIT`.

The two-pass DFlash2 experiment conditions on a deterministic predicted prefix. It rolls back the temporary draft cache, uses the refined lattice only on matching branches and passes the actual proposal probabilities to the same target rejection sampler. The refined routing gate and 20,000 statistical trials pass (z=.43, zero outside support). The HIP scorer gate passes K16/K32 refined rows. Confidence-gated refinement and independent proposal temperature are optional. Scaled .75 proposals pass 10,000 statistical trials (z=-2.06, zero outside support). An unconditioned two-pass, mixed-FFN, compact-mask configuration gives fresh 204,747-token read1,267, reasoning67.4, code101.2, edit245.2 over 256 tokens, visible44.2. The low prose acceptance and wider mixed-FFN cost outweigh the narrow matrix gains.

Matched saved 200K slot, temperature 1, 256 output tokens, two seeds:

| Candidate | Visible prose t/s, seed42 / 43 |
|---|---:|
| Fast verifier and original draft | 50.5 / 56.1 |
| Confidence-gated two-pass | 49.2 / 50.5 |
| Gated two-pass, proposal temperature .75 | 44.5 / 46.0 |
| Original draft, proposal temperature .75 | 48.3 / 47.6 |

The compact masks use actual physical cell and query positions, so they account for cache holes and nonmonotone cell order. Seven HIP/CUDA mask and split-K gates pass (relative RMS ~.00023). The custom CUDA kernel is slower than the existing MMA kernel. CUDA therefore expands a temporary device-local F16 mask and uses the existing faster attention path. The full CUDA attention gate gives 64.6 TFLOPS at 196K, the AMD graph gate 25.3. These and the packed-matrix rates calibrate the layer boundary from prompt depth and free memory. The corrected serving SWA ring reserves 5,120 cells to allow the borrowed replica to use 3,072-token physical batches. At 200K the selected split has 28 CUDA layers, 24 XTX, two copies and 1,124 MiB compute buffers per GPU versus 2,091 MiB previously at 1536. The 32K request uses 29 CUDA layers and reads at 1,576 t/s including replica setup and handoff, reasoning144.6 over128 tokens.

Fresh 204,750 tokens read at 1,657.9 t/s in 123.50 s (1789.2 t/s for the 196,558-token pipeline prefix). All nine top logits match the previous engine at a mean lower-bound KL .000367 and max .001197. Both GPU prefill allocations fit (sample 22.67 GiB XTX and 11,172 MiB CUDA) with full F16 target/draft KV. The build recipe reproduced the exact patched source and rebuilt the runtime and gates. Raw logs are under `tmp/scratch/muse-glimmer15/next-round/` and `glimmer-turbo/linear-next/`.

Final 512-token generation suite on the selected engine reads the original 204,747-token cold prompt at 1,646.4 t/s (124.36 s). Reasoning is 91.8 and 71.7 on two prompts, code workload 86.8 and edit workload 294.9. The responses in these xhigh workload tests are reasoning tokens. The longer visible-prose continuations give 42.8 and 50.3 (384 and 477 emitted tokens). A matched saved-slot control on the old build gives 47.8 and 49.3 (391 and 512 tokens). Prose remains around50 t/s, and individual sampled paths vary. The new profile improves cold prompt throughput and the narrow verifier without improving longer visible prose reliably. The actual 204,751-token cold retrieval prompt reads at 1650.2 and returns all three keys. The phase profile is 51.2 ms/round, with 46.2 ms target verification and feature injection plus 4.5 ms draft. The sampled verifier takes only 13 µs of host work.

The reproducible next build reran all narrow, wide, compact attention, lattice and mixed-GPU gates successfully. Serving on the existing port6868 uses the new fast kernels, original proposal distribution, full F16 KV, one slot and 24 GiB prompt cache. The old dual-GPU configuration is `muse-glimmer15-prefill`. Live health, model alias and 262144 context passed, with the 4070 idle after a short completion. All 184 repository tests, lint and pyright passed. Format check still reports the two existing Loom files. The 150 visible-prose goal is open.


## Pyroclast 0.5.4 on Linux (2026-12-23)

[Pyroclast](https://github.com/AlienTekOrigin/Pyroclast/tree/9262b1c0422c02672e3ec1ed5ebf91ebf7d34bc3) now runs the official Glimmer INT4 target and DFlash2 drafter. The author reports 180 code, 197 reasoning and 157 prose t/s (median of five short BetterBench requests per task at T=.7/top-k20, Windows 11, XTX and 9950X3D). Our Linux trial builds the same commit using Rust 1.99.1, `PYROCLAST_CHIPS=gfx1100`, ROCm 10.2 and `cargo +1.99.1 build --locked --release`. The source archive and launcher are in `tmp/pyroclast-muse/` (`source.tar.gz` SHA-256 `9e3beb3dfc829a86988f493f7a471358bdf98515c76ee2b64db723fd81dcbd67`). `run.sh serve --port 6878 --tailscale off` uses the existing weights with `--ctx 262144 --kv f16 --park 8 --eyes off`. The model loads in 12 s, with 19.53 GiB allocated and 1,024-token prompt chunks. `run.sh same --at 128 --n 64` matches every sampled token with and without drafting at temperatures 0, .7 and 1.

The same high-effort chat requests used in the December 22 Citri comparison run at temperature 1, top-p .95, top-k64, min-p0 and seed42. The 512-token code and prose workload samples spent their entire output budget reasoning. Visible continuation measurements start from the assistant's user-recipient header. Short visible results use two seeds on both engines, with the Glimmer Turbo control freshly run on the same host. The 200K visible control is the earlier xhigh run.

| Workload | Glimmer Turbo | Pyroclast |
|---|---:|---:|
| Short prose reasoning | 149 | 100 |
| Short code reasoning | 131 | 162 |
| Short visible prose, two seeds | 114 / 75 | 86 / 92 |
| Short visible code, two seeds | 223 / 231 | 262 / 245 |
| 32K prefill | 1,593 | 1,270 |
| 32K prose / code reasoning | 98 / 113 | 95 / 128 |
| Cold 204,747 tokens prefill | 1,650 | 683 |
| 200K prose / code reasoning | 73 / 82 | 51 / 58 |
| 200K visible prose, two seeds | 43 / 50 | 33 / 36 |
| 200K recall | 3/3 | 3/3 |

Pyroclast's tool call and result pass (291/273 t/s for 74/27 generated tokens). It preserves the 200K prompt across changes to the final question and reads only 33–36 new tokens. The cold 200K read takes 300 s versus 124 s on the dual-GPU engine. The matched chat suite takes 374 s versus 185 s, excluding the new visible runs, because most time goes into prompt reading. Short visible code gains about 12%; long-context output and prefill lose. Use the existing Glimmer profile for general coding and long contexts. The trial has no permanent profile and the original Nano Pyroclast build stays pinned. Raw results and logs are in `tmp/pyroclast-muse/`; the December 22 control is `~/Documents/projects/forseti/.tmp/citri/baseline-results.jsonl`.

Repository checks: 181 tests passed in the sandbox; all 11 service/process tests that failed there passed when rerun on the host. Lint and pyright passed. Format still flags the two existing Loom files.

## Shared chats and verification trials (2026-12-25)

The [shared chat patch](https://github.com/NevermindNilas/glimmer-turbo/pull/5)
at `bbd3cb71` fixes an expensive case for agents. With one slot, the old server
could overwrite a conversation if another one shared more than half of its prefix.
The replacement keeps separate conversations and ranks saved states by how many
tokens their checkpoints can actually restore. It uses the existing 24 GiB RAM budget.

Tested the original and patched server on the same machine, official INT4 target
and DFlash2, F16 KV, one 262,144-token slot, temperature 1, top-p .95, top-k 64,
seed 42. These are fixed replays of three chats over nine sequential turns.
Times include reading, generating and switching. Each row is one run per build.

| Replay | Original | Shared cache | Speedup |
|---|---:|---:|---:|
| 12K shared, about 1.7K unique, 64 tokens generated per request | 25.90 s | 18.37 s | 1.41× |
| 9K shared, about 6K unique, short workspace answers | 105.08 s | 36.52 s | 2.88× |

The second replay read 130,905 versus 43,704 tokens. First visits still took
about 35 seconds combined. Returning visits read 15–22 tokens each. All nine
answers matched across engines. Both returned the right workspace nine times
and the bare name five times. `experiments/glimmer/chats.py` uses the rendered
visible recipient because an empty assistant prefix in the chat API sometimes
produced a parser error or no timings. The first replay measures the first
64 generated tokens including reasoning. Neither replay measures completed coding tasks.

Two verifier kernels split the attention cache across more workgroups on the XTX.
At 204,800 positions with 16 query rows, the original took 1.37 ms per layer
versus 1.56 and 1.59 ms. Both failed the 0.002 relative RMS comparison against
the original. Sampled FP64 references gave the new paths lower error
(0.00013 versus 0.00529), so the difference alone does not imply worse quality.
Keep the faster original. See `tmp/g25/oracle.log` for all 24 measurements.

### Source lookup and adaptive trees

On a 324-token C++ header, seeds 42–44, the original DFlash2 tree already
recognized repeated text. The new prompt-only path skips the draft pass after
16 matching generated tokens. It proposes fixed children from the request,
excluding tokens generated since the request began or resumed. The target samples independently and
stops following the span at the first mismatch. The maximum tree size stays 32.
The initial implementation also searched generated text. It slowed one fresh
code run, so the profile uses the prompt-only variant.

| Median visible tokens/s | Cache only | Cache and prompt lookup |
|---|---:|---:|
| Copy the header | 521 | 712 |
| Rename one type | 496 | 643 |

All six outputs per build matched the intended text after stripping outer
whitespace. Combined request time fell from 5.07 to 4.16 s. The two fresh
short code runs stayed at 201 and 229 t/s. These are continuations addressed
to the user. The model still reasons normally on the chat API.

From the same saved 200K state, two seeds each of reasoning prose, reasoning
code and visible prose took 46.52 s with the cache alone and 46.54 s with
prompt lookup. Code fell from 83/99 to 74/83 t/s while reasoning prose rose
from 82/71 to 82/92. Visible prose stayed at 51/50. Different valid proposals
change the sampled text. Two seeds do not establish a general decode gain.
All three recall keys, a tool call and its follow-up passed on both builds.
One restored branch processed 2,066 tokens before generation. Do not assume
that every branch can restore at the last common token.

An experimental fourth tree growth threshold of 0.1 at 128K with unrestricted
lookup reduced verification rounds from about 50 to 45–48 ms. Fewer tokens
per round erased the gain. The same six requests took 51.33 s. Keep the
original thresholds. CPU sampling checks passed 20,000 tree trials and 5,000
forced-copy trials. Prompt bounds passed 4,400 sanitizer cases. Logs and
unadopted patches are in `tmp/g25/`, with the CPU harness in `tmp/edits25/`.

### Streaming client check

On the rebuilt binary, changing only `GLIMMER_CHAT_CACHE` from 0 to 1 cut the
same nine turns from 143.17 to 74.64 s (1.92×) on `/v1/chat/completions`.
High reasoning, temperature 1, fixed histories, 512 output tokens per turn.
Both runs completed three answers and spent the full allowance reasoning
on the other six. This compares a fixed generation budget. The first three
requests took 47 s either way. The six return visits fell from 96.13 to
27.57 s, with 87,307 versus 128 prompt tokens processed.

The installed profile replayed the same chats on loopback without a client
output limit in 100.61 s. All nine replies matched the requested name exactly.
Only the patched build ran without a limit, so there is no paired speedup
for completed answers. See `tmp/g25/{api0-api.log,api1-api.log,final-chat.log}`.

## Glimmer cold prefill on the XTX and 4070 (2026-12-25)

The control is `3c23561` with shared chats and prompt lookup. The model is the
official INT4 target and DFlash2, 262,144 context, F16 KV throughout. Both builds
use the same activation formats and temperature 1, top-p .95, top-k 64, seed 42.
The server runs on loopback port 6878. No other model used the GPUs.

`experiments/glimmer/prefill.py` sends prefixes of the same rendered code dump.
The first four rows time one fresh read each. Each follow-up reused the entire
prefix and processed one new token. The last row uses the full prompt with
probability reporting enabled. Rates include setup, handoff and the last
single-GPU batch. Each cold request reported zero cached tokens.

| Input tokens | Control t/s | New t/s | Control seconds | New seconds |
|---:|---:|---:|---:|---:|
| 16,384 | 1,190 | 1,526 | 13.76 | 10.74 |
| 32,768 | 1,586 | 1,901 | 20.67 | 17.24 |
| 65,536 | 1,797 | 2,085 | 36.48 | 31.43 |
| 98,304 | 1,781 | 2,080 | 55.19 | 47.26 |
| 204,750 | 1,651 | 1,835 | 123.99 | 111.57 |

### Where time went

- The control fed the last 8,192 tokens through the XTX alone. Keeping 2,048
  draft positions before the earlier terminal checkpoint needs 4,100 tokens.
  This alone took 32,612 tokens from 1,581 to 1,750 t/s and 204,750 from
  1,651 to 1,695. The target still reads every token.
- [AMD's matrix layout](https://gpuopen.com/learn/wmma_on_rdna3/) and the
  [FlashInfer discussion of V transposition](https://rocm.blogs.amd.com/artificial-intelligence/flashinfer-release3/README.html)
  suggested moving the transpose out of the repeated query loop. Repacking
  F16 V once per call let the XTX load 16 bytes at a time. Scratch space is
  128 MiB at 262,144 positions. The 1,536-query, 196,608-key test rose from
  47 to 64–67 TFLOP/s. Reversing the matrix operands to reduce lane exchanges
  gave 42–44. Detecting unmasked tiles alone gave 46–49. The repack plus
  shorter tail reached 1,803 t/s at 204,750 with the same nine top tokens.
- The profiler measured 8.45 s on CUDA and 8.33 s on HIP in matrix multiplies
  for a 28,512-token prefix. Attention took another 1.52 and 1.27 s respectively.
  These are device times from an instrumented run. Normally the devices overlap.
  A CUDA matrix sweep matched every output element across 70 runs. The existing
  fused gate/up tile won at 107 TFLOP/s. Wider tiles helped some projections
  and hurt the down projection. Keep the current matrices.
- On the 4070, grouping 1, 2, 4 or 8 query heads per block at 196,608 keys gave
  28, 69, 66 and 65 TFLOP/s. Use two for compact prefill. Reuse conversion
  storage and copy only through the highest used KV cell. Capping CUDA at 28
  layers and using 2,048-token batches avoids assigning 30–31 layers to CUDA
  at intermediate lengths. With only the copy changes added to the XTX and tail
  changes, the old split and 3,072 batch gave 1,976 and 1,932 at 64K and 96K.

The faster 200K prefix ran at 1,899 t/s. Even with zero setup, handoff and
draft preparation cost, the matrix multiplies and full attention dominate.
For a scale estimate, the 52 blocks need about 50.3 billion projection
operations per token, counting each multiply and add separately.
At 204,750 tokens, 13 global and 39 sliding attention layers add about
23.1 billion per token on average. The formulas are
`2 × 52 × 6656 × (3 × 19968 + 3 × 4096 + 512)` for projections and
`4 × 32 × 128 × (13 × mean global length + 39 × mean local length)` for
attention. Doubling the control would require roughly 242 trillion equivalent
operations per second before softmax and transfers. This estimate covers the work
in this implementation. Other algorithms may have different costs.

### Verification

The recipe compared a new pinned extraction with the build tree before reusing
objects. The rebuilt binary repeated 65,536 and 98,304 at 2,133 and 2,110 t/s.
The first candidate series overlapped CPU compilation. The repeats ran after
compilation. All 13 HIP and CUDA attention checks passed. The HIP checks include
reordered and missing cache positions and split reductions.

At 32,612 tokens the rebuilt engine read 1,931 t/s versus 1,578 and agreed on
65/65 top tokens. Mean lower-bound KL was 0.00000173. The 204,750-token
comparison agreed on 9/9 with mean 0.0000256 and maximum 0.0000997. We compare
the shared top probabilities and pool the remaining mass. This checks rounding
at those positions only. Rewinding 128 and 2,000 tokens in a 32K request
processed 3 and 56 tokens respectively, including three new tokens in each.

The rebuilt server read 204,751 fresh tokens at 1,850 t/s and retrieved all
three keys. The Delhi tool call and follow-up passed. No full coding evaluation
was run. Logs under `tmp/pp25/` include `base-curve.log`, `base.log`, `pair.log`,
`final.log`, `micro.log`, `prof.server`, `tiles.log`, `attn.log` and
`gates-final.log`. The previous binary is in `tmp/pp25/prior/`.

## Short chat prefixes (2026-12-26)

A shared 145-token chat header kept the 4070 idle. The dual-GPU reader
required an empty slot. The original `short-prefix.patch` replayed a matching prefix
of at most one microbatch when the prompt qualifies for that reader.
Longer matches still use the existing checkpoints.

First streamed token in seconds, same chat prompts, high effort, temperature 1,
seed 42, official INT4 and F16 KV. A short warmup preceded the first request.
The baseline generated up to 512 tokens per sample and the verification run
up to 128. Only time to first token is compared.

| Input tokens | Before | After | New tokens read on follow-up |
|---:|---:|---:|---:|
| 65,049 | 55.67 | 30.52 | 23 |
| 204,760 | 222.04 | 110.61 | 23 |

Both runs recovered all three strings at 200K and passed a tool call and
follow-up. Local logs are in `tmp/trial26/{turbo,fixed}-results.jsonl`.

## Cached extensions and verifier timing (2026-12-31)

[Dual GPU trials](dual-gpu-dec31-research.md) cover the replacement `cached-prefill.patch`, the INT4 unpacker, the fixed-child experiment, cancellation and retrieval after a long extension.
