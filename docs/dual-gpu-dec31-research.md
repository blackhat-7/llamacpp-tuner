# Glimmer and Nano on the 7900 XTX and 4070, December 31

## What the second card can do

The 4070 negotiated PCIe 4.0 ×4. It also drives the desktop. The XTX has 24 GiB. The host has a Core i5-13600K and 96 GiB of DDR5-5200. The NVIDIA driver was 620.70.06. The engines use ROCm SDK 10.2 and the Glimmer helper uses CUDA 13.4. No power or clock changes.

**Glimmer.** The existing cold reader overlaps layers across both cards. During the 204,750-token read, one sample showed 96% XTX and 100% 4070 utilization, 22.3 GiB and 10.3 GiB in use. The 4070 held 28 layers. Using the [operation counts](muse-glimmer15-research.md#where-time-went) and earlier isolated projection and attention rates (81/67 TFLOP/s on AMD and 107/69 on NVIDIA), a perfectly balanced split with the same layer mix would read about 2,280 tokens/s before setup and transfers. This is a scale estimate for those kernels. Doubling 1,835 would require about 270 equivalent TFLOP/s.

Generation has a different limit. A synthetic 204,800-position global attention with 16 queries and two KV heads took 0.96 ms on the XTX. Splitting eight queries per card took 0.52 and 0.48 ms in isolation. Ideal overlap would save 5.7 ms across 13 global layers in a roughly 51 ms round. That ignores transfers and keeping both copies of KV current. With eight queries, the XTX already takes 0.52 ms. On this workload a second copy alone cannot halve generation time. The earlier [mixed FFN and draft trials](muse-glimmer15-research.md) lost time on prose.

**Nano.** The installed engine runs dense work and hot experts on the XTX and other experts on the CPU. In the December 26 synthetic 4,096-token profile, routed experts took 284 of 821 ms. Removing all that work would yield at most 1.53× in that breakdown. A 9 GiB helper holds 2,891 experts of 3,342,336 bytes each. The fraction of actual routes depends on the conversation. Even with all experts on the XTX, a two-row pass took 8.98 ms before drafting and the output head. At 1.8 emitted tokens per pass, doubling 160 tokens/s would need 5.63 ms for the entire pass. Increasing expert capacity alone cannot do that.

## Community results checked

| Source | What changes the comparison |
| --- | --- |
| [LocalLLM dual Glimmer](https://www.reddit.com/r/LocalLLM/comments/1yx7wli/) | The 2× comparison uses stock llama.cpp as its baseline. Both cards run CUDA, the cache is Q8, and the 250K test changes weight files. Our baseline already has Glimmer Turbo. |
| [LocalLLaMA Glimmer Forge](https://www.reddit.com/r/LocalLLaMA/comments/1ytwbnv/) and [Glimmer Turbo](https://github.com/NevermindNilas/glimmer-turbo) | The tree, target verification and prompt lookup matter. Compare fresh prose separately from copying, edits and pooled code. |
| [LocalLLM XTX](https://www.reddit.com/r/LocalLLM/comments/1yvkue5/) and [240 tokens/s](https://www.reddit.com/r/LocalLLM/comments/1ythlcn/) | Compressed caches or smaller weight files change precision. |
| [LocalLLaMA mixed Maya](https://www.reddit.com/r/LocalLLaMA/comments/1ywaz4k/) and [Maya implementation](https://github.com/mw00/project-maya/pull/1868) | Supports mixed vendors. The reported card pair, weight formats and CPU spill differ. Earlier local Maya trials already tested both directions. |
| [Pyroclast dual GPU](https://github.com/AlienTekOrigin/Pyroclast/pull/87) | Two HIP cards. The 4070 cannot run those kernels. |
| [Tephra on LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1yxllgb/) and [LocalLLM](https://www.reddit.com/r/LocalLLM/comments/1yv51qj/) | The author reports 185 prose on a 7950X3D. This engine requires AVX-512. |
| [NimbleChonk](https://www.reddit.com/r/LocalLLaMA/comments/1yworj6/) | NVIDIA build with a different dense representation. |

## Glimmer measurements

Use `engines/llama.cpp/muse-turbo/build.sh next` and the `muse-glimmer15` recipe. These tests used the private 48 GiB prompt cache, one 262,144-token slot, official INT4 target and DFlash2, F16 KV and temperature 1, top-p .95, top-k 64. The baseline is the installed build before this change. Each server got a 48-token warmup on port 6878. Logs are in `tmp/d31/{ref,try}.{log,server}` and `{ref,try}-results.jsonl`.

A single-slot Glimmer prompt with 32,768 cached tokens used to read the next 32,768 on the XTX alone. The new replica imports the existing cache, computes the new suffix on both GPUs and returns its KV rows. The XTX reads the last 4,100 tokens and generates the response. A short follow-up does not reload the replica.

| Input | Old | New |
| --- | ---: | ---: |
| First 32,768 tokens, cold | 18.05 s | 16.76 s |
| Another 32,768 with the first half cached | 29.58 s | 18.97 s |
| Another 13 with 65,536 cached | 120 ms | 101 ms |

These are one run each. The first cold control overlapped compilation. Exclude it from speedup claims. The extension improved from 1,108 to 1,728 fresh tokens/s. The measured dual-card portion reached 1,909 tokens/s before the final tail. Both follow-ups read exactly 13 tokens. With no cached prefix, the prior 204,750-token read took about 110 seconds. No change to the cold pipeline is claimed.

### Visible generation

Two seeds (42 and 43), one complete answer per prompt and seed. The native completion endpoint continued the assistant's visible answer after applying the high-effort template. This isolates visible prose, with no thinking or output cap. The tests asked about the printing press, an original lighthouse story, a C++ LRU cache and an exact header rename. Each deep prompt started with the same source dump. The candidate restored a saved control slot, so the batches feeding the last few tokens sometimes differed. All eight short answers matched byte for byte. Long prose and code varied. All four long edit answers across the two builds were exact.

| Tokens/s | Old, seeds 42 / 43 | New, seeds 42 / 43 |
| --- | ---: | ---: |
| Short essay | 80 / 70 | 87 / 76 |
| Short story | 74 / 69 | 81 / 76 |
| Short code | 228 / 232 | 249 / 252 |
| Short edit | 640 / 643 | 687 / 690 |
| 205K essay | 46 / 49 | 50 / 54 |
| 205K story | 49 / 48 | 50 / 56 |
| 205K code | 173 / 156 | 168 / 179 |
| 205K edit | 390 / 398 | 406 / 417 |

Pooled writing went from 73 to 79 tokens/s short and 48 to 52 at depth. The largest paired change in deep writing was 17%, the smallest 4%. The new unpacking uses one byte permutation per word, followed by one mask per half pair. The eight- and sixteen-column kernels also load more strips ahead or give a block two output tiles. In the isolated 16-column gate/up test, the old tile read about 590 GB/s and the selected one 694. The XTX's peak bandwidth alone would not predict end-to-end throughput. At 2.4 tokens per round even a 40 ms round would give only 60 tokens/s. Reaching 150 at that cost needs six tokens per round.

We also tried allocating one fixed child before drawing from the remaining draft probabilities at the first two tree levels. The target still verified the actual proposal. A 20,000-sample CPU distribution check passed. In a six-sample visible-only screen (256 tokens each, seeds 42–44) five of six rates fell. Part of the second run overlapped CPU compilation. That screen did not justify changing the production tree. See `tmp/d31/tree/` and `pa.log`, `pb.log`.

### Cache checks

The first token after appending 32,768 tokens had the same top choice as the old single-card extension, but the pooled top-64 KL divergence was 0.173. We reran the same input from empty on the original dual-card reader. The original single-card extension differed from that cold result by 0.066 at this position. The new extension differed by 0.000685. Across 34 checked positions (65,536 and 65,549–65,581), all top choices agreed with the original cold read. Mean pooled KL was 0.000206, maximum 0.00496. This compares the shared token IDs and pools remaining mass. It does not establish full-distribution identity or isolate the cause of the old discrepancy.

The extension uses the same GPU paths as a cold prompt. The CUDA backend uses three 4-bit activation planes for wide U4 prompt batches even when `GGML_CUDA_U4_BITS=fp16`. The HIP verifier uses normalized FP16 activations. Neither format changed. The method for an appended block can therefore differ from its previous all-HIP path. See `tmp/d31/{ref,try,cold,grow}*.json` and `compare` for the raw probabilities.

The pinned rebuild passed all 95 checks in `narrow-gate` and `u4-gate`. The [growing prompt test](../experiments/glimmer/README.md#cold-prefill) at 16,384 and 33,505 retained the complete prefix and both one-token follow-ups. Disconnecting during a 129K extension left the slot empty after 10 seconds. The next 512-token request read exactly 512. A tool call and its result passed. Restoring the saved long conversation and adding another document reused 202,697 tokens and read 23,377 in 23.66 seconds. It returned all three earlier keys and the new key, then did so again after a nine-token read. See `tmp/d31/{gates,qa}.log`. No full coding evaluation was run.

## Nano measurements

The original Pyroclast revision has an [upstream buffer overrun](https://github.com/AlienTekOrigin/Pyroclast/issues/86) for short follow-ups after about 163K positions. The control uses its [immediate successor](https://github.com/AlienTekOrigin/Pyroclast/commit/dc4991cfbc6f645064bba275b630e04661b15362) with the same local tuning. For 64 rows ending at position 208,566, the old layout can need 80.75 MiB with only 64 MiB available. The fix selects a split layout or a smaller row count. No unsafe GPU reproduction. The upstream buffer layout test passed.

### Newer Pyroclast trial

The alternative was [0.7.1](https://github.com/AlienTekOrigin/Pyroclast/tree/26b56d09318ab3937dcf25f951b3503c19a00c16) with [PR 167](https://github.com/AlienTekOrigin/Pyroclast/pull/167) and the local eight-wave prompt kernel. It stages smaller expert tiles, streams some Q8 weights and screens draft finalists with sign bits. The draft shares the target draw by actual token ID. Both builds retain full target scoring, the stock MXFP4 and Q8_0 weights, Q8_0 draft, F16 KV and 262,144 context. Both used one slot, 20 GiB parked, reserve 2, bar .42, memory 64 and 24 swaps. The candidate loaded 4,954 experts versus 4,922. In this toolchain the two affected expert kernels already had zero register spills before PR 167. [PR 184](https://github.com/AlienTekOrigin/Pyroclast/pull/184) was compiled as an option and stayed off.

One fresh process per build on 6879. Temperature 1, top-p 1, top-k 0, min-p .005, high effort, seed 42, no output or reasoning limit. The short essay, story and two reads preceded [the seven checks](../experiments/benchmarks/README.md) with `--long`. Two more writing requests reused the long document. Each writing rate counts all streamed tokens after the first, including reasoning. These are not comparable to Glimmer's visible-only rates.

| Test | Patched control | Newer trial |
| --- | ---: | ---: |
| Cold 13,126 tokens/s | 4,993 | 5,096 |
| Cold 56,556 tokens/s | 4,749 | 4,806 |
| Cold 208,566 tokens/s | 4,466 | 4,509 |
| Short essay / story tokens/s | 193 / 204 | 211 / 202 |
| 209K essay / story tokens/s | 204 / 224 | 219 / 209 |
| 209K essay / story first visible seconds | 9.22 / 35.88 | 9.75 / 26.26 |
| Agent checks | 7/7 in 78.32 s | 7/7 in 83.61 s |
| Longest stream gap on the checks | 154 ms | 291 ms |
| Peak AMD VRAM on the checks | 22.54 GiB | 22.55 GiB |

The seven tasks generated 5,476 versus 6,815 tokens. Holding task weights fixed gave a 4.9% generation gain. The long read gained 1%. The newer engine did not earn a switch. The newer trial's server startup and first short essay overlapped a separate CPU build. Use the later long reads for placement decisions. See `tmp/d31/nano/README.md`, `tmp/d31/{nbase,nfast}.{server,json,jsonl,log}`.

### Branch inside the last chunk

Adapted the final checkpoint idea in [PR 187](https://github.com/AlienTekOrigin/Pyroclast/pull/187) to the existing Nano graph. A 16K chunk already leaves intermediate recurrent states in a ring, one per 2,048 tokens. Save the last complete state at least 64 tokens before the end using the existing checkpoint pool. This leaves room for a short question to change. If the change comes earlier, normal checkpoint selection still applies. No KV is compressed and no position is predicted from an incomplete state.

Run [the branch test](../experiments/benchmarks/README.md#nano-document-branches) on a fresh server for each build with Python 3.13.18. One initial request and two changed questions per document, same settings and seed as above. The control had the indexer fix. Both builds loaded 4,922 experts. The second server initially saw VRAM being released by the previous process. Its actual resident count and chunk size matched at readiness.

| Prompt tokens | Cached before → after | Seconds to first token before | After |
| --- | ---: | ---: | ---: |
| 13,125 | 0 → 12,288 | 2.65 / 2.65 | 0.45 / 0.44 |
| 56,555 | 49,903 → 56,047 | 1.69 / 1.67 | 0.35 / 0.34 |
| 208,566 | 199,693 → 207,885 | 2.26 / 2.29 | 0.33 / 0.32 |

The six changed questions took 17.82 → 6.53 seconds including generation (2.73×). Their combined first-token waits fell from 13.21 to 2.23 seconds. At 208,566 the waits improved by up to 7.2×. Both 209K initial prompts already shared 751 tokens with a previous document and took 47.12 and 47.14 seconds to the first token. For the full nine requests, including all initial reads, time fell from 81.57 to 70.55 seconds. These are short factual answers. Savings depend on where the prompt changes. A checkpoint cannot accelerate writing new tokens.

All nine answers passed and matched the control text exactly. The earlier prototype mistakenly counted resident experts instead of chats and gave no cache improvement. The final test used the rebuilt binary with the chat count. `same --at 128,4096 --n 96 --swaps 0` matched all 576 tokens with and without drafting at temperatures 0, .7 and 1. The match check measures correctness only. Logs in `tmp/d31/{brancha,branchc}.{branch,server}` and `checkpoint.same`. Rollbacks for this host are `tmp/d31/prior-glimmer` and the fixed Nano control `tmp/d31/nano/control`.

## Open work

Test a stronger conditional drafter on ordinary writing. The verifier still spends most of each round reading the target weights and attending over long history. For Nano, measure acceptance and per-pass time of a different draft before investing in a second expert device. No matched 2× fresh prefill or prose generation result was found.
