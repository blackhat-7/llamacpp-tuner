# Qwen4-35B-A3B on this PC

Research of 2026-12-03 to 12-05. Model: `Qwen/Qwen4-35B-A3B` (released 2026-12-03), Unsloth's UD-Q6_K_XL GGUF.
Every speed is at temperature 1, top-p 0.95, top-k 20, thinking off, through the server (`experiments/qwen4/speed.py`;
raw rows in `$LCT_HOME/experiments/qwen4/results.jsonl`). Code = a C++ LRU cache, prose = 400 words (700 tokens
each); recall = three deploy keys hidden in a code dump. Strata swings ~5-10% between identical runs.

## Answer

- **`qwen4`** (stack `local-qwen4`): Strata v0.2.26 with our patches, the XTX plus the 4070 as expert helper, 4
  slots of 262,144 tokens, images on the CPU. One user (12-05 night): code 215-226, prose 142-145 t/s. On 12-04's engine
  (PR #7774, XTX alone): two users at once 80-85 / 60-63 each, three 58-63 / 48-53, four 44-53 / 38-46; 100K and
  200K prompts read at 1,570-1,870 t/s, recall 3/3, code 127 t/s at 100K (with 2 slots); while one chat reads 100K
  tokens, three others still write at 35-40 t/s each; ~10 GiB of RAM stays free.
- **`qwen4-1m`**: one slot of 1,048,576 tokens, the same short speed (code 165, prose 110). A 418K-token prompt
  (12-04): read in 4.2 min (1,644 t/s), recall 3/3, then 81 t/s. Its K/V takes 20 GiB of pinned RAM; ~17 GiB of the
  94 GiB stays free.
- **`qwen4-xtx`** (stack `local-qwen4-xtx`): `qwen4` without the 4070, for when a game needs it: code 130-149,
  prose 96-102.
- **`qwen4-vk`**: llama.cpp b12974 Vulkan on both GPUs, 64K, one slot: code 79-82, prose 71. The fallback.
- All lossless: the published weights (experts Q6_K, the rest Q8_0), bf16 hyper-connection reads, fp16 K/V, every
  draft checked by the full model. `qwen4` and `qwen4-1m` take 9.4 GiB of the 4070: stop them before a game.

## The model

`qwen4exp`: hidden 2048, 40 layers (30 Gated DeltaNet, 10 QSA sparse attention at layers 3, 7, ... 39), 256 experts
(top 8) plus a shared one, hyper-connections (4 branches), a per-layer n-gram (PLE) table, one MTP block (`blk.40`),
1M native context, the 248,320-token vocabulary of Qwen3.6/3.8. UD-Q6_K_XL: experts 24.6 GiB, the n-gram table
20.3 GiB (Q8_0, alone in shard 2), the rest ~5 GiB. Files and sha256: `engines/strata/README.md`, "Qwen4".

## Engines compared

| Engine | GPUs | Context | Code | Prose |
|---|---|---|---|---|
| **Strata v0.2.26 + 4070 helper, 4 slots** (adopted 12-05) | both | 256K | 139-170 | 107-110 |
| Strata PR #7774, 4 slots, 8-bit hyper-connections (12-04) | XTX | 256K | 134-149 | 87-102 |
| llama.cpp b12974 Vulkan, `-sm tensor -ts 12,28`, MTP 1 | both | 64K | 79-82 | 71 |
| llama.cpp, layer split `-ts 12,28`, MTP 1 / 2 / 3 | both | 128K | 78-83 / 66-80 / 72-77 | 64-66 / 50-54 / 49-50 |
| llama.cpp, layer split, no MTP | both | 128K | 63-65 | 63 |
| llama.cpp `-ncmoe 12`, MTP 1 | XTX | 64K | 63 | 53 |

Strata keeps the hottest experts in VRAM (12-05: 5,362 slots on the XTX and 3,917 on the 4070, 91% of the
10,240), runs the rest on the CPU from a pinned copy in RAM, streams K/V from pinned RAM (20,480 tokens a layer stay in VRAM), and drafts with the MTP block.
llama.cpp needs both cards to hold the file, and drafts poorly past one token at temperature 1.

## Strata tuning (XTX, 256K)

Draft window and confidence cutoff. `--spec-min-p` only stops drafting when the draft head is unsure, so it is
lossless. Adopted: 4 and 0.5, also Strata's own default.

| `--spec` | `--spec-min-p` | Code | Prose | Prose drafts accepted |
|---|---|---|---|---|
| 3 | 0 | 141-145 | 90-105 | 0.43-0.46 |
| 4 | 0.3 | 143-144 | 84-103 | 0.46-0.51 |
| **4** | **0.5** | 141-149 | 98-102 | 0.65-0.66 |
| 4 | 0.7 | 143-145 | 93-96 | 0.71-0.77 |
| 5 | 0.5 | 138-141 | 98-103 | 0.64-0.69 |

Slots: `--batch N --batch-mtp` (each slot drafts too). Each slot takes 0.84 GiB of VRAM from the expert cache and 5 GiB
of pinned RAM at 256K. Four slots, the user's choice for 3-4 agents, cost two users ~5-15% against two slots. Since 12-05 evening the
server runs two: four pinned 20 GiB, and with 6 chats in use too little RAM was left for saved chats, so dropped chats
were read again (~2 min per 100K).

| Slots | Expert cache | 1 user code / prose | 2 users, each | 4 users, each |
|---|---|---|---|---|
| 1 | 6,506 | 141-149 / 98-102 | - | - |
| 2 | 5,739 | 139-141 / 95-99 | 81-88 / 64-70 | - |
| **4** | 4,969 | 134-149 / 87-102 | 80-85 / 60-63 | 44-53 / 38-46 |

Three users on 4 slots: 58-63 / 48-53 each. On one GPU the slots write between a prompt's chunks, for
`STRATA_BATCH_DECODE_SHARE` times the chunk's time (scheduling only; the prompt's arithmetic is unchanged). Three
writers (700 code tokens each) beside one 100K reader:

| Setting | Each writer | Reader's first token | Recall |
|---|---|---|---|
| share 0.5 (default) | 18-19 t/s | 73 s | 3/3 |
| **share 1.0** (adopted) | 35-40 t/s | 68 s | 3/3 |
| share 2.0 | 31-37 t/s | 73 s | 3/3 |
| share 0.5 + `STRATA_PIPED_CONCURRENT=1` | 12 t/s | 82 s | 3/3 |

`STRATA_PIPED_CONCURRENT` is meant for layer splits over several GPUs; on one GPU it made the writers slower.

Context. The K/V lives in pinned RAM: 5 GiB per 262,144 tokens and per slot (the solo session counts as one).

| Profile | Context | Prompt | Read | Decode | Recall |
|---|---|---|---|---|---|
| `qwen4` | 262,144 | 100K | 1,572-1,866 t/s | 127 code | 3/3 |
| `qwen4` | 262,144 | 200K | 1,680 t/s | 106 | 3/3 |
| `qwen4-1m` | 1,048,576 | 418K | 1,644 t/s | 81 | 3/3 |

Images: the CPU reader `strata-vision` with `mmproj-F16.gguf`, up to 1,024 tokens a picture. Its CPU default of 300
shrank the 832x480 test photo and once read its "$999" tag as "$99"; at 1,024 the photo keeps its size (~400
tokens): 5.0 s for a new picture with a 30-token answer, 0.8-1.4 s once cached. `qwen4-vk`: 13.5 s (projector on the CPU).

## Two gfx1100 bugs in the PR, switched off in the configs

- **`STRATA_PF_GEMM`** (matrix-core prompt GEMM, on by default on gfx11): after a long prompt every output token is
  id 0. `STRATA_PF_GEMM=0` fixes it; prompt reads stay at ~1,600-1,900 t/s. A fix would make reads faster.
- **`STRATA_HIP_FAST_DEC`** (on by default on gfx11): no MTP draft is ever accepted (71 t/s). With it off, 0.79-0.86
  of the drafts are accepted on code.
- Found by halving the 35 gfx11 default switches until one changed the draft acceptance
  (`tmp/scratch/qwen4-strata/trace/bisect.sh`). Not reported upstream.
- 2026-12-05: v0.2.26 fixed `STRATA_HIP_FAST_DEC` (its `rdna_gr` kernel had Flash-Next's sizes built in), so it is
  back at its default. `STRATA_PF_GEMM` still gives token 0.

## Speed round 2 (2026-12-05): v0.2.26, all lossless

**A lossy default was on.** gfx11 turns on `STRATA_HC_Q8` by default: the hyper-connection weights read as 8-bit.
The 12-04 config ran with it. Off (`STRATA_HC_Q8=0` in both configs), the old engine gave code 130-133, prose 86-96.
(Corrected 2026-12-10: not lossy for Qwen4. The GGUF stores these weights as Q8_0, so `STRATA_HC_Q8=1` reads the
file's own values and the pack's BF16 copy is their rounding. On since 2026-12-10 with `STRATA_HC_Q8_FUSED=1`.)

| Server, 4 slots | Code | Prose |
|---|---|---|
| PR #7774, 8-bit hyper-connections (12-04 config) | 134-141 | 96-99 |
| PR #7774, lossless | 130-133 | 86-96 |
| v0.2.26, lossless | 140-144 | 99-100 |
| **+ draft head over 40,525 tokens** (`--mtp-draft-vocab terminal/data/draft_vocab_en.bin`) | 142-146 | 101-102 |
| + `STRATA_SPEC_COST=1` (window picked by measured cost; rejected) | 140-143 | 94-95 |

Server numbers swing ~5% run to run, so small changes are compared on a replayed text: generate mode with
`--spec-follow` emits a saved temperature-1 answer (700 tokens each) and accepts the drafts that match it, so every
run does the same work. Scripts: `tmp/scratch/qwen4-opt/{gen.sh,fol.sh}`, cache pinned at the server's size.

| Replayed text (generate mode) | Code | Prose |
|---|---|---|
| draft head over 40K tokens, cache 4,968 | 146.7 | 105.3 |
| **+ lean drafter files** (patch 0002), cache 5,387 | **151.4** | **111.7** |

**The lean drafter.** `mtp_qwen4_rt.py` copied the token table and the output head into the drafter's `dense.bin`,
and the engine uploads all of that file to VRAM, but reads both tables from the main model. Without them the
drafter takes 956 MiB instead of 1,987 and the 4-slot server's expert cache grows from 4,945 to 5,364 slots.

**Where a step goes** (code, cache 4,968, 2.75 tokens a step, 18.7 ms): the GPU's check of the window 11.4 ms, CPU
experts for cache misses 3.4 ms (~6.5% of the routed experts), MTP drafting 1.9 ms, host 0.3 ms. A window's cost
by its size (`STRATA_SPEC_T_CYCLE=1,...,8`, ms a step): 2 rows 15.6, 3 17.9, 4 19.6, 5 24.4, 6 23.8, 7 25.6, 8 29.5.
By estimate the GPU's part is ~3x what its memory reads need (~4 ms): each layer runs ~20 small kernels
(`STRATA_VERIFY_PROFILE=1` lists them; the hyper-connection ones alone take ~3 ms a step).

**DFlash2** (RadixArk's Qwen4 drafter) stays out: Strata's DFlash2 kernels are built for 32 heads / 8 K/V heads /
hidden 2560 and refuse Qwen4's 16 / 2 / 2048 (a kernel port), and its 8-row windows cost ~10 ms more a step than 4
rows, so it would need ~4.5 accepted tokens a step just to tie the MTP drafter.

## The 4070 as expert helper (2026-12-05)

Patch 0003 ports our v0.2.9 helper (`engines/strata/README.md`, patches 23-33) to v0.2.26: a CUDA plugin
(`STRATA_NV_HELPER`) holds 3,917 experts (9.4 GiB) on the 4070 that the CPU ran before. Activations and results
cross through pinned RAM; each layer's handoff costs ~50 µs, ~2 ms a step.

| | Code | Prose |
|---|---|---|
| Server, 4 slots, XTX alone (lean drafter) | 130-149 | 96-102 |
| **Server, + the 4070** | **139-170** | **107-110** |
| Generate mode, temperature 1: helper off / on | 150-151 / 164-167 | 98-99 / 115-119 |
| Replayed prose: off / on / on with `STRATA_DISJOINT_ADAPT=0` | | 97-101 / 107 / 103 |
| On + `STRATA_NV_PSUM=1` (one weighted sum a token; not used) | 161-165 | 107-108 |

`STRATA_DISJOINT_ADAPT=1` stops the XTX's adaptive cache from also taking experts the 4070 holds (+4% prose).

**Exactness.** Each run replays the helper-off greedy answer (`--spec-follow`, fixed placement `--adapt-every 0`)
and counts the positions, of 200, where its own top token differs (`--window-hashes`;
`tmp/scratch/qwen4-opt/nv/{batch-follow.sh,whcmp.py}`). With the helper: code 1, prose 12. Without it, fixed
placement: 0 and 15; 6,400 XTX slots instead: 0 and 14. So the helper moves tokens as much as moving experts from
the CPU to the XTX does (GPU vs CPU math). The prose flip at token 6 is a near tie (p 0.47 vs 0.35).

**Where a step goes now** (prose, `STRATA_SPEC_TRACE`): ~11 ms plus ~2.1 ms a window row (1 row 13.2 ms, 4 rows
19.3). About 5 ms of it is the launch cost of ~1,000 small kernels; ~2 ms is waiting on the 4070's handoffs. Prose
at 130 t/s needs ~15% less a step at the same acceptance: kernel fusion (days of work, maybe +5-10%) or a 4-bit
model (lossy). The ~200 t/s posts all use 4-bit or FP8 weights (Radiance's IQR-V4: KL 0.040 vs ~0.003 for Q6_K).

## Speed round 3 (2026-12-05 night): the launch path, all lossless

Goal (the user's): server prose above 150 t/s, no lossy settings. Reached 142-146 (`experiments/qwen4/speed.py`:
code 215-226, prose 142-145; before: 139-170 / 107-110). Patches 0004-0009, `qwen4/kmirror.cpp` and
`qwen4/selfacq.cpp` (`engines/strata/README.md`, "Qwen4"). Every step but `STRATA_NV_PSUM` leaves the window
hashes bitwise equal; psum changes only the summation order.

| Replayed prose (generate mode, 4-slot cache sizes) | t/s |
|---|---|
| live engine before (`3ab8db26dd8f`) | 117-118 |
| + cache hits in the device graph, upstream's launch merges | 129 |
| + kernel arguments in VRAM (`kmirror`) | 134 |
| + no command-processor cache flush per kernel (`selfacq` + `KMIRROR_NOACQ=1`) | 147-148 |
| + fewer launches in a layer's expert half; the 4070: one-pass input, its own expert layout, one sum a token | 151-155 |
| + the draft queue never on the verifier's pipe, pinned to the P-cores | 158-161 |

**Why launches cost so much here.** A verify window runs ~1,100 small kernels. Without large BAR, HIP leaves
kernel arguments in host RAM, so each kernel's first loads cross PCIe; and the command processor flushes the
caches before every kernel (+0.65 µs each). Raw HSA timings (`tmp/scratch/qwen4-deep/mb/aql`): 4.04 µs a kernel
before, 2.08 after both fixes. That floor is the command processor's own packet work: no barrier bit (2.43 µs) and
a narrower release scope (same) do not help. Only fewer packets (fused kernels) or two hardware queues on
different pipes can cut it further.

**The slow starts.** In ~1 start of 3 the MTP draft graph took 1.18 ms instead of 0.61 (-5%). The GPU's
scheduler puts hardware queues on 4 command-processor pipes by creation order (1st..8th: A B C A D B C A). Two
queues on one pipe that both feed kernel chains run each kernel at 23 µs instead of 3.5
(`tmp/scratch/qwen4-deep/mb/qprobe/pprobe.hip`). Patch 0009 times the draft and main queues together at start and
moves the draft queue if they share a pipe (moved in 3 of 6 starts; 6 of 6 then ran at full speed).

**Where a prose round goes now** (generate, 10.8 ms, 1.75 tokens): the XTX's window 6.3 ms, waiting on the 4070's
experts 2.6, drafting 1.05, the rest ~0.9. The server adds ~0.6 ms a round, partly because its prose sends ~30% of
routed experts to the 4070 (24% in generate mode).

**VRAM is not the lever.** `--batch 2` gives the XTX 820 more expert slots (6,130), yet server prose and code run at
the same 11.4 / 12.2 ms a round: the 4070's share falls only from 29% to 27%. Dropping the packed Q8 decode copy
(`STRATA_Q8_PACKED=0`, 518 more slots) is a wash too: the cache gains what the unpacked kernels lose. The 4070's
handoff costs ~63 µs a layer, and only ~22 µs of it is reading expert weights; the rest is launches, PCIe round
trips and the host thread between the two cards. Cutting that (the XTX driving the 4070 directly, one fused 4070
kernel) is the next big step, est. +5-10%.

**Rejected:** `STRATA_NV_EARLY` (generate +1%, server edits -16%); two-queue "lanes" (small kernels gain 2-3 µs,
big ones run 15-25% slower on half the GPU: ~0); pinning the server to the P-cores (no gain; generate mode +3%);
longer drafts (`--spec 5/6`, `--spec-min-p 0.3`: +9% tokens a round, but the 4070's work grows more: 158-159 vs 162).

## Speed round 4 (2026-12-08/09): FP4 claims, Basalt, a new draft layer

Goal (the user's): 2-3x, at least 400 t/s, after a LocalLLaMA post said Qwen4 was trained in FP4 and Basalt runs
NVFP4 at 500-700 t/s. Adopted: Qwen's retrained draft layer, lossless. Server, 6 runs each, temperature 1: code
median 227 -> 258 t/s (251-270), prose 152 -> 150 (flat).

**The weights are not FP4.** A 16-value block of the BF16 weights holds ~15.8 distinct magnitudes; FP4 has 8
(`tmp/scratch/fp4check/bin/fp4grid.py`, ranged reads of the Hub's safetensors). Only the KV cache was trained for
NVFP4. Community NVFP4 files measure KL ~0.03 against BF16; Basalt's own NVFP4 measures 0.072. So 4-bit weights
cost quality here, as for any model (the user rejected 4-bit on 2026-12-05).

**What 4-bit would buy** (measured, not adopted): IQ4_XS experts (`llama-quantize` with Unsloth's imatrix, every
other tensor bit-identical; 19.3 GiB, all on the XTX, no 4070). Replayed prose 161 -> 181 (+12%), code 227 -> 252;
with the new draft layer 187 / 264. Each extra checked row costs ~0.9 ms instead of ~1.6, so longer drafts pay.

| Replayed (generate mode, `run.sh`, 700 tokens) | prose t/s | code t/s |
|---|---|---|
| live: old draft layer, `--spec-min-p 0.5` | 159-161 | 227 |
| old draft layer, 0.6 | - | 213 |
| new draft layer, 0.5 / 0.6 / 0.7 | 160 / 168 / 165 | 237 / 237 / - |
| new draft layer, 0.5, `--spec 3` | 166 | - |
| 4-bit experts (0.5), old / new draft layer | 181 / 187 | 252 / 264 |

**The new draft layer.** Qwen retrained `blk.40` on 2026-12-07; Unsloth ships it alone as
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (the main weights did not change). It drafts longer runs that match. On prose
those longer windows cost more than they gain at cutoff 0.5; 0.6 stops the weak drafts. Drafting decides only how
many tokens a round checks, never which token is sampled.

**Where the time goes now.** A verify window is ~1,200-1,500 kernels of 41 kinds. At the 2.08 µs launch floor that
is 2.5-3 ms of the XTX's 6.3 ms. Bytes are not the limit: a window reads ~2.6-2.9 GB of dense weights plus experts,
~3 ms at the XTX's bandwidth. A persistent kernel that runs the window's op list with grid barriers would pay
0.6-0.67 µs a step instead (measured, `tmp/scratch/mk/gbar.hip`, 48-192 blocks). Est. +15-20% for barriers alone,
more with ops that overlap. 400 t/s prose is out of reach losslessly on this hardware; code near 400 needs the
persistent kernel and 4-bit.

**Basalt** (`tmp/scratch/basalt-src`, commit `4d6b7283`, read only): ~8 kernels a DeltaNet layer, one persistent
kernel for the middle of each layer, a hyper-connection queue kernel, a persistent kernel on the second GPU that
polls host rings with tagged rows (no launch per layer), the shared expert on a side branch, L2 prefetch of the
next layer, and an adaptive draft window. Its speed comes from NVFP4 on Blackwell plus those launch cuts; the
launch cuts apply here, the format does not.

## Speed round 5 (2026-12-09): toward 2x prose, lossless

Goal (the user's): prose at least 2x (server ~150 -> 300 t/s) with no noticeable quality loss, at temperature 1.
Adopted so far: patches 0010-0011 (`STRATA_ATTN_FUSE=63`) and `--ple-io ram` (engine `bd3cae5c19f6`). Server, 6 runs
each, temperature 1: code median 257 -> 266 t/s, prose 148 -> 152.

**4-bit fails the bar.** llama.cpp b12974 KL against our UD-Q6_K_XL (`tmp/scratch/q4kl`): Unsloth's UD-IQ4_XS on
mixed text KL 0.044 (same top token 92.6%, perplexity x1.015), on wikitext KL 0.069 (89.6%). Not "very close to Q6".

**Lossless levers on sampled prose** (`tmp/scratch/q4speed/run4s.sh`, real temperature-1 generations, seeds 2-5, mean):

| Lever | t/s | Note |
|---|---|---|
| base: exact-match acceptance, `--spec-min-p 0.6`, cold page cache | 153.6 | host 0.9 ms a round |
| `--ple-io ram` (n-gram table read into RAM at start) | 161.0 | +4.8%, host 0.05 ms |
| rejection sampling `STRATA_SPEC_PROB=1` (top gate), min-p 0.3 / 0.1 | 129.9 / 145.9 | longer windows, few kept |
| coupled drafts `STRATA_SPEC_COUPLED=1`, min-p 0.6 / 0.3 (warm base 156.0) | 144.2 / 140.6 | more 1-row rounds |
| cost-aware window `STRATA_SPEC_COST=1`, `--spec` 4 / 6 (warm base 156.0) | 155.3 / 158.7 | noise |

The draft layer's distribution is too far from the target's for rejection sampling or coupling to beat its argmax.
Upstream's megakernel (`STRATA_MEGAKERNEL=1`) measured -10% (its GEMVs read raw Q8_0 blocks); `STRATA_HC_Q8=1`
(the file's own 8-bit hyper-connection weights) -1..-4% as built.

**Launch cuts.** Patches 0010-0011 (exact): QSA layers 24+T -> 11 launches, GDN layers 6-7 -> 5; replayed prose
165.9 -> 174.1 (+4.9%). Drafter fusion (branch `mtpfuse`, exact): a draft step 49 -> 36 kernels, the commit graph
63 -> 5, but no gain (the commit runs beside the draft); not adopted. The 4070 handoff without the host thread
(in progress) cut the wait for the 4070 from 2.6 to 1.1 ms a round, but the XTX's own expert work then takes its
place (+0.8% so far): the shared expert and the XTX's cached experts are the next cut.

## Answer quality: Forseti's task board

`npm start -- run --models local-qwen4-35b-a3b --tokens 32768` in `~/Documents/projects/forseti`: 25 tasks in three
tiers, 2 tries each, graded by private verifiers. Fresh rerun 2026-12-06 on the sped-up engine (patches 0004-0009,
2 slots, 8 GiB saved-chat cache; temperature 1 from the run config): **32/50 (64%)**, hard 9/20, standard 13/20,
basic 10/10. The 12-05 board at the same harness version was 27/42 (64%): the lossless speed work moved no quality.
Out of budget twice: `bucket-residency`, `sheet-eval`; 0/2: `service-web`, `duplicate-rule`, `reconcile-plan`.
Strata's `answer_room` capped thinking at 24,576 of the 32,768 tokens in both runs (`PLAN.md`).

Rerun 2026-12-10 on engine `40c5b4700d3d` (ReBAR, patches 0012-0019: HC weights as the file's Q8_0, faster
prompt path, `--prefill 16384`; same 2 slots, temperature 1, `--fresh`): **39/50 tries, 80% of tasks fully solved (±7)**,
basic 90%, standard 90%, hard 60%. Typical solve 1.7 min, 46K tokens per correct result. Out of turns 5 times
(`bucket-residency` x2, `sheet-eval` x2, lockfile x1); 0/2: `sheet-eval`, `bucket-residency`, `subscription-repair`,
`backfill-safety`. Report `~/Documents/projects/forseti/reports/comparison-2026-12-10T06-32-37-761Z.md`.

## Answer quality: Forseti's judgment interview

`npm run interview` in `~/Documents/projects/forseti` (`docs/quick-eval-research.md`): 20 judgment probes in five
parts, graded by Claude Sonnet against hidden checklists, one answer each (the 90% interval covers which probes were
asked, not sampling noise). Bare = the model alone (Forseti's `high` reaches Qwen4 as `xhigh`); with tools = Claude
Code through `claude-local --offline` with its notes (claude-local's own `--effort medium`, which runs as `high`).

| Model | Bare | With tools |
|---|---|---|
| **Qwen4-35B-A3B** (`qwen4`) | **74** (63-83) | **71** (63-79), 61 if the lost probe counts as 0; after the claude-local fix **71** (61-81) |
| **Qwen4-35B-A3B**, rerun 2026-12-06 on the sped-up engine | **76** (71-81) | **68** (61-75), `cabin-expenses` again out of turns |
| Flash-Next (`local-flash`) | 55 | 71 (62-80) |
| Opus 5.5 / Haiku / Sonnet | 74 / 68 / 66 | 75 / 63 / 67 (an older harness, before 2026-12-01's fixes) |

Parts, foresight / priorities / creativity / craft / decisions: bare 71 / 75 / 39 / 92 / 90; with tools
52 / 69 / 50 / 97 / 87 (Flash with tools 64 / 74 / 44 / 85 / 87). Records `interviews/20261204-113158-1ti0` (bare)
and `20261204-114712-2ndn` (tools). With tools, Qwen4 planned worse: claude-local's notes require a second-look
subagent before a plan, and it called one in 2 of 6 planning answers (Flash 17 of 18); the lowest two (14, 16) had
none. One page task (`cabin-expenses`) used all 60 turns testing its finished page in the browser and gave no final
answer; Forseti leaves it out. 103K output tokens in 21 min (Flash 56K in 14 min).

The claude-local fix (ai-harnesses 4f46a26, 2026-12-04): Claude Code 2.1.335 drops the Agent tool's `model` input
when claude-local forces subagents local, so the notes' required review asked for an input that no longer exists, and
the shim told a model that looked the tool up "Agent is no longer available". Note variants on the planning part, 2
answers a probe: fixed notes 62 (review in 7 of 12), + "plans still name risks" 58, fixed notes without the user's
CLAUDE.md 51, review rule first 46, no notes 43 (old notes 52). Full rerun on the fixed notes (`20261204-131314-2v6w`):
foresight 67 (was 52), priorities 65, creativity 39, craft 97, decisions 87, overall 71 again. With tools, Qwen4
turns personal requests (a dog's pills, anniversary messages) into "a script and a timer on this PC" and misses the
people parts (who confirms a dose, his own words): 0 on both, Flash 0 on the first. The page task ran out of its 60
turns again: one browser click per turn (~22 clicks, 14 scripted checks).

## Thinking levels: a fix of ours

Qwen4's chat template writes `Reasoning effort is set to <level>.` into the system message and takes only `xhigh`,
`high` (its default), `low` and `off`; any other level raises an error. PR #7774's server passed a client's `medium`
through, so every such request got a 400: all of Claude Code's (its default effort is medium, so `claude-local` could
not use `qwen4` at all), any thinking budget from 2,048 to 8,191 tokens, and OpenAI `reasoning_effort: medium`.

`engines/strata/qwen4/patches/0001` reads the template's own list at start and moves a level it lacks up to the next
one it takes: `medium` becomes `high`, never `low`, so a request never thinks less than it asked. Strata already sends
a client's `high` as `xhigh` and `low` as `low`. Adding `medium` to the template was rejected: the model never saw
that level in training. The server log says `the chat template does not take every reasoning effort: medium becomes
high`.

2026-12-05: v0.2.26 has its own Qwen4 map (`terminal/serve/qwen4_dialect.py`): `medium` becomes `high`, but `high`
stays `high`. Patch 0001 is now one line of that map: a client's `high` still runs at `xhigh`, as before.

## llama.cpp notes (b12974 Vulkan)

- The default split overloads the 4070 (the MTP draft context fails to allocate): use `-ts 12,28`.
- At 128K the projector on the XTX spilled 858 MiB to system memory (GTT): keep it on the CPU (`--no-mmproj-offload`).
- `--moe-cache-mib 16384` fails on Vulkan's 4 GiB buffer limit; 12000 runs but is slower than `-ncmoe 12`.
- The longest fp16 context on both cards with MTP is ~128K.

## Not tested

- A full 1M prompt (418K was the longest), and llama.cpp at 100K+.
- Two to four users at once and 100K+ prompts on v0.2.26 with the helper (Answer quotes 12-04's engine).
- 8-bit K/V (lossy: needs the user's OK). It would halve the pinned RAM: more slots, or 1M with 2 slots.
- The RDNA llama.cpp patch set (`PLAN.md`). The interview's sampling noise (one answer per probe).
