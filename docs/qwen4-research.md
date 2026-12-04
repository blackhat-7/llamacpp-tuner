# Qwen4-35B-A3B on this PC

Research of 2026-12-03 and 12-04. Model: `Qwen/Qwen4-35B-A3B` (released 2026-12-03), Unsloth's UD-Q6_K_XL GGUF.
Every speed is at temperature 1, top-p 0.95, top-k 20, thinking off, through the server (`experiments/qwen4/speed.py`;
raw rows in `$LCT_HOME/experiments/qwen4/results.jsonl`). Code = a C++ LRU cache, prose = 400 words (700 tokens
each); recall = three deploy keys hidden in a code dump. Strata swings ~5-10% between identical runs.

## Answer

- **`qwen4`** (stack `local-qwen4`): Strata at upstream PR #7774 on the XTX alone, 4 slots of 262,144 tokens, images
  on the CPU. One user: code 134-149, prose 87-102 t/s. At once: two users 80-85 / 60-63 each, three 58-63 / 48-53,
  four 44-53 / 38-46. 100K and 200K prompts: read at 1,570-1,870 t/s, recall 3/3, code 127 t/s at 100K (with 2 slots).
  While one chat reads 100K tokens, three others still write at 35-40 t/s each. ~10 GiB of RAM stays free.
- **`qwen4-1m`**: one slot of 1,048,576 tokens, same short speed. A 418K-token prompt: read in 4.2 min (1,644 t/s),
  recall 3/3, then 81 t/s. Its K/V takes 20 GiB of pinned RAM; ~17 GiB of the 94 GiB stays free.
- **`qwen4-vk`**: llama.cpp b12974 Vulkan on both GPUs, 64K, one slot: code 79-82, prose 71. The fallback.
- All lossless: the published weights (experts Q6_K, the rest Q8_0), fp16 K/V, every draft checked by the full model.
  The 4070 stays free under `qwen4` and `qwen4-1m`.

## The model

`qwen4exp`: hidden 2048, 40 layers (30 Gated DeltaNet, 10 QSA sparse attention at layers 3, 7, ... 39), 256 experts
(top 8) plus a shared one, hyper-connections (4 branches), a per-layer n-gram (PLE) table, one MTP block (`blk.40`),
1M native context, the 248,320-token vocabulary of Qwen3.6/3.8. UD-Q6_K_XL: experts 24.6 GiB, the n-gram table
20.3 GiB (Q8_0, alone in shard 2), the rest ~5 GiB. Files and sha256: `engines/strata/README.md`, "Qwen4".

## Engines compared

| Engine | GPUs | Context | Code | Prose |
|---|---|---|---|---|
| **Strata PR #7774, 4 slots** (adopted) | XTX | 256K | 134-149 | 87-102 |
| llama.cpp b12974 Vulkan, `-sm tensor -ts 12,28`, MTP 1 | both | 64K | 79-82 | 71 |
| llama.cpp, layer split `-ts 12,28`, MTP 1 / 2 / 3 | both | 128K | 78-83 / 66-80 / 72-77 | 64-66 / 50-54 / 49-50 |
| llama.cpp, layer split, no MTP | both | 128K | 63-65 | 63 |
| llama.cpp `-ncmoe 12`, MTP 1 | XTX | 64K | 63 | 53 |

Strata keeps the hottest 64% of the experts in VRAM (6,506 cache slots), runs the rest on the CPU from a pinned
copy in RAM, streams K/V from pinned RAM (20,480 tokens a layer stay in VRAM), and drafts with the MTP block.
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
of pinned RAM at 256K. Four slots, the user's choice for 3-4 agents, cost two users ~5-15% against two slots.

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

## Answer quality: Forseti's judgment interview

`npm run interview` in `~/Documents/projects/forseti` (`docs/quick-eval-research.md`): 20 judgment probes in five
parts, graded by Claude Sonnet against hidden checklists, one answer each (the 90% interval covers which probes were
asked, not sampling noise). Bare = the model alone (Forseti's `high` reaches Qwen4 as `xhigh`); with tools = Claude
Code through `claude-local --offline` with its notes (claude-local's own `--effort medium`, which runs as `high`).

| Model | Bare | With tools |
|---|---|---|
| **Qwen4-35B-A3B** (`qwen4`) | **74** (63-83) | **71** (63-79), 61 if the lost probe counts as 0; after the claude-local fix **71** (61-81) |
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

## llama.cpp notes (b12974 Vulkan)

- The default split overloads the 4070 (the MTP draft context fails to allocate): use `-ts 12,28`.
- At 128K the projector on the XTX spilled 858 MiB to system memory (GTT): keep it on the CPU (`--no-mmproj-offload`).
- `--moe-cache-mib 16384` fails on Vulkan's 4 GiB buffer limit; 12000 runs but is slower than `-ncmoe 12`.
- The longest fp16 context on both cards with MTP is ~128K.

## Not tested

- A full 1M prompt (418K was the longest), and llama.cpp at 100K+.
- The 4070 as Strata's expert helper: our helper patches exist for v0.2.9 only.
- 8-bit K/V (lossy: needs the user's OK). It would halve the pinned RAM: more slots, or 1M with 2 slots.
- The RDNA llama.cpp patch set (`PLAN.md`). The interview's sampling noise (one answer per probe).
