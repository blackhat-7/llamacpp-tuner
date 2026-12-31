# Decisions

Why things are the way they are. Append only. One entry, one to three lines. Add one when you choose something a later reader might otherwise undo.

- **Aliases are plain `lct serve` argument strings, expanded before Click parses.** (2026-09-24) One concept, no schema. Options typed after an alias win because Click keeps the last value; `--extra-args` is replaced whole, not merged.
- **Aliases live in `aliases.toml` in the cache dir (`tmp/` in a checkout).** (2026-09-24) It is user data, so it follows the `cache.py` rule and is gitignored. Saving from the TUI rewrites the file and drops comments.
- **The TUI is Python + Textual, not Go/Rust/TypeScript.** (2026-09-24) It calls lct's own functions and CLI, so no logic is duplicated and there is one toolchain. Textual gives tabs, tables, selects and async logs out of the box.
- **The TUI runs `lct serve` / `lct pull` as child processes and `llama-bench` directly.** (2026-09-24) Reuses CLI resolution and signal handling. Children get their own session and are stopped with SIGINT to the group, which is what Ctrl-C does.
- **Benchmarks use `llama-bench`, never custom timing code.** (2026-09-24) A custom benchmark was removed in `816ef60`; llama.cpp's tool is the reference.
- **Default context limits come from measured VRAM on the 7900 XTX (24 GB).** (2026-09-24) Qwen3.8-27B Q4_K_M: 128k with the projector, 160k text-only, using `-ub 1024` and q8_0 KV for the MTP draft (`-ctkd/-ctvd`). 180k text-only leaves ~0.35 GB and is too tight.
- **The TUI copies forseti's look: text and keys, not widgets.** (2026-09-25) The first version used Textual's boxed inputs, selects and buttons and read as generic. Now: near-black theme, one indigo accent, colour only for status, a key-hint line, OptionLists and one-line inputs. Serve acts on saved profiles, so a server always starts from a named, reproducible command.
- **Profile edits autosave; untouched model and projector fields keep their original tokens.** (2026-09-25) So editing the context of a repo-based profile does not rewrite it as a local path or drop its auto-selected projector.
- **Colour carries meaning, but more than status.** (2026-09-25) Numbers teal, images and likes pink, running and downloaded green, warnings amber, headings and keys indigo. White-and-indigo only read as colourless.
- **Settings are text rows edited one at a time, not a column of inputs.** (2026-09-25) Standing inputs looked heavy, captured page keys and made `tab` walk every field. A single edit line opens on `enter`; `tab` only switches panes; nothing takes focus unless you ask.
- **Anything that starts work needs a deliberate key.** (2026-09-25) A click only highlights; `enter` or a double-click acts; downloads also ask `y`. Stray clicks were starting servers and multi-GB downloads.
- **The TUI uses Kanagawa Dragon, replacing the indigo palette.** (2026-09-26) Matches the user's nvim and terminal. Colour roles stay the same; only the hex values in `tui.py` changed. Selection is Kanagawa's `#2d4f67`, not an accent tint, which read as grey.
- **The TUI's server outlives the UI.** (2026-09-26) It is spawned in its own session writing to `server.log`, not a pipe; its name and pid go in `server.json`. A new `lct tui` replays the log and can stop it. A stale pid reused by another process is not guarded against.
- **Servers are tracked per profile in `servers/<name>.json` and `.log`, replacing `server.json`.** (2026-09-28) One mechanism for `lct up` and the TUI, so either can stop what the other started. Stacks are a `[stacks]` table in `aliases.toml`, not a new file.
- **Background LLM jobs run on a CPU side model, not the GPU model.** (2026-09-28) The GPU server has one slot; a 957-token title request evicted an 18k chat prompt and cost a 22 s re-prefill. CPU prefill is ~150 t/s, so the side lane only suits short prompts; commit messages stay on cloud Haiku.
- **No n-gram drafting on Swift-Qwen3.8-27B.** (2026-09-28) MTP alone already accepts 655/656 drafts on a copy-heavy edit (120 t/s); adding `ngram-mod` (n 3–12) dropped it to 105 t/s. Prose unchanged at ~60 t/s.
- **`swift-qwen` runs 112k, `-np 2 --kv-unified`, `-ub 512`, `--no-cache-idle-slots -cms 2048`, `--env GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296`.** (2026-09-28) Two GPU device-lost crashes: at 150k and again at 128k with a 125k-token prompt, prefill fell to ~57 t/s at depth 110k and a GPU job passed the amdgpu watchdog. llama.cpp #27734 (same card/model): 1 GiB Vulkan suballocation blocks fragment the KV pool near 131k. 112k leaves 1.7 GB free for the projector.
- **The TUI uses thin rounded panels with titles in the border, bar meters and key caps.** (2026-09-28) The user asked for a premium, professional look. This replaces "no boxes" for page sections only; inputs stay one-line and borderless, and colour roles are unchanged.
- **`lct serve --env NAME=VALUE` passes environment to llama-server.** (2026-09-28) Backend tuning variables belong in the profile next to the flags, so a server started from the TUI or `lct up` is reproducible.
- **`--no-cache-idle-slots` with `--kv-unified`.** (2026-09-28) Its default clears every idle slot to the RAM cache when any request starts, so each classifier call wiped the chat's slot and the next turn reread 60k+ tokens (110 of 121 requests fell back to LRU). Off, the chat keeps its slot (reads ~150 new tokens). `-cms 2048` bounds the rollback after an interrupted reply on this hybrid model.
- **Jeeves runs on its own PyTorch server, not llama.cpp.** (2026-10-01) Its answers come from a pointer head and diffusion drafter llama.cpp cannot run. One `--backend` option on `setup`/`serve` keeps profiles, stacks and the TUI unchanged; its venv lives in the cache dir so lct does not depend on torch.
- **Jeeves on the 7900 XTX uses `--precision fp8`.** (2026-10-01) bf16 (17.9 GB + 3.1 GB drafter) runs out of 24 GB while loading. fp8 works on ROCm (Triton w8a16 kernel) at 15 GB VRAM.
- **`swarm` uses UD-IQ4_NL, not UD-Q4_K_S.** (2026-10-02) Pi compacts at context − 16k, so agents need 64k each. Q4_K_S (21.4 GB) only fit 5 × 26k; IQ4_NL (18.5 GB) fits 5 × 64k at 23.0 GB VRAM. Nothing better fit this week (Reddit scan).
- **Strata runs from its own folder; lct only starts its run config.** (2026-10-03) Strata's `./setup.sh` compiles the engine and repacks the model; lct would only duplicate that. Profile `strata-flash-next` serves Flash-Next IQ3_S on 127.0.0.1:8080, in no stack. Measured 56 t/s prose, 67 code, ~50 at 117k, ~840 t/s prefill vs ~20 t/s for Q4_K_XL on llama.cpp.
- **`lct setup` downloads llama.cpp's prebuilt release for the detected GPU.** (2026-10-03) A friend's Vulkan build died on a missing `SPIRV-Headers`. `nvidia-smi` → CUDA 12.8 build plus the release's `cudart` tarball in one folder (RUNPATH `$ORIGIN`; driver supplies `libcuda`); else Vulkan; macOS Metal. Only `--cmake-arg` builds from source.
- **Speed work must not lower quality.** (2026-10-10) The user wants quality equal or better. Speculative decoding and kernel/VRAM work are fine; weights below Q4_K_S and KV below q8_0 are not. So 3-bit GSQ-RCO and 4-bit KV, which would reach 262k, are ruled out (`docs/qwen27b-speed-research.md`).
- **`swift-qwen` drafts with DFlash2 (n 5) at 96k, replacing MTP n 4 at 112k.** (2026-10-10) Thinking on: 82 / 92 t/s prose / code vs 72.5 / 77; no thinking: 59.8 / 129 vs 57.9 / 104. Greedy output identical, so lossless. The drafter needs ~1.1 GB more VRAM; the user chose 96k over 88k. Projector on CPU fits 112k but an image took 86 s vs 6.6 s.
- **Rejected for the 27B (2026-10-10):** Vulkan PR #25666 (no change), DSpark v2 (42.8 / 84 t/s, below MTP), n-gram before DFlash2 (code edits slower), DFlash2 n 7 (prose −11%), confidence cutoffs `--spec-draft-p-min` (code +6%, prose worse), q4_0 draft KV (frees nothing).
- **Flash-Next stays on IQ3_XXS, not IQ3_S.** (2026-10-11) Pi replayed 5 of the user's past tasks (8 slots, hidden checks, sandboxed): both passed 5/8, but IQ3_S took 104 min vs 66 and needs 57 GiB RAM vs 45. Harness: `tmp/ab-eval` (gitignored).
- **Flash-Next on Strata stays the long-task model; no better model fits.** (2026-10-12) A 105-agent web study found none that beats it for agentic coding at ≥3 bits in 24 GB VRAM + ~80 GB RAM; GLM-5.3-Flash leads by ~2 points but needs ~120 GB. Details: `docs/flash-next-speed-research.md`.
- **Tuned Strata goes in a new run config, `strata-swift-iq3_xxs-tuned.json`, not over the user's.** (2026-10-12) `--pcie-frac 0.35 --pcie-mode dma --ple-io ram --pool-workers 6` + the hipBLASLt 100202 table + fused prompt kernels: prompts 2.2×, decode +3–8%. 6 workers trade ~3% for half the CPU heat. The VRAM reserve (1500 = +12%) is the user's call.
- **Strata loads a patched ROCr from `~/rocm/rocr-7.2.4-fix`.** (2026-10-12) hsa-rocr 7.2.4's `BlitSdma::PendingBytes` reads one slot past its ring table; Arch's `_GLIBCXX_ASSERTIONS` turns that into the "~1 in 90" Strata abort. Reproduced without Strata; one-line fix in `tmp/strata-tuning/rocr-fix/`.
- **Rejected for Strata on gfx1100 (2026-10-12):** gfx1151's exact switch table (flat; three switches slower), the ROCm 7.14.1 SDK (prompts −21%), HIP launch env knobs, a short pool spin (−22%), faster adaptive swaps, `--prefill auto:32768`.
- **CPU power limit PL1 75 W / PL2 125 W, not more cooling.** (2026-10-12) The user chose it after Strata + an agent test suite hit 99 °C at 95/181 W. A oneshot service `cpuPowerLimit` in the system-manager config (`~/dotfiles/nix/linux`) sets it each boot.
- **Strata gets a Swift-1.5 expert profile, not the shipped base-model one.** (2026-10-13) The shipped ranking held 51% of Swift's routed experts at reserve 4000; one built from 18 Swift routing traces holds 68% held-out (code), +37% decode cold. Prose drops 6 points cold; the adaptive tier recovers it.
- **13 pool workers again, now that the CPU is capped at 75/125 W.** (2026-10-13) The cap limits heat on its own (83 C max over a minute of decode); 6 workers cost 10% on code and 18% on edits.
- **Strata runs 0.1.43 with `STRATA_ADAPT_LAG=2`.** (2026-10-13) 0.1.43 adds env node cuts (+4% code, bit-exact) and an RX 7000 image-crash fix. Without the lag, the adaptive tier's copy stall dropped prose to ~66 t/s with the Swift profile; with it prose is 81, code 110.
- **The user's Strata runs a locally built engine from branch `opt/combined`, not the stock 0.1.43 binary.** (2026-10-14) Six gfx1100-only decode changes, each bit-exact and switchable off; +16% code, +15% prose, +6% edit vs stock. The binary lives in `Strata-data/engines/` so `./update.sh` cannot overwrite it; revert by pointing `exe` back to `Strata/engine/strata`.
- **Strata round 4 settings: matrix-core prompt path, 16K chunks, reserve 2000, agent draft vocabulary, `--mtp-window 8192`.** (2026-10-14) Prompts +45%, live decode +12-19%. The prompt switches round like `STRATA_PF_GEMM` (1 flipped prediction in 95 windows, as a cache-size change); the rest are lossless. 2000, not 1500: the user keeps both monitors on this GPU and 1500 leaves the desktop 0.3 GB.
- **The engine reads a prompt chunk's PLE rows with pread on 16 threads; no `MADV_RANDOM`, no extra page-cache drops.** (2026-10-14) An evicted table cost a 15K prompt 15.8 s on one thread (now 1.3 s). `MADV_RANDOM` got the table's pages reclaimed first (decode +5.5 ms a round); 64 threads and dropping the expert load's cached copy measured no gain.
- **Strata saves its learned expert profile at the first request 5+ minutes after the last save (`expert_profile_save`), not on exit.** (2026-10-14) A session's cache hits climb from ~75% to ~87% as it adapts; starting from the saved profile skips that. `lct down` signals the whole process group (llama-server needs SIGINT), which kills the engine before its save-on-exit, so the timer does the saving.
- **`--ple-io mmap` plus row prefetch, not `ram` or `direct`.** (2026-10-14) With `side` holding 18 GB the 27 GB PLE table cannot stay in RAM: `ram` re-touched it for ~50 s at each start and still faulted rows one at a time (prose 21-85 t/s); `direct` waited on slow SSD reads. `MADV_WILLNEED` prefetch + mmap: code 131, prose 96, edit 118 t/s with the stack up.
- **`bench/strata-compare` (the cross-machine Strata profile) and `share/` (our expert profile and draft vocabulary) live on `main`; benchmark results stay on branch `strata-5090-compare`.** (2026-10-14) Other lct users get the tool and settings with a normal pull; per-machine logs do not clutter `main`.
- **Strata round 6: engine `ce0f1ae8` (v_perm i-quant signs, upstream batched commit, cumulative-acceptance draft stop) and the CPU pool's share of short prompt chunks.** (2026-10-15) Decode +3-5% on code and edits, +1-3% on prose; 0.8-3.6K prompts 19-34% faster. The engine changes are bit-exact; the draft stop and the CPU share are rounding-level (greedy flips at near-ties), within the lossless-or-rounding rule.
- **No PM4 graph replay on this GPU.** (2026-10-15) It gave +6-10% decode, bit-identical, but page-faulted the GPU 3 times in ~14 runs; each fault reset the whole GPU (VRAM lost, Hyprland crashed once). Revisit only with a fix, a long soak and the user's OK, since it drives the desktop.
- **No faster CPU expert kernels at `--pcie-frac 0.35`.** (2026-10-15) The pool and the PCIe DMA read DDR5 together (~70 of 76.8 GB/s); a pool 8-11% faster made the GPU wait longer for its DMA and decode fell 1%.
- **Strata round 7: engine `210ebbdd` (one-kernel HC read, fewer graph nodes, attention and GEMV kernels) + Basalt's MTP dense with re-rounded Q2_0 experts.** (2026-10-16) Decode +10-17% in a same-text A/B; main-model windows bit-identical, the drafter flips near-ties (prose 12/600). Left out `STRATA_HEAD_MIX_MULTI`/`_HEAD_Q8` (head not bitwise, 0.04 ms); gr_one stays on (bounded in-kernel waits; a timeout stops the server; `STRATA_GR_ONE=0` costs ~2%).
- **Strata round 8's expert-path node folds stay off.** (2026-10-16) `STRATA_GU_SWIGLU`/`_DOWN_WAITB`/`_DOWN_WAITA` (branch `opt8/launch`) cut 192 nodes a window bit-exactly but measured code +1%, prose and edit -1% (noise): those nodes run while the GPU waits for the CPU experts. Three new in-kernel sync points for no net gain; cut critical-path nodes instead.
- **Strata round 9's launch cuts stay off.** (2026-10-17) `STRATA_QSA_NR3` + `STRATA_Z_CONVAB` (branch `opt9/critical`) are bit-exact and cut GPU time 0.17-0.20 ms a round (~0.8%), within t/s noise. Node cuts are spent; the next lever is drafter acceptance (self-distillation).
- **A profile picks its own llama-server with `serve --server PATH`.** (2026-10-17) H2O-Lightning-4B needs an unmerged llama.cpp PR; swapping the managed build would move every profile onto a PR branch. Drop the option's use once the PR is in a release.
- **Classification goes to Flash-Next; H2O-Lightning-4B only on the GPU for bulk; Jeeves retired.** (2026-10-17) H2O on the CPU took 4-7 s an item and slowed Strata 5-15%; Flash-Next answers a short item in ~0.5-1 s with thinking off and reasons better. H2O's edge is calibrated probabilities at ~0.1 s an item, worth stopping Flash-Next only for big jobs.
- **Strata round 9b: self-distilled drafter `rt-sd2-swift` with its own draft-stop table and `--spec-min-p 0.3`.** (2026-10-18) Basalt's dense refit to Swift by KL + TV on 645 sampled transcripts: +3% drafts held per round offline, temp-1 decode ~+3%, greedy ~0-2% (follow texts priced at one ms-by-window-size table). A perfect draft stop would add only +11-13%, so more drafter work is not worth it; the next lever is the dense layers' GPU time.
- **`lct pull` turns on `HF_XET_HIGH_PERFORMANCE` unless the user set it.** (2026-10-18) The user wants the fastest download for any model; hf_xet's high-performance mode uses more connections and cores. Here it measured no gain only because the internet plan caps at ~19 MiB/s.
- **Flash-Next runs huihui-ai's abliterated v2 `swift-IQ3_XXS`, not SC117's or orcarouter's.** (2026-10-19) Same Swift 1.5 GSQ-RCO files with only quantized non-expert weights changed, so the pack, expert profile and drafter carry over (decode unchanged). Refused 0/10 borderline prompts vs 10/10; thinks up to ~9x longer on some how-to questions.
- **Flash-Next runs `"parallel": 2` without `--batch-mtp`.** (2026-10-22) The user wants sub-agents to start at once; a lone request loses only ~3%, while two together run ~50 t/s each (92 total vs 133 one after the other). `--batch-mtp` gave 111 total but cost ~10% alone, and one request is the common case.
- **Flash-Next caps thinking at 16K tokens per request (`"reasoning_budget_tokens": 16384`).** (2026-10-25) The uncensored model sometimes thinks 14K+ tokens a turn (minutes when shared). Normal agent turns think 1-8K and hard ones up to ~12K, so 16K stops only runaways; at the cap Strata closes the thinking and the model answers. A request can set its own.
- **Flash-Next answers Anthropic requests that don't ask for thinking without it (`"anthropic_thinking": "on_request"`).** (2026-10-25) Claude Code's auto-mode safety checks and helper calls send no `thinking`; Strata thought at high effort up to the 2,112-token cap, gave no verdict, and Claude Code retried until it timed out (31 tool calls blocked for 80 s each). A check now answers in 8-270 tokens (1.3-4 s). Real turns always ask, so they still think.
- **`side` is out of `local-flash`; Flash-Next's conversation cache went from 4 to 16 GiB (6 slots).** (2026-10-25) A 150K-token conversation is ~4 GB, so any request in between dropped it and the next turn re-read it whole: 73 of 238 turns, 51 of 168 engine-minutes on 10-23 (`bench/agent_time.py`). `side` held 21 GB and read prompts at ~40 t/s; Claude Code's Haiku role now runs on Flash-Next, or on Claude Haiku in claude-local's helper mode.
- **Flash-Next runs `"parallel": 1` with 10 conversation-cache slots.** (2026-10-28) `--batch 2` turned off the prefill CPU share and the lag, took 1.9 GiB of expert cache and overwrote a cached chat while forks ran; two at once totalled 92 t/s against 133 one after the other. Supersedes 2026-10-22.
- **No DFlash2 drafter for Flash-Next.** (2026-10-31) Measured on our model it is no more accurate than MTP on code and prose; priced at our round costs it is -9% to +7%, for an 8-12 day port. Windows above 4 tokens cost +5.5 ms a token here.
- **`--pcie-frac` stays 0.35.** (2026-10-31) Upstream moved gfx12 cards to 0.15; here 0.15 is -2% at 32K and -10.5% at 200K, because the CPU pool becomes the bottleneck.
- **claude-local sends auto mode's safety checks to the helper model.** (2026-10-31, the user's choice) They took 18-29% of the local model's busy time. Only with `LOCAL_HELPER_MODEL` (the "local + Haiku" provider); recognised by their system prompt.
- **No matrix-core (WMMA) GEMVs for verify windows on gfx1100.** (2026-11-01) An exact iu8 WMMA IQ4_XS kernel is 2-2.7x slower at 3-6 tokens: one WMMA takes ~30 cycles and does not overlap vector work, so it breaks even only at 7.5 tokens. Branch `opt10/wmma` keeps the bench.
- **No Infinity Cache prefetch of the next layer's weights.** (2026-11-01) Measured on the engine's kernels: warm weights save 44% at 1 token but 23% at 4 (math-bound), and a prefetch beside running kernels slows them 10-49%. Realistic +3-5%.
- **Flash-Next runs upstream Strata v0.2.9 with our 14 gfx1100 speedups ported (branch `opt11/port`).** (2026-11-01) The user doesn't want to be locked to an old Strata. Stock v0.2.9 decodes 20-26% slower here; the port is bit-exact to stock v0.2.9 and equals the old engine's decode, with prompt reads 2-9% faster.
- **Flash-Next splits long prompts into equal chunks (`STRATA_PREFILL_EQUAL=1`), keeping 16K chunks.** (2026-11-02) Other gfx1100 forks read faster with one 32K chunk, but here the n-gram table comes cold off the SSD and the bigger chunk was 0.86-1.17x; equal 16K chunks avoid the small tail pass: reads over 16K 8% faster, KL <= 0.0077.
- **Flash-Next's conversation cache spills to NVMe (`--conversation-cache-disk-mib 32768`, own block store on branch `opt11/disk-tier`).** (2026-11-02) The 16 GiB RAM cache holds ~3 chats of 200K; a chat pushed out was re-read in 60-90 s. From disk it restores in 2.5-3.9 s, token-identical. The writer runs only while the engine is idle, because SSD writes during decode stall the n-gram table reads.
- **Flash-Next runs the decode bundle: launch cuts (`STRATA_QSA_NR3`, `STRATA_Z_CONVAB`, `STRATA_QSA_KV_ROLE`) and next-layer weight prefetch in GPU waits (`STRATA_WAIT_PF=1`).** (2026-11-02) Bit-exact; code +3.3%, prose +6.4%, edit +4.4%, 200K +4.6%. The prefetch reads the next layer's ~66 MB only while the GPU would wait on CPU experts; beside running kernels it slowed them 10-49%. Supersedes 2026-10-17 (launch cuts off) and 2026-11-01 (no prefetch): together they now clear the bar.
- **No rounding-level prompt switches (`STRATA_GDN_CHUNKED`, `STRATA_PF_F16`).** (2026-11-02) ~4% faster reads each, but first-token KL up to 0.13 and a changed top token on 1-2 of 12 prompts, short ones included.
- **No 27B elpis (Qwen3.8-27B EXL3 + DFlash2, exllamav3-rocm).** (2026-11-02) Its published 7900 XTX numbers lose to Flash-Next on the same bench in 6 of 8 rows and tie 2; prefill ~1,100 vs ~2,900 t/s; 131K context; TabbyAPI has no Anthropic `/v1/messages`. Built in `tmp/elpis/`, never loaded.
- **lct makes video too: MiniMax H3 on ComfyUI, as backend `comfyui` plus `lct video` commands and a Video tab.** (2026-11-07) The user wants local video in the same CLI and TUI as the LLMs. ComfyUI ships H3, SeedVR2 and their templates, so lct only sends fixed workflows over its HTTP API and never asks users for a node graph. This widens lct past llama.cpp on purpose.
- **Video uses ComfyUI's 24 GB choices: pruned int8 H3 (FL2VA for text and frames, Ref2VA for photos, audio and edits), the NVFP4-AWQ text encoder, turbo LoRAs (draft 4 steps, standard 8), SeedVR2 7B int8 for 1080p.** (2026-11-07) NVFP4 runs on ROCm through comfy-kitchen; SeedVR2's `lab` colour correction garbled ROCm output (r/ROCm), so it runs with none, as ComfyUI's template does.
- **ComfyUI's code, venv and data live apart (`comfyui/src`, `venv`, `data` with `--base-directory`).** (2026-11-07) `--force` reinstalls keep ~80 GB of models and the clip library. torch comes from `--torch-index` first and is pinned while ComfyUI's requirements install, so PyPI cannot swap in its CUDA build.
- **The make-video skill makes the agent write H3's structured prompts itself.** (2026-11-07) MiniMax's closed prompt rewriter (Context-IR) is "critical to quality"; the open model was trained on its output format, so plain sentences underuse it. `lct video guide` prints MiniMax's guides offline.
- **This machine's `video` profile runs ComfyUI with `--disable-pinned-memory`.** (2026-11-07) Without it the second job crashed ComfyUI with a GPU page fault (the SDMA copy engine read a freed pinned host page) while the text encoder was swapped back in; r/ROCm users run AMD cards with it. It lives in the profile, not the code, because lct keeps hardware flags explicit.
- **The `video` profile here also has `--disable-smart-memory` and `--env COMFYUI_ENABLE_MIOPEN=1`.** (2026-11-07) Smart memory left the 15 GB text encoder on the GPU, so encoding guide frames ran out of memory. ComfyUI turns MIOpen off on AMD by default, and the fallback Conv3d in Qwen3-VL's image path (photos, frames, edit) segfaulted the ROCm runtime every time; with MIOpen it runs clean.
- **Only Qwen3-VL's patch embedding runs through MIOpen (a ComfyUI node lct writes, `lct_rocm_fix.py`), not `COMFYUI_ENABLE_MIOPEN=1`.** (2026-11-07) PyTorch 2.14.1+rocm7.2's own Conv3d with kernel equal to stride segfaults on gfx1100 (any dtype, even 64 patches; isolated repro), while MIOpen everywhere stalled the video VAE's encoder for 10+ minutes. Supersedes the MIOpen half of the entry above.
- **The Live tab reads only the server logs the TUI already follows, never `/slots` or `/metrics`.** (2026-11-09) The user asked for log parsing; it works for Strata, which has no such endpoints. It shows context size, not prompt speed: most of a long prompt comes from the cache (51K tokens in 1 s), so a speed would mislead.
- **First fine-tune: one 4B "house style" model for rewrites, replies and PR/ticket bullets.** (2026-11-11) Mined ~33.7k prompts on the PC, Mac and Hetzner: ~780 ask "shorter / no slop / to the point", it needs no tools, and the logs hold real before/after pairs (~1,240 raw). Ranked lower: NL → SQL on the Aftershoot schema, one-angle diff review, evidence → one-line RCA.
- **Only generic fine-tune parts go into lct: `lct logs export` and `lct import` (LoRA → GGUF → alias).** (2026-11-11) Training stays a script in `skills/finetune`, eval in forseti: one run cannot show what repeats, and torch/trl would bloat lct.
- **Train on this PC: bf16 LoRA (not 4-bit), SFT then DPO; GRPO only if eval shows a gap.** (2026-11-11) The user's choice of host; a 4B in bf16 fits 24 GB and skips bitsandbytes on ROCm. Checkpoints every 200 steps, since the host has crashed under long GPU load.
- **`lct logs export` keeps each message's full text; the mining script cut it at 3,000 characters.** (2026-11-11) Long replies and briefs are the style pairs' raw material, so a cap would silently cut training data. Filter by length downstream.
- **Style pairs: a local-model judge keeps only true restyles; the test set is split by session.** (2026-11-11) Regex asks like "keep it short" also hit new tasks: Flash-Next kept 365 of 682 (~18/20 right by eye). Session split stops one chat leaking into both sets. Cost: only 165 real train pairs.
- **`lct import` merges with llama.cpp, not peft.** (2026-11-11) `convert_lora_to_gguf.py` + `llama-export-lora` on f16 GGUFs keeps torch out of lct; uv builds the scripts' env from llama.cpp's pinned requirements. A merged F16 matched `--lora` at run time token for token.
- **The gaming-time model is Ornith-1.5-35B-A3B IQ4_XS on llama.cpp b12415 Vulkan with `-ub 256` (profile `ornith-vk`), not HIP, hipfire or MTP.** (2026-11-15) 129-140 / 102 / 84 t/s at short / 100K / 200K vs HIP 106 / 57 / 39 and hipfire 152 / 77 / 51 (hipfire also re-reads 200K prompts each turn); MTP was slower everywhere; `-ub 2048` at 100K+ tripped the amdgpu watchdog. The 27B fits only ~155-185K. The user skipped a quality A/B of other 35B-A3B tunes and kept Ornith.
- **A display-less AMD GPU is kept awake by `lct serve --keep-awake` (a 1-byte ROCm allocation held by the serve process), not `amdgpu.runpm=0` or a udev rule.** (2026-11-15) The user wants the card awake only while a model is served. ROCm holds a card powered while any process has memory on it, and the kernel drops the hold when the process dies, even if it is killed; no root needed. It is a profile flag because lct does not guess hardware behaviour.
- **`bench/strata-compare` results now live on `main`.** (2026-11-15) The user merged every branch into `main`; this supersedes the 2026-10-14 entry that kept them on branch `strata-5090-compare`.
- **`lct serve` keeps AMD GPUs awake by default; `--no-keep-awake` opts out.** (2026-11-15, the user's choice) Every existing and future profile and stack gets it with no edits. It does nothing without ROCm, so other machines are unaffected, and a failed hold only warns. Supersedes the entry above that made it a profile flag.
- **The 4070 serves the XTX engine's helper experts through a CUDA plugin, not a second engine or a layer split.** (2026-11-16) Strata's helper tier already moves only activations and rows through pinned host memory, so a dlopen'ed CUDA build of its expert kernels (`libstrata_nvhelper.so`, one exported symbol) runs it on the 4070 inside the HIP process; a layer split would wait on the x4 link every layer and Strata drives one make. Edit +21% in the server; code +5%.
- **The quality option is mixD: GSQ-RCO gate/up with IQ4_NL `down` in the 30 layers that had Q2_0 (the user picks the default).** (2026-11-16) On Strata's quality set, full IQ4_XS experts cut perplexity 4.79 -> 3.99 but cost 28% speed; the 2-bit downs were 79% of that gap for +16.5% expert bytes (mixD 4.15), which the 4070 pays for. Gate/up stay the abliterated file's; downs come from `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GGUF` IQ4_XS (routers byte-identical).
- **`--spec 6` only with the 4070.** (2026-11-16) T5-T6 windows route to more cold experts; with the 4070 taking them, code drafts 4.1 tokens a window (+5.7%); without it, spec 6 loses (92 vs 135 t/s).


## 2026-11-16: `STRATA_DISJOINT_ADAPT=1` in both dual configs
The XTX's adaptive tier never promotes an expert the 4070 holds, so no slot holds a copy. Priced on own windows: code +1.7%, prose +1.8% (`tmp/dual/ab_kn2.out`).
Undo by deleting the line, or the `.before-disjoint` configs; the full 4-bit config keeps it for its own reason (resident mode).

## 2026-11-16: `local-flash` runs mixD + the 4070
mixD (IQ4_NL `down` in all layers) halves the KL to the 4-bit model (0.35 -> 0.18) and is still faster than the old default (code +6%, edit +40%); the agent replay was at least as good. The user picked it ("for now"; Unsloth v3.1 is next).
Undo: `lct down local-flash && lct up local-flash-xtx`, or restore `tmp/aliases.toml.before-mixd-default-2026-11-16`. mixD needs the ukisai IQ4_XS shards on disk.

## 2026-11-16 evening: `local-flash` runs mixB + the 4070
mixB halves mixD's KL to the 4-bit model (0.095 vs 0.18) for 4-16% less speed, still over the user's 100 t/s floor (prose 128); the agent replay tied at 5/8.
Undo: `lct down local-flash && lct up local-flash-mixd`, or restore `tmp/aliases.toml.before-mixb-default-2026-11-16`.

## 2026-11-17: Unsloth v3.1 UD-IQ4_XS (abliterated) not adopted
Same expert size as mixB, but slower on the server (code -10%, prose -13%, 35K read -31%) and no better in the agent replay (1/3 vs 2/3 on the same runs; a heavier, failing design on task 2). It is the base model, not Swift.
Files deleted; the tools to rebuild it are in `tmp/dual/unsloth/` (download, `patch_inplace.py`, `chain.sh`).

## 2026-11-17: `local-flash` keeps the learned profile's top 5,000 experts in VRAM and adapts the rest faster
`STRATA_ADAPT_PROTECT=5000` + `--adapt-swaps 384 --adapt-min-gain 3` (engine `opt13/dual` `537931a3`, installed as `41c5e667` with a per-request n-gram stall log): edit +24%, code +1%, prose ±0 on the server (frozen profile, 4 runs vs 2, medians of 3 rounds). Lossless: only which experts sit in VRAM. Without the protected core, 384 swaps cost code 5% (the cache follows whatever ran last).
Rollback: `Strata/strata-swift-mixb-dual.json.before-r13-2026-11-17`.

## 2026-11-17: no shared expert, prompt refill or hot-expert reorder on the 4070
Each measured flat or worse: the 4070's per-layer round trip (~110 us) is already about as long as the XTX's expert phase, so more 4070 work lengthens the critical path. Branches `opt13/shexp-tested`, `opt13/refill-tested`.

## 2026-11-17: the 4070 returns one weighted sum per token (`STRATA_NV_PSUM=1`)
Engine `opt13/psum` `b62f6577`: 3-4x fewer bytes on the x4 link; generate mode prose +2.7%, code +4.8%, server +0-1% (noise); quality vs the 4-bit reference unchanged (KL 0.1019 vs 0.1006). Rounding-level: summation order only.
Rollback: `Strata/strata-swift-mixb-dual.json.before-psum-2026-11-17`.


## 2026-11-22: Inkling-2-Mini runs on Loom for the one-GPU stack `local-inkling`
On the XTX, llama.cpp runs this looped model at 30-34 t/s (~13,000 small ops per token; its drafter makes it slower). AMD's Loom runs the same GGUF at 111 t/s. Our tuned package `tmp/loom/kv8w4096` (8-bit KV, new attention kernels, drafter window 4096) gives 143 / 121 t/s short and 90 / 75 at 195K, 192K context, 0.3 GB RAM.
Rollback: the shipped package `tmp/loom/Inkling-2-Mini` (f16 KV: 196K fits only without drafter or prefix cache).

## 2026-11-22: lct asks sudo to raise Loom's memory-lock limit at each start
Loom pins 16 MiB through io_uring; under Linux's 8 MiB default it reports ready, then fails every request, and only root can raise a process's ceiling. lct runs `sudo prlimit` on its own process just before it starts Loom: one approval per start, that server only, nothing on disk.
Rejected: a line in `/etc/security/limits.d/` (the user wants no system-file edits; `unlimited` lets any program pin all RAM) and a capability on loom-serve (its `$ORIGIN` libraries do not load under capabilities).

## 2026-11-22: `local-inkling` uses Loom's default wait mode, not the busy-wait spin
Same speed through `lct` (140 / 121 vs 143 / 121 t/s short) and no CPU core spinning next to a game.

## 2026-11-22: lct translates Anthropic's Messages API for Loom and queues its generations
claude-local needs `/v1/messages` and reads the context window from `meta.n_ctx`; Loom has neither. `messages.py` (stdlib only) serves both on the public port and forwards the rest; no LiteLLM-style dependency, and no client change on the Mac.
Two overlapping generations make Loom reserve 4 GB more, fail and drop its model until restart (reproduced), so the translator sends generations one at a time. Token counting runs beside a generation safely.

## 2026-11-22: Profiles live in `profiles.toml` in git, with paths as `${LCT_HOME}/...`
The profiles a machine serves must survive a fresh clone; `tmp/aliases.toml` was the only copy. lct expands `${LCT_HOME}` on read and writes cache-dir paths back that way, so TUI edits and `lct import` keep the file portable.
`LCT_HOME` moves only the cache dir, so a worktree with `LCT_HOME=<main>/tmp` serves its own branch's profiles. An installed lct keeps `aliases.toml` in its cache dir. `tmp/aliases.toml` stays for checkouts on older code until they move.

## 2026-11-22: Engine changes live in `engines/<engine>/`: an exact pin, our changes, `build.sh`
Patches against the upstream tag (`git format-patch`) instead of a pushed fork: one repo to clone, diffs to review, no second remote to keep alive. Builds install under `$LCT_HOME`; a changed build gets a new name, so profiles roll back by path.
An optimization counts as adopted only when its engine folder rebuilds it and a profile points at the output (`docs/architecture.md`).

## 2026-11-22: Engines are modules in `llamacpp_tuner/backends/`, listed in `BACKENDS`
Five engines in two months each touched `cli.py`, `servers.py` and setup. Now each module has `serve`, `setup` and `address`, and shared types live in `backends/base.py`; a new engine is one module and one registry line.

## 2026-11-22: Strata run configs live in `$LCT_HOME/strata/configs/`; lct finds the Strata checkout from the config's `cwd`
Configs no longer have to sit inside the checkout. On this PC they are symlinks to the configs in `~/Documents/projects/Strata/`, so nothing there moved.

## 2026-11-22: Inkling round 2 serves as `kv8-r2`, preset `xtx-r2` (draft depth 3, dynamic spans, prompt chunk 1,024)
Static depth 3 lost prose at long context (-15% at 64K, -22% at 195K) while winning code and edits, so `dynspan.py` verifies 2 tokens instead of 4 while first drafts keep missing; depth 1 everywhere would give up +20-37% on code and edits.
Changes that pass kernel tests but have no end-to-end run (reduced draft head, `--sconv`) stay out: one passed its tests and still failed registration.

## 2026-11-22: The Loom translator gives chat requests temperature 1 when the client names none
Loom decodes greedily without a temperature, and greedy Inkling loops in its thinking: one Claude Code turn repeated six paragraphs 72 times until its 32,000-token cap. Claude Code, Hermes and Pi send none; both APIs and Inkling's GGUF say 1.
Replayed at 1, that turn ended in 1.3-2.3K tokens (4 of 4 runs). Cost: decode 92 vs 153 t/s on that 66K turn, since fewer drafts match a sampled token. An explicit temperature passes through; the experiments send 0.

## 2026-11-22: Inkling sees images: `kv8-r2v` adds Loom's image component to `kv8-r2`, with a Q8_0 projector
The text programs stay as they are (round 1/2 tools anchor on them); only `control.loom` (a per-message renderer for image requests) and `g_embed` change, so text output is byte-identical.
Q8_0 instead of F16 keeps the 196,608 context (F16 needs 0.64 GB, which does not fit at 195K); images are capped at 1,024 tokens to keep the encoder's workspace small.

## 2026-11-22: Inkling-2-Mini-Unbound v2 serves as its own profile `inkling-unbound`, not as the default
v2 changes only 120 Q8_0 attention tensors, so `tools/unbound.py` copies them into our unsloth file: same layout, no program change. It costs code decode (179 vs 208 t/s, drafter mismatch) and thinks longer (edit task 2/3 vs 3/3 at temperature 1), so `inkling` stays on `kv8-r2v` until the user picks.

## 2026-11-24: Several agents take turns on Inkling: lct parks each chat in host RAM through Loom's checkpoints
Profile `inkling` = `kv8-r3v` + preset `xtx-park` (204,800 tokens a chat, `max_sessions` 1, 32 checkpoint slots, prompt chunk 512) + `--pool_backing=elastic --weight_slab_bytes=32mib`; `parking.py` pins every finished turn and moves it to host RAM only when another chat takes the row.
Prompt chunk 512, not 1,024: at 1,024 restored chats corrupt on long follow-ups. No `--memory_bytes`: near its budget Loom hangs instead of refusing; the 204,800 limit keeps a chat below the measured ~227K crash.

## 2026-11-24: Exact top-k sampling (`tools/spec/topk.py`) is in the package; the Gumbel-coupled drafter is not
The fast search returns the same 64 candidates in the same order (seeded T=1 text byte-identical) at +29-48% T=1 decode. Coupling the drafter to the sampler's noise was exact but gained -0.6% to +2.1%: kept in `experiments/inkling-loom/sampling/`.


## 2026-11-24: No quality traded for speed; the Flash configs drop the tail skip, the 8-bit hyper-connection read and the thinking cap
The user, after Reddit's critique of greedy speed numbers and expert-tail skipping: no temperature-0 numbers, no tail skip, no other quality-for-speed hacks. The 2026-10-10 rule sat here and the 2026-11-17 one in the agent notes, yet `STRATA_ROUTE_TAIL_SKIP=7` (+3%) and `STRATA_HC_Q8=1` (+1-1.6%) reached the dual configs, so the rule is now in `AGENTS.md` too.
Every `Strata/strata-swift-*.json` sets both to `0` and `reasoning_budget_tokens` to `0` (ends the 2026-10-25 16K cap): the four served configs (rollback `*.before-noskip-2026-11-24`) and the test copies (`-mixb-base13`, `-mixb-r13*`, `-hybrid-iq4_xs-dual`). The Forseti rematch of Flash runs on them.

## 2026-11-24: Strata loads the patched ROCr again; inkling-unbound serves its own model id
An unpatched-ROCr abort ended a Forseti try, so the Strata configs point `lib_dirs` at `$LCT_HOME/rocr-7.2.4-fix/lib`, rebuilt by `engines/rocr/build.sh` (the `~/rocm` copy was deleted 2026-11-17).
`engines/loom/build.sh` gives `kv8-r3vu` the id `Inkling-2-Mini-Unbound`: Forseti keys a model by its name, so the two Inkling packages pooled. Its `install()` never replaced an output (`diff | grep -q` under pipefail); fixed, and `kv8-r3`/`kv8-r3v` then matched the recipe byte for byte.

## 2026-11-25: Loom runs without io_uring, so starting it needs no sudo
Loom's AMD driver pins 16 MiB of file-staging buffers through io_uring (8 × 2 MiB, fixed in hrx-system 0.2.0), past Linux's 8 MiB default. `backends/loom.py` gives Loom a seccomp filter that fails `io_uring_setup` with ENOSYS; its runtime then uses plain I/O and pins nothing.
Same speed, io_uring off vs on: code 170-188 vs 170-188 t/s, prose 140-144 vs 140-144, a 16K read 6.94 vs 6.95 s. Replaces the 2026-11-22 `sudo prlimit` at every start; system files stay untouched.

## 2026-11-25: A live turn carries its own pin; tool arguments keep non-ASCII as written
Loom reads a chat again from token 0 when its rendered history stops matching the row, and a pin held through that read is a second copy in VRAM: with Claude Code's `max_tokens` 32000 an agora chat at ~99K failed the model (reproduced at 107K, memory byte-identical). Now the live request sends its pin as `X-Loom-Checkpoint`: Loom answers 400 first, lct releases the pin, and the re-read fits (same tokens and speed on normal turns).
The re-reads came from `json.dumps` escaping "—" in tool arguments (0 of 5,117 tokens reused, vs 5,099 of 5,105 as written); `ensure_ascii=False` fixes it.

## 2026-11-25: A checkpoint call Loom drops goes again once; parking turns off only on a second drop
Loom closed four pin calls without an answer (and reset the DELETE right after) in one 20-minute window, then never again in 16 flows and 80 concurrent calls; Loom's source shows no clear cause. lct used to turn parking off for the server's life on the first drop.
Now `parking._call` sends a dropped call again after 0.5 s, and `_park` releases a pin that did not come back 201, since a dropped try may have pinned it and a forgotten pin holds VRAM.

## 2026-11-25: A turn cut by max_tokens releases its chat's pin, so a retry reads afresh
Loom failed again at 20:27: Claude Code retried a turn cut at 32,000 output tokens (85K row) with max_tokens 128,000; lct restored the chat's older pin (52K), and Loom kept the row's newer state beside the 181K reservation. A fresh read lets Loom drop the row first (near the 204,800 cap: peak 25.21 vs 25.35 GB, the gap being the cut output).
Rejected: restoring under a new session name (Loom still kept the row: 25.35 GB) and releasing the pin when a client leaves mid-stream (Loom then hung or reset the next pin call, 4 of 4 through lct).

## 2026-12-04: Qwen4-35B-A3B serves on Strata PR #7774 on the XTX: fp16 K/V, 2 slots of 256K, a 1M profile
The user asked for Strata-class speed and OK'd the unmerged PR: code 139-149 / prose 95-102 t/s vs llama.cpp's best 80 / 71 on both cards (kept as `qwen4-vk`). fp16 K/V (lossless) sits in pinned RAM, 5 GiB per 256K per slot, so 1M is its own one-slot profile.
`STRATA_PF_GEMM=0` and `STRATA_HIP_FAST_DEC=0`: on gfx1100 the first gives token 0 after long prompts, the second rejects every draft. Pictures get up to 1,024 tokens: the CPU default of 300 shrank a photo and misread its price.

## 2026-12-04: `qwen4` runs 4 slots, and its slots write for as long as each prompt chunk took
The user wants 3-4 agents at 200K+ at once: four 256K slots (44-53 / 38-46 t/s each with four writing) instead of two. One shared 1M pool for any number of chats is not in Strata (each slot's cache is fixed at start); building it is parked.
`STRATA_BATCH_DECODE_SHARE=1.0`: beside a 100K read three writers get 35-40 t/s instead of 18-19, the read 68 s instead of 73. `STRATA_PIPED_CONCURRENT=1` is for layer splits; on one GPU it slowed the writers to 12, so it is gone.

## 2026-12-04: Qwen4 runs a client's `medium` thinking as `high`
Qwen4's template takes only `xhigh`, `high`, `low` and `off`, and PR #7774 passed `medium` through: a 400 on every Claude Code request (its default effort). Patch `engines/strata/qwen4/patches/0001` moves a level the template lacks up to the next one it takes, never down.
Rejected: `medium` as `low` (less thinking than asked) and adding `medium` to the template (the model never saw it in training).

## 2026-12-05: `lct up` starts each server in its own systemd user scope
On 2026-12-04 a bug in Forseti's simulated `diff` (fixed there) filled RAM. The kernel killed Strata, the biggest process; Strata ran in `paseo.service`'s cgroup (`OOMPolicy=stop`), so systemd then stopped Paseo and every agent. In its own scope (`systemd-run --user --scope`: same PID, environment and log) a server's OOM kill or a Paseo restart ends only one side. Hosts without `systemd-run` (macOS) start as before.
Rejected: a transient service (systemd starts it: a new PID, no inherited environment or log file) and a fixed unit name (two `LCT_HOME`s serving one profile name would collide).

## 2026-12-05: `qwen4` runs Strata v0.2.26, lossless, with a 40K-token draft head
v0.2.26 merged PR #7774 and fixed gfx11 fast decode, so `STRATA_HIP_FAST_DEC` is back at its default (on). gfx11 also turns on 8-bit hyper-connection weights by default (lossy); the old config ran them, so the configs now set `STRATA_HC_Q8=0`. `--mtp-draft-vocab draft_vocab_en.bin`: drafts over 40,525 tokens (only acceptance changes).
Server, 4 slots: code 142-146, prose 101-102 t/s (lossless before: 130-133 / 86-96; lossy before: 134-141 / 96-99). Rejected: `STRATA_SPEC_COST=1` (cost-picked windows, 140-143 / 94-95); DFlash2 (Strata's drafter kernels refuse Qwen4's 16-head shape, and 8-row windows cost ~10 ms more than 4).

## 2026-12-05: Qwen4's drafter files leave out the token table and the head; `high` thinking stays `xhigh`
Patch 0002: `mtp_qwen4_rt.py` drops the drafter's copies of both (the engine reads the main model's, but uploaded the copies to VRAM): 1,031 MiB more expert cache, 5,364 slots instead of 4,945; same text replayed (`--spec-follow`), code 146.7 -> 151.4, prose 105.3 -> 111.7 t/s.
Patch 0001 now keeps a client's `high` at `xhigh`, as Strata's table sent it before v0.2.26 (whose own map sends `high`): never less thinking than before.

## 2026-12-05: `qwen4` and `qwen4-1m` use the 4070 as Strata's expert helper; `qwen4-xtx` keeps the XTX alone
Patch 0003 ports v0.2.9's helper (patches 23-33) to v0.2.26: the 4070 holds 3,917 experts the CPU ran. Server, 4 slots: code 139-170, prose 107-110 t/s (XTX alone 130-149 / 96-102). Replaying the greedy answer, 1 / 12 of 200 tokens differ (code / prose), as many as moving experts to the XTX (0 / 14): GPU vs CPU math.
Kept off: `STRATA_NV_PSUM` (prose -8% in generate mode); `STRATA_NV_EARLY` not tried. `qwen4-xtx` frees the 4070 for games. `build.sh` now needs `nvcc`.

## 2026-12-05: `qwen4` keeps kernel arguments in VRAM and drops the per-kernel cache flush (exact)
This board has no large BAR, so HIP leaves kernel arguments in host RAM and each kernel's first loads cross PCIe. `qwen4/kmirror.cpp` (`HSA_TOOLS_LIB`, `KMIRROR=1`) copies them to VRAM once. `qwen4/selfacq.cpp`, an LLVM pass in the build, makes each kernel clear its own caches at entry, so `KMIRROR_NOACQ=1` drops the command processor's flush before it.
Window hashes bitwise equal. Replayed prose 129 -> 148, server prose 122 -> 137 t/s.

## 2026-12-05: Qwen4's drafter runs on its own hardware queue, never on the verifier's pipe
The GPU puts each hardware queue on one of 4 command-processor pipes, by creation order. Two queues on one pipe that both feed chains of kernels run each kernel ~6x slower: in ~1 start of 3 the draft queue met the verifier's (prose -5%).
Patches 0004 and 0009 (`STRATA_MTP_OWNQ=1`): the drafter gets its own queue; at start the engine times both queues together and moves the draft queue if they share a pipe. Slot drafters keep plain streams.

## 2026-12-05: Qwen4's server runs cache hits in the device graph, with fewer launches (exact)
Patch 0004 lets `--batch` servers use `STRATA_VERIFY_DEVICE_HITS=1` with the 4070 (`STRATA_DEVHITS_HELPER=1`, `--pcie-frac 0`); 0005 (`STRATA_FFN_FUSE=3`, `STRATA_VERIFY_QDEDUP=1`) and 0006 (`STRATA_GR_FUSED=1`) merge small kernels. Upstream's `STRATA_FUSE_WAIT/HITS/CONVAB` and `STRATA_ROUTE_WIN` are on too.
All window-hash exact. Server prose 118 -> 122 for device hits; the merges ~+1-3%, within server noise.

## 2026-12-05: The 4070 helper reads its input in one pass, uses its own expert layout and returns one sum a token
Patch 0007: one-pass input copy and `STRATA_NV_EXP_MODE=8 STRATA_NV_EXP_GU_SMALL=3` (bitwise equal): exact, -0.35 ms a round. `STRATA_NV_PSUM=1` with patch 0008 (the router publishes the weights the sum needs): only the summation order changes, so it falls under the rounding rule.
Greedy replay: the top token differs at 9 of 201 positions (helper on vs psum), 14 for helper vs CPU. -0.2 ms a round.

## 2026-12-05: `qwen4` keeps 4 slots: 2 slots, a longer draft and no packed Q8 copy were no faster
`--batch 2` gave the expert cache 820 more XTX slots (6,130), but server prose and code ran at the same ms a round (11.4 / 12.2); the 4070's share fell only 29% -> 27%. The 4070's per-layer handoff (~63 µs, mostly fixed cost) is the limit, not VRAM.
Also flat in replayed prose: `--spec 5/6`, `--spec-min-p 0.3`, `STRATA_Q8_PACKED=0` with its 1,275 MiB given to the cache.

## 2026-12-05: `qwen4` runs 2 slots, a 16 GiB saved-chat cache and the cache's SSD tier
Each slot pins 5 GiB of RAM for a 256K chat at start. On 4 slots with 6 chats in use (an agent + 3 subagents, another agent, side calls), RAM ran out: 23 saved chats were dropped and read again (~2 min per 100K), as the engine's start warning said ("only 3 slots would keep 8 GiB free").
2 slots free 10 GiB for `--conversation-cache-mib 16384` (~600K tokens); `--conversation-spill-dir` turns on the SSD tier (upstream's default, off here because the pack is not under `<data>/packs`): chats RAM cannot hold go to disk, not away. Same tokens; one user runs as fast (entry above). The user's call; supersedes "keeps 4 slots".

## 2026-12-05: `qwen4`'s saved-chat RAM tier is 8 GiB, not 16
Reading a chat back from the SSD tier needs its size + 2,560 MiB of free RAM, and the engine does not move RAM chats out first. With 16 GiB of RAM chats ~4.4 GiB stayed free: 2 of 3 read-backs failed and those chats were read again in full (94-141 s).
8 GiB leaves ~12 GiB free, so any 256K chat (~7 GiB) reads back (131K took 2.4 s). More chats wait on the SSD; same tokens. The user's call.

## 2026-12-09: `qwen4` drafts with Qwen's 2026-12-07 draft layer at `--spec-min-p 0.6`
Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (main weights unchanged) as `mtp-lean-dec7/` (`build.sh`). Server, 6 runs each, temperature 1: code median 227 -> 258 t/s, prose 152 -> 150 (flat). Drafting sets only how many tokens a round checks, never which is sampled.
0.6, not 0.5: the new layer drafts longer and on prose each extra checked row costs ~1.6 ms; replayed prose 0.5 / 0.6 / 0.7 = 160 / 168 / 165, code the same at 0.5 and 0.6. Rollback: `mtp-lean` at 0.5.

## 2026-12-09: `qwen4` fuses attention-half launches (`STRATA_ATTN_FUSE=63`) and reads the n-gram table into RAM
Patches 0010-0011 (engine `bd3cae5c19f6`): QSA layers 24+T -> 11 launches, GDN layers 6-7 -> 5; window hashes bitwise equal. Server, 6 runs each, temperature 1: code median 257 -> 266 t/s, prose 148 -> 152; replayed prose 166 -> 174.
`--ple-io ram` reads the 20.3 GiB table in at start (~38 s cold; not locked, so reclaimable): sampled prose 154 -> 161 t/s on a cold page cache. The 2026-10-14 "mmap, not ram" was a stack with an 18 GB side model; `local-qwen4` is qwen4 + embed.

## 2026-12-10: `qwen4`'s launch hook leaves HIP's own VRAM kernel arguments in place (ReBAR)
With ReBAR on, HIP 7.2.4 puts graph kernel arguments in VRAM, and the old `kmirror` read every packet's through the BAR: server prose 169 -> 98 t/s. `kmirror.cpp` now skips VRAM arguments and keeps the acquire only on each address's first packet.
Window hashes bitwise equal to the pre-ReBAR build. An AQL ring in VRAM (`HSA_ALLOCATE_QUEUE_DEV_MEM=1`) gave nothing.

## 2026-12-10: `qwen4` hands the 4070 its layers without the host and reads HC weights as the file's Q8_0
Patches 0012-0017 (engine `27ea011c5477`): `STRATA_NV_DIRECT=1`, `STRATA_FFNX=7` (bitwise equal); `STRATA_HC_Q8=1 STRATA_HC_Q8_FUSED=1` reads the GGUF's own Q8_0 HC blocks (the 12-05 "lossy" label was wrong: the pack's BF16 copy is their rounding).
Server, 5 runs, temperature 1, ReBAR: prose 168.8 -> 187.7, code 271.0 -> 302.3, edit 361.6 -> 387.0 t/s.

## 2026-12-10: `qwen4` reads prompts ~2.5x faster (patches 0018-0019, a hipBLASLt table)
Q6_K experts on the FP16 matrix-core kernel, fp16-KV prompt attention (`STRATA_PA_F16KV=1`), Qwen4-shape GEMM table (engine `40c5b4700d3d`): 4K 1,766 -> 4,400, 64K 1,876 -> 4,982 tok/s; decode 188 / 304 / 387.
Rounding-level: teacher-forced 5,000 tokens after 4K prompts, PPL within 1 SE of an FP16-expert reference; the live engine's own path and placement changes move it as much (`tmp/scratch/qwen4-prefill/results.txt`).

## 2026-12-10: `qwen4` reads prompts in 16K chunks
`--prefill 16384` (was 4096): reads 4K 4,400 -> 5,000, 64K 4,982 -> 5,760, 197K in 38 s; each request still borrows only the slots its own prompt needs.
Decode the same over 2+2 fresh servers (prose 185-191, code 298-305, edit 375-383 t/s either way), 876 MiB VRAM left at a 197K read. The live prompt path is bitwise chunk-invariant.

## 2026-12-10: `qwen4` picks experts and samples with fewer launches (patches 0020-0021)
`STRATA_ROUTER_E256=1` (one-block 256-expert top-k), `STRATA_ARGMAX_ROWS=1` and `STRATA_EARLY_SAMPLE=1`, engine `37338da048cd`: window hashes bitwise equal to `40c5b4700d3d`.
Replayed prose 196.8 -> 198.6 / 200.2 t/s; server A/B of the two sampling switches: prose +1.7%, code and edit within noise.

## 2026-12-11: `local-qwen4-abl` serves SC117's abliterated UD-Q6_K_XL instead of stock Qwen4
The user asked for an uncensored Qwen4 of the same quality. SC117 edits only 78 tensors of our exact Unsloth file (ΔPPL +0.24%, refusals 97-99% -> 5-10% soft, maker's numbers); most-downloaded abliterated build, good r/LocalLLaMA reports.
Rejected: Unbound v1.2 (a fine-tune, reported weaker at coding), Heretic V2 (GPQA -4 pp), plain-Q6_K builds (not our quant). Stock `qwen4` kept as the fallback.

## 2026-12-12: Qwen4 closes a looping thinking early (`reasoning_loop_recovery: "wrap"`, patch 0022; the user OK'd)
Qwen4 loops before acting on any engine (r/LocalLLaMA: Q8 llama.cpp, FP8 vLLM). It ran to the 24K answer-room wrap-up; "wrap" gives the same wrap-up once 70% of recent reasoning words repeat. Sampling unchanged; non-looping turns identical.
Rejected: presence/repeat penalty or DRY (changes every token; the card warns of language mixing), thinking caps, lower effort, Strata's "stop"/"recover" (cut reply; penalty 1.5) and its 0.25 level (fired on 20 of 1,067 reworded drafts).

## 2026-12-13: `local-qwen4-swift-abl` serves Swift-Qwen4 LiberShift at our UD-Q6_K_XL recipe instead of `qwen4-abl`
The user asked for the best model. Full Forseti board (25 tasks x 2): 82% ±7 fully solved (basic 100, standard 95, hard 50) vs stock Qwen4's pooled 81% ±3, with 32K vs 45K tokens per correct result (Swift thinks less). Same engine and speed (code 277, prose 204 t/s).
File: ukisai's Swift Q6_K_XL with LiberShift's 120 edited tensors (all `ffn_down*`, attention out) grafted at the same types (`qwen4/swift_abl_graft.py`, sha-checked); LiberShift's own Q6_K drops attention and shared experts to Q6_K. `qwen4-abl` (no full board) stays as rollback.

## 2026-12-19: serve Muse Glimmer 1.5 INT4 with FP16 KV for the trial
The user approved the trained hybrid Q4_1/F16 cache test. At 200K it gave 67/50/128 t/s code/prose/edit, versus FP16 68/75 code/prose and recall 3/3. Serve the full official INT4 target and drafter, 256K, b13467 Vulkan, four exact probabilistic drafts; 150 prose and Q8 quality comparison remain open.

## 2026-12-19: serve Muse r563 with Q8 DFlash2 and full F16 cache
Original Meta INT4 target unchanged, 262K, exact probabilistic verification with a trained full block and five proposals. Validated cold 200K 752 vs original Vulkan 523, code79/edit123, comparable prose 51–60 vs Vulkan54–63, recall3/3.
`muse-glimmer15-vk` stays as rollback. Loom text pilot read915/prose78 at 200K, full tool interface and deep recall pending. Native official ROCm test pending.

## 2026-12-19: retain the tested RDNA profile after the official native ROCm trial
Meta Muse Inference rc4 with the correct 1.5 tokenizer, official native INT4/PTN and trained hybrid KV loaded 262K. At T=1 its short prose was 31 and 32K read751/prose41.
The original validated r563 F16/Q8 profile was restored on port6868. Reproducible temporary test downloads were freed after rejecting the trial.

## 2026-12-19: Muse uses the width-specific QAD verifier and seven drafts
Original INT4/F16/Q8 model format and exact T=1 sampler; matrix gate 30/30, 200K recall3/3, matched logits 9/9. Fresh read759, reasoning median57, visible41, code73, edit143 vs prior752/55/44/79/123.
Keep `-ub 2048`, seven proposals for balanced cached results and edit gains. Cap15, hipBLASLt and 4096 batch trials rejected for general serving.

## 2026-12-19: Serve Glimmer Turbo's RDNA3 port with the official INT4 draft
`engines/llama.cpp/muse-turbo/build.sh` rebuilds the pinned source and HIP patch. F16 cache, FP16 verification, exact probabilistic tree32, trained K16 and ub2048. Clean 200K read728, median reasoning74/visible49.5, code82/edit127 (saved-context edit275); recall3/3, top1 9/9 KL .000379 and tool call pass.
Adopt for faster prose and strong edit/coding acceptance. K32 fused, wider trees, Q8 draft and ub4096 were screened. The r563 rollback remains available. Cold prefill is 4% slower, and 200K visible prose is under the 150 target.

## 2026-12-19: Muse computes cold prompts concurrently on the XTX and 4070
`build.sh prefill` builds the exact FP16 matrix/attention kernels and the temporary replica, 52% CUDA at ub1536, two pinned-copy slots, draft tail guards. Keep target and KV precision, release replica before decoding. Live cold read1,509 vs728 t/s (2.07×), logits9/9 KL .000355, recall3/3.
The 43% split and serial fallback were slower. `muse-glimmer15-turbo` keeps the prior single-GPU build. Visible prose remains around50 t/s at200K.

## 2026-12-20: Muse keeps 1 slot with a 24 GiB prompt cache (`--cache-ram 24576`) for 4 agents
A saved 262K chat is ~7 GiB (13 full-attention layers x 13 KB a token + up to 32 x 118 MiB checkpoints), so 3 waiting chats fit and switches restore in seconds instead of re-reading. A second slot does not fit in VRAM.

## 2026-12-20: Muse uses faster narrow verification and compact prefill masks
`build.sh next` serves unchanged official INT4 weights/F16 KV, adaptive CUDA split, ub3072, larger SWA ring. 200K read1646 vs1509, reasoning92/72, code87/edit295, logits9/9 KL .000367, recall3/3.
Mixed FFN and two-pass/gated/calibrated drafting tested. Keep them off for prose. Matched long visible 43/50 vs old48/49, shorter fast-verifier mean53. `muse-glimmer15-prefill` is rollback.

## 2026-12-20: Keep two Muse profiles
The user removed the older `muse-glimmer15-turbo`, `-r563` and `-vk` profiles. Keep `muse-glimmer15` and its proven `muse-glimmer15-prefill` rollback.

## 2026-12-20: One preferred profile per other model family
Keep `swift-qwen`, `birbot-a3b`, `strata-swift-flash-next`, `ornith-vk`, `inkling`, `qwen4-swift-abl`, `embed`, `h2o-lightning` and `video`. The user kept the best measured configuration of each family.
Retire the alternative profiles and their stacks. `local` now contains Swift and embeddings. The two Muse profiles remain as selected above.

## 2026-12-21: Trial Mistral 5 Nano on Valinor
Native MXFP4 experts, Q8_0 trunk (Loom conversion, KL .00155 vs FP8-grid reference), F16 KV, DFlash2, no expert skips. `engines/llama.cpp/valinor/build.sh` pins upstream.
T=1: 33K read2036 and fresh prose80, 209K read1302/recall3/3. Maya mixed and single, native Strata GGUF slower on prefill. User asked to keep the best trial on.

## 2026-12-21: Pyroclast as a second Nano engine
Pin Linux AVX2 `34538c2` on gfx1100 with the existing native MXFP4/Q8_0 target and Unsloth MTP. Profile `mistral-nano-pyroclast` uses F16 KV at 262K and keeps Valinor available.
The server patch sets Mistral's recommended sampling, accepts client reasoning effort and advertises the context. Bind loopback and the explicit Tailscale IP to retain the existing local API and host checks.

- **Pyroclast Live uses its read-only `/stats` endpoint for in-flight decode counters.** (2026-12-22) Its log prints only completed request summaries, so log parsing alone cannot show live TPS. Other request lanes remain log-only; no engine rebuild is needed.

## 2026-12-24: Pyroclast 0.5.7 for Nano
Pin `60a32c6` for faster generation. Keep the local listener alongside the configured tailnet address, the model alias, context metadata and Mistral defaults.
Three seeds at T=1 on the XTX gave median 190.8→195.6 tokens/s for short code and 148.6→153.2 for the first 256 reasoning tokens. Prior build saved in `tmp/pyroclast-update/old-*`.

## 2026-12-25: Glimmer keeps shared chats and verifies prompt copies
`build.sh next` pins Turbo `bbd3cb71` chat patch and adds `prompt-lookup.patch`. Profile flags `GLIMMER_CHAT_CACHE=1` and `SPEC_TREE_LOOKUP=1` preserve target sampling and F16 KV.
Three alternating chats with short replies 105→36.5 s, type rename 496→643 t/s. Keep original tree growth and attention because neither alternative improved total time.

## 2026-12-25 — Glimmer cold prefill
Use `cold-prefill.patch` in `build.sh next`, 28 CUDA layers at most and 2,048 tokens per physical batch. Transpose F16 values once and keep a full draft window at the first terminal checkpoint.
Cold 64K rose from 1,797 to 2,085–2,133 t/s, 200K from 1,651 to 1,835. All 74 top tokens matched. Keep full attention and the original precision.

## 2026-12-26 — Four Nano agents
Pin Pyroclast 0.6.1 at `ffb1d4a9` with `--slots 4`. Four short coding requests at temperature 1 finished in 7.03 s instead of 13.54 s. Slots share GPU memory.
Keep the same model, draft, API alias, effort and listeners. Use per-slot counters in Live because the total combines all agents.

## 2026-12-26 — Glimmer short chat headers
Replay at most one microbatch when a long prompt qualifies for dual-GPU processing. Keeping 145 header tokens disabled the 4070 and doubled time to first token at 200K.
Keep longer matches. Follow-ups read 23 tokens at both 64K and 200K.

## 2026-12-26 — Nano at maximum supported concurrency
Use `--slots 16` for Nano. Six requests per GPU pass gave the best short throughput (340 t/s). The engine rotates larger groups and queues excess requests.
All 16 shared 33K chats returned their own identifiers with 35.5 GiB system RAM available. Keep the 4 GiB GPU reserve and 262K per-chat limit.

## 2026-12-26 — Prioritize each Nano stream over combined throughput
Use `--slots 1 --park 20` to queue other clients and retain long chats in RAM. Reading 228K during a 209K answer cut generation to 32.5 t/s with two slots. One slot gave 128 and 135 t/s.
Measure the slowest active reply at 200K+ and report queue delay separately. Short bursts and shared prompts missed this slowdown.

- **Keep `lct tui` focused on serving and monitoring.** (2026-12-26) The user removed Download, Benchmark and Video. ComfyUI profiles and stacks containing them stay in the file and outside the UI.
Serve uses filled panes and a mint focus bar. Live uses the same palette and prioritizes active requests in small terminals. See `llamacpp_tuner/tui_live.py`.

- **Use Kanagawa Dragon with neutral dark surfaces in both TUI views.** (2026-12-26) Without truecolor, Rich mapped the blue-black backgrounds to 16 and 17. Kitty on the Mac renders both as tan.
Check actual terminal output with `env -u COLORTERM -u NO_COLOR TERM=xterm-256color lct tui`. The background and panels should use 233 and 234.

- **Use Sumi and the terminal background.** (2026-12-26) The user wants Hopus Sumi colors and transparency. Use `ansi_default` on both pages so Kitty controls opacity. This replaces the Dragon palette and filled panels.
Serve shows one row per profile. Open members and settings with Tab and output with o. Serve and Live share request counters and graphs.

## 2026-12-26 — Tune Nano without changing target sampling
Use `nano.patch` and `--reserve 2 --bar 0.42 --memory 64 --swaps 24`. More resident experts, shared random draws for draft and target, and eight waves per dense prompt tile improved matched runs.
Keep full target scoring, FP16 KV and temperature 1. The 4090 uses different precision and benchmarks conversation at 0.6. See `engines/pyroclast/README.md`.

## 2026-12-27 — Keep INT8 activation experiments outside the live Nano build
Dense INT8 inputs cut sampled decode by 4% and prompt throughput by 19% at 208K. All modes passed the seven checks. Use `experiments/benchmarks/agent.py` and compare at fixed task weights.
Keep the deployed precision and exact draft checks. The short logit sample cannot establish equal quality. See `docs/nano-int8-research.md`.

## 2026-12-28 — Separate GPU monitoring from the video memory check
Serve and Live use native text and show each AMD and NVIDIA card separately. Poll devices off the UI thread and sample before first paint so rows stay under the pointer.
Keep `servers.system()` on the first AMD card for the video memory check. Adding free memory across cards would overstate what fits.

## 2026-12-28 — Show server load separately from the profile being browsed
Serve keeps the busiest model visible and charts completed replies. Live charts seconds. A failed Pyroclast poll clears active counters until the next sample.
Pyroclast's multi-slot read timer includes queue time. Only show read speed for single-slot summaries. Label derived request times with a tilde.

## 2026-12-28 — Reserve color for readings and state
The user disliked the Sumi rendering. Noir keeps the terminal background, uses neutral titles, and gives telemetry and server state different colors. The replacement palette is a design choice pending feedback.

## 2026-12-28 — Let the chart follow the server named above it
Serve plots completed replies from the busiest server, so history stays useful when idle. Space gives that room back to the library. Live tracks seconds across servers.
Only completed Pyroclast logs report fresh tokens as `read`. The in-flight counter includes cached tokens. A restored conversation uses the same final counters.

## 2026-12-28 — One Muse Glimmer profile: `muse-glimmer15` (`build.sh next`)
`muse-glimmer15-prefill` removed. `next` is the prefill build plus fast verify, compact prefill, chat cache and prompt lookup: 200K read 1,646 vs 1,509 t/s, reasoning 92/72, code 87/edit 295 (12-20), later 64K 2,085–2,133 and 200K 1,835 t/s with shared-chat gains. Keep the `prefill` build mode in `build.sh` only as `next`'s base; no profile points at it. Supersedes 2026-12-20 "Keep two Muse profiles".

## 2026-12-28 — Keep personal launch settings outside version control
`examples/7900-xtx.toml` holds the build recipes with loopback addresses. A checkout uses ignored `profiles.toml`, an install keeps `aliases.toml`, and `LCT_PROFILES` selects another file. Lock edits and replace atomically so concurrent agents keep each other’s profiles.

## 2026-12-28 — Run external servers through one command backend
Pass explicit arguments without a shell. Probe the local TCP port because engines have different logs. Use a registered module for native option mapping or installation. psutil provides process identity and CPU/RAM counters without requiring Linux procfs.

## 2026-12-28 — Start the profile that passed validation
CLI and TUI share the parser in `serve.py`. The detached wrapper reads its arguments from standard input so an edit during startup cannot change the command. A digest lets `up` detect a changed profile without storing argument values in the state file.

## 2026-12-28 — Verify the command owns its listener
Another process can claim a free port during model loading. Check the launched process and its workers after connecting. Fail if ownership cannot be verified. Leave model health checks to the API client.

## 2026-12-28 — Load guidance by task
Keep `AGENTS.md` as a short index. Each skill works when copied with its references. Contributors search only relevant plan and decision entries so ordinary launches avoid loading project history.

## 2026-12-28: Compare exact builds and separate evidence from trial order

- The API, terminal and browser export share one Python ranking implementation. Preserve per-task outcomes so comparison survives a snapshot. Keep unverified community claims and private submissions out of public ranks.
- The board pins each weight set and engine separately. A quant label alone cannot establish quality. Only the bundled catalog can supply downloads. Verify every file before offering a new loopback profile.
- Boards is the third terminal tab. The collector and web API are separate optional services. Local clients need neither for an offline recommendation. See [the methodology](docs/boards.md).

## 2026-12-29: Require task evidence before recommending a local build

- Reserve reply space per agent. An input filling the model window cannot generate a response. Offer a shorter input explicitly and keep the requested performance targets.
- Keep the pick empty without measured evidence. One trusted failure can veto a claim. Positive grades require the same task and seed set on independent machines using the active devices.
- Keep published model comparisons, traffic scenarios and speed transfers in the trial list. Each can guide a test. None can verify a quant or meet a speed requirement.

## 2026-12-29: Surface current models without awarding untested wins

- Use within-study peer comparisons to select trials. Keep conflicts mixed, absent scores unknown and each peer counted once. Show a newer direct challenger or an untested recent option when available.
- Keep quant-label references distinct from exact local measurements. Report intervals, effort and provisional status. Discovery checks for changes without replacing reviewed weight pins.
- Keep portable builds separate from hardware-specific recipes. Show verified host-mapped lookup shards separately from dedicated GPU memory and include them in download size.

## 2026-12-31 — Reuse the existing prompt work on both engines

- Glimmer reuses both GPUs for at least 16K fresh tokens after a cached prefix. Keep the target verifier on the XTX. Changing byte unpacking improved visible prose without changing the tree.
- Use Pyroclast `dc4991cf` to protect long follow-ups. Keep one extra state near the end of a single-slot Nano document to avoid rereading the last chunk for a different question.
- Keep Nano on the XTX and CPU. The 0.7.1 test with PR 167 gained only 1% cold and 4.9% on fixed-mix generation. [Trials](docs/dual-gpu-dec31-research.md).

## 2026-12-31 — Check the experiment before expanding it

- Resolve the Glimmer SDK directory before CMake. Two links to one compiler otherwise invalidate the build cache. Keep the exact source comparison.
- Check Nano allocation before submitting work and checkpoint reuse only on builds that promise it. Preserve failed agent results and compare wall time only at matching depths and cache counts.
- Grade uncapped staggered replies at depth. Overlapping requests can queue on one slot. Report stream overlap separately.
