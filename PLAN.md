# Plan

One line per task, ordered. Top unchecked line is next. `[ ]` open · `[~]` in progress · `[x]` done.
Each line carries its own done-check. A task too big for one session gets split before it is started.

## Now
- [x] **Reduce tuning overhead.** Verified CMake reuse through two SDK links, Nano readiness and checkpoint checks, failed grades and staggered streams with saved runs and isolated fixtures.
- [x] **Measure Glimmer and Nano on the XTX and 4070.** Glimmer appended 32K in 19.0 vs 29.6 s, deep prose 48→52 t/s. Nano six changed questions 17.82→6.53 s, 9/9 answers matched. [Results](docs/dual-gpu-dec31-research.md).
- [x] **Refresh model quality and coverage.** Checked 188 Hub files across 42 pins, 23 model studies and 36 quant references. Verified 2,268 configurations and 324 API comparisons plus mobile, terminal, static and installed clients.

- [x] **Separate fit, trial priority and recommendation.** Reserved reply space and required matched performance evidence. Verified 1,620 configurations across nine hardware setups, four tasks, three agent counts, five depths and three rates. Checked API, terminal, CLI, web and static export.

- [x] **Local model leaderboards.** Verified the board API, offline client, terminal, web, pinned install, private Reddit feed and static export. See `docs/boards.md` and `llamacpp_tuner/boards/site/board-validation.txt`. No independent winner yet.

- [x] **Reduce agent context.** Root guide and launch skill fell from 2,479 to 627 tokens with o200k_base. Verified an isolated launch and stop.

- [x] **Make the first run easy to follow.** Verified the short README, two terminal GIFs, usage and design guides, agent instructions, command examples and local links.

- [x] **Review lct independently for users and agents.** Reproduced launch, setup, editing and streaming failures in isolated copies. Verified a clean wheel, two live CPU servers and all four checks.

- [x] **Make lct portable for users and agents.** Separate machine recipes from private profiles, validate config, expose CLI discovery, support external engines and portable process tracking, refresh skills and docs. Verify a fresh wheel, local stack lifecycle, failure paths and all checks.

- [x] **Give LCT a visual generation overview.** Verified throughput history, prompt reuse and Space in the terminal and tests.

- [x] **Refine TUI contrast.** Compared three palettes and verified terminal background handling in 256-color mode.

- [x] **Prioritize running sessions and expose queue, prompt and completion metrics.** Verified host and simulated layouts, plus stats outages and recovery.

- [x] **Redesign the TUI for scanning and mixed GPUs.** Verified both host GPUs, exact search and layouts from 40×24 to 142×48.

- [x] **Benchmark sampled agent workloads and test INT8 activations.** All four modes passed 7/7 at 208K. Keep the original engine. Dense INT8 decode fell 4%, prefill fell 19%. See `docs/nano-int8-research.md`.

- [ ] **Close the remaining Nano gap to 210 tokens/s.** At temperature 1 measure time per pass and tokens per pass on the same conversation and prose. Keep full precision and exact verification.

- [x] **Tune Nano decode and prefill on the XTX.** At temperature 1, conversation 154 → 162 tokens/s, prose 155 → 160, research at 209K 122 → 132. Verified 576 tokens and both listeners.

- [x] **Rebuild Serve around active servers and a flat library.** Verified Sumi colors, terminal background, filtering, logs, settings and Live metrics.

- [x] **Restore readable Mac terminal colors.** Verified Serve and Live output in 256-color and truecolor modes against the Mac Kitty palette.

- [x] **Redesign lct tui for serving and live monitoring.** Verified keyboard and mouse controls, filtering, compact layouts and detached servers.

- [x] **Protect Nano generation speed at 200K+.** One active slot, 20 GiB parked chats. All 14 measured streams averaged 120–136 t/s. Queue delays reached 327 s.

- [x] **Maximize Nano concurrency.** 16 slots, up to six per GPU pass. All 20 burst requests finished. 16 shared 33K prompts passed isolation and both APIs stayed healthy.

- [x] **Enable four Nano agents and restore dual-GPU Glimmer reads after tiny cache hits.** Nano 151→291 combined t/s. Glimmer 200K first token 222→111 s. Reuse and both listeners passed.

- [x] **Speed up cold Glimmer prefill.** 64K 1,797→2,085–2,133 t/s, 200K 1,651→1,835. Top tokens 74/74, recall 3/3 and checkpoint reuse passed.

- [x] **Test Glimmer agent throughput.** Shared cache 105→36.5 s across short replies, 143→74.6 s with a 512-token chat budget. Prompt lookup rename 496→643 t/s. Keep original attention and tree growth.

- [x] **Update Nano to Pyroclast 0.5.7.** `60a32c6` serves both addresses. Tool calls and streaming passed. T=1 short code 191→196 t/s, max reasoning 149→153.
- [x] **Set up Pyroclast for Nano.** `mistral-nano-pyroclast` (Linux AVX2, 34538c2) loaded 262K F16, native target/MTP. Chat, streaming, tool follow-up, max effort and both API addresses passed; drafted/undrafted 32/32 at T=0/.7/1. Glimmer restored.

- [x] **Show Nano Pyroclast in the TUI Live view.** Parses Pyroclast summaries and polls read-only `/stats` for live TPS; done when the real `mistral-nano-pyroclast` Live page shows lanes, TPS, recent requests and expert-VRAM data, with tests/lint/types green.
- [x] **Mistral 5 Nano native-MXFP4 engine trial.** Valinor 33K read2036, fresh prose94/80, 209K read1302/recall3/3. Compared Maya both mixed GPU directions and XTX alone, and Strata native GGUF. Keep Valinor live for the trial, no changes to upstream kernels.

### Muse Glimmer 1.5 30B (`docs/muse-glimmer15-research.md`)

- [x] **Try Pyroclast 0.5.4 for Glimmer.** Official INT4/F16 262K, same 64/64 at three temperatures, tools and recall3/3; T1 visible short code245–262 vs223–231, 200K prose33–36 vs43–50, cold683 vs1650. Keep Glimmer Turbo for long contexts.
- [x] **Muse cold prefill 2× at 200K.** Done 2026-12-19: `build.sh prefill` builds wide FP16 matrix/attention, exact draft window and concurrent GPU pipeline. Live 204,747 cold tokens at 1,509 t/s (2.07×), full F16 KV, replica released at handoff, logits9/9/recall3/3.
- [~] **Muse Glimmer 1.5 INT4 with 200K+ context, prose above 150 t/s.** `build.sh next` serves official INT4/F16, tree32, 262K. Cold 200K1646 vs1509, reasoning92/72, code87/edit295; visible long43/50 vs matched48/49 (short 53 mean). Mixed FFN and two-pass/gated refinement tested and slower on prose. Remaining: better conditional drafter and target verifier (46 ms target+inject, ~2–3 prose tokens per step). Done when 150 visible prose at T=1 and 200K with native release quality.

### Qwen4-35B-A3B (released 2026-12-03; `docs/qwen4-research.md`)

- [x] **Qwen4-35B-A3B, fast, several slots, longest context.** Done 2026-12-04: profile `qwen4` = Strata PR #7774 on the XTX (4 slots x 256K, images; `engines/strata/qwen4/build.sh` rebuilds it from scratch in ~2 min), `qwen4-1m` (one slot x 1M), `qwen4-vk` (llama.cpp b12974 on both GPUs, the fallback; replaces the planned `qwen4-xtx`). Short, two-user and 100K/200K/418K speed and recall (3/3) measured at temperature 1.
- [x] **Qwen4 faster, lossless.** Done 2026-12-05: Strata v0.2.26 (fixes `STRATA_HIP_FAST_DEC`), `STRATA_HC_Q8=0` (the gfx11 default was lossy), a 40K-token draft head, lean drafter files (patch 0002), the 4070 helper (below): server code 130-133 -> 139-170, prose 86-96 -> 107-110 t/s. Rejected: `STRATA_SPEC_COST`, coupled drafts, DFlash2. Flat: `--spec-min-p` 0.3-0.4 (+1%, noise).
- [ ] **Fix Strata's `STRATA_PF_GEMM` on gfx1100** (token 0 after long prompts; the configs turn it off). Done when it gives the same tokens as with it off and prompt reads are measured. Reporting upstream needs the user's OK.
- [x] **Qwen4 prose to 130 t/s.** Done 2026-12-05 night (the user: lossless only, 4-bit rejected for quality): patches 0004-0009 + `kmirror`/`selfacq` (the launch path): server prose 107-110 -> 142-146, code 139-170 -> 215-226 (`docs/qwen4-research.md`, "Speed round 3").
- [x] **Qwen's 2026-12-07 draft layer.** Done 2026-12-09: `mtp-lean-dec7` + `--spec-min-p 0.6`: server code 227 -> 258 t/s, prose 152 -> 150 (flat), lossless (`docs/qwen4-research.md`, "Speed round 4").
- [~] **Qwen4 prose 2x, lossless** (the user's goal 2026-12-09: server prose ~150 -> 300 at temperature 1, quality "same or very close to Q6"). Done so far: patches 0010-0011 + `--ple-io ram` (server prose 148 -> 152, code 257 -> 266). 2026-12-10 (ReBAR on): kmirror fix + patches 0012-0017: prose 188, code 302, edit 387 (`tmp/scratch/qwen4-deep/CAMPAIGN-REBAR.md`). Next: the 4070 handoff without the host thread (branch `nvdirect`), a fast hyper-connection read (`hcread`), then the XTX's own expert half (shared expert, cached experts, combine). Live state: `tmp/scratch/qwen4-deep/CAMPAIGN-2X.md`. Done when server prose reaches 300 t/s with window hashes equal.
- [x] **Qwen4 4-bit experts.** Settled 2026-12-09 by the user's bar ("same or very close to Q6"): UD-IQ4_XS vs our UD-Q6_K_XL measures KL 0.044-0.069, same top token 90-93% (`docs/qwen4-research.md`, "Speed round 5"). Not adopted.
- [x] **Retire `qwen4-1m` and `qwen4-xtx` profiles.** Done 2026-12-20: user chose one preferred Qwen4 profile, `qwen4-swift-abl`.
- [~] **Qwen4: SSD read-backs fail on low RAM** (12-05: 2 of 3; the engine wants the chat's size + 2,560 MiB free and does not move RAM chats out first). `--conversation-cache-mib 8192` since 12-05 19:39 (~12 GiB free, any 256K chat fits); done when `tmp/strata/src-qwen4/strata-qwen4.log` shows read-backs and no `could not read ... back` under real use.
- [ ] **Qwen4: `answer_room` caps thinking at 24K of max_tokens 32K** (Strata 0.1.45 default; `AGENTS.md` forbids thinking caps; ~2 of 402 replies hit it 12-04/05). The user decides: `"answer_room": false` in `engines/strata/qwen4/strata-qwen4.json` + a restart, or keep it with a `DECISIONS.md` line.
- [x] **Qwen4 thinking loops** ("Making the call. Outputting." until the 24K wrap-up). Done 2026-12-12: patch 0022 `reasoning_loop_recovery: "wrap"` (coverage >= 0.70) in all four qwen4 configs, engine `ed2d95027d61`; replay of ~3,200 PC+Mac turns: 46 fire, ~43 real loops.
- [ ] **Qwen4: one cache pool shared by any number of chats** (parked by the user 2026-12-04; "later" again 12-05: est. 1 day for slots on demand, 2-4 more for one 1M pool). Today each slot's cache is fixed at start (`--batch 2` since 12-05 evening, 256K and 5 GiB of pinned RAM each). Pages of one ~1M pinned pool, handed out as chats grow, oldest idle chat out when full, slots made on demand; the RAM copy is used in ~90 places in 9 engine files. Done when 1-4 agents at 200K+ share one 1M pool with tokens equal to today's engine.
- [x] **Qwen4 with the 4070 as Strata's expert helper.** Done 2026-12-05: patch 0003 (v0.2.9's 23-33 ported); `qwen4` and `qwen4-1m` use it: server code 139-170, prose 107-110 vs the XTX alone 130-149 / 96-102; tokens move only as much as a CPU-to-XTX placement change; `qwen4-xtx` keeps the XTX alone for gaming.
- [ ] **Qwen4 on the RDNA llama.cpp patch set** (`stew675/llama-cpp-rdna-boosts` r420, HIP, has qwen4exp kernels). Needs the user's OK to build it. Done when Qwen4 on it is measured against the stock Strata configuration.

- [x] **Reproducible repo.** Engine changes, run configs and profiles move from `tmp/` and unpushed branches into `engines/`, `profiles.toml` and `experiments/`; engines become `llamacpp_tuner/backends/` (`docs/architecture.md`). Done 2026-11-22: Strata rebuilt from v0.2.9 + 33 patches (tree = live source), Loom byte-identical, llama.cpp/ROCr pinned; 150 tests; `embed` restarted through the new code; isolated review's 10 findings fixed. `inkling`'s restart through the new code is left to the session benchmarking the XTX.
- [x] **Publish the Strata drafter.** Done 2026-11-22: `illusion7/strata-flash-next-mtp-sd2` at `28526684` with both licenses and NOTICE (`engines/strata/publish-drafter.sh`); a fresh token-free download of the 4 files matches the local sha256; the pinned command is in `engines/strata/README.md`.

### Two GPUs: the 4070 as the XTX engine's expert helper (branch `feat/dual-gpu-helper`; engine `opt12/nvhelper`)

- [x] **A CUDA helper for the HIP engine.** Strata's `--expert-cache-device1` on the 4070 through a CUDA plugin. Done 2026-11-16: engine `4a79cf5a`; generate mode code/prose/edit +11/+20/+40% (fixed ranking), +9/+6/+32% adaptive with `--spec 6`; server +5/+1/+21%.
- [x] **Better quality at today's speed.** Done 2026-11-16: mixD (2-bit `down` projections to IQ4_NL) + the 4070 + tail skip + HC_Q8: perplexity 4.79 -> 4.15; server code/prose/edit +10/+7/+13% vs today, prompt reads -2%. Stack `local-flash-mixd`.
- [x] **Agent replay, mixD vs today.** `tmp/dual/eval_chain.sh` (8 slots each). Done 2026-11-16: mixD + 4070 passed 5/8 hidden checks (2 full passes) in 45.6 min, no timeout; today 4/8 (1) in 65.8 min, one 30-min timeout. Too few tasks to name a winner; mixD is at least as good.
- [x] **Review fixes for the helper.** Done 2026-11-16: engine `ac085da1` (one NVIDIA tier, HIP x86-64 Linux only, the 4070's swaps after the XTX's, async tier refused); priced speed unchanged; `STRATA_DISJOINT_ADAPT=1` added (+1.7%).
- [x] **The user picks the default stack.** Done 2026-11-16: `local-flash` = mixD + the 4070 (`strata-swift-mixd-dual.json`); rollback / gaming `local-flash-xtx`.
- [x] **mixB on the server.** Done 2026-11-16 evening: vs mixD code 168/184, prose 128/133, edit 158/189 t/s, 35K read 2,369/2,536; agent replay 5/8 each, 33.4 vs 35.4 min without the stuck task. Now the default `local-flash`.
- [x] **Unsloth Dynamic v3.1 UD-IQ4_XS, abliterated.** Done 2026-11-17, dropped: vs mixB code -10%, prose -13%, 35K read -31%; agent replay 1/3 vs 2/3 when stopped. Files deleted.
- [x] **Find what limits the two GPUs (round 13).** Done 2026-11-17: causal profile (30 us added per layer to one path): prose XTX -5.3%, flag M (CPU / 4070 rows) -3.3%; code -1 to -2% on each. The paths are balanced; the 4070 is busy ~21% of decode but latency-bound (~110 us a layer round trip). `docs/dual-gpu-research.md` "Round 13".
- [x] **Shared expert on the 4070.** Done 2026-11-17, not adopted: prose -1%, code -2% (its path got 26 us longer; branch `opt13/shexp-tested`).
- [x] **Expert placement for text that leaves the profile.** Done 2026-11-17: protected core (`STRATA_ADAPT_PROTECT=5000`) + `--adapt-swaps 384 --adapt-min-gain 3`, server on a frozen profile; now the default (4 runs: edit +24%, code +1%, prose ±0). Prompt-informed refill: no clear gain on top (branch `opt13/refill-tested`).
- [x] **A shorter 4070 path.** Done 2026-11-17: per-token partial sums (`STRATA_NV_PSUM=1`, engine `b62f6577`) adopted: generate mode prose +2.7%, code +4.8%; server (3 runs each) code +1.2%, prose +0.2%, edit +1.1%; quality unchanged vs the 4-bit reference. Launch at claim (`STRATA_NV_EARLY`): flat on the server, opt-in.
- [ ] **n-gram stalls on the live server.** A quarter of generate runs after a server run lose 10% to cold n-gram rows (host ~2 ms a round). Done when the live server's per-window host time is logged for a day and the stall rate is known.
- [ ] **Prompt reads on the 4070 too.** Design (2026-11-17, `docs/dual-gpu-research.md` "Round 13"): mask the 4070's experts out of the routed ids before `fused::group` (they get no rows; no XTX kernel change), skip them in the stream, send the XTX's int8 `Xq` + ids + weights to the plugin, run the CUDA fused prompt kernels there, return one FP32 sum per token, add it with `moe_combine_peer`. Est. +4-8% on long reads (the x4 return of the sums, ~22 ms a layer, is the limit) = ~0.5-1% of engine time: below the 10% bar. Done when a 35K read is measured both ways.
- [ ] **Fuse the drafter's step.** 0.55 ms of ~16 small kernels, ~2.3x its memory floor; ~1.2 ms a round at `--spec 6` (~+4%). Done when the step is measured fused and the drafts are unchanged.
- [ ] **The 4070's tier in resident RAM mode.** Its swaps must exchange with the RAM copy (today they leave the CPU reading the SSD), so full 4-bit (perplexity 3.99, code 113 t/s) can adapt. Done when the full 4-bit run reads no expert from the file.
- [ ] **Free the 4-bit download's unused bytes.** mixD reads only 30 layers' down tensors from the 91 GiB IQ4_XS shards; punch holes in the rest (offsets stay valid). Done when the shards use ~14 GB on disk and mixD still loads.

### Inkling-2-Mini on one GPU (Loom; `docs/inkling-loom-research.md`)

- [x] **Inkling-2-Mini on the XTX alone, near 100 t/s with 200K context.** Done 2026-11-22: llama.cpp is op-bound (30-34 t/s); Loom + 8-bit KV + attention kernel v2 + drafter window 4,096 gives 140 / 121 short, 90 / 75 at 195K; stack `local-inkling`, `lct serve --backend loom`, Anthropic API for claude-local (`messages.py`).
- [x] **Round 2: decode and prompt reads to the max.** Done 2026-11-22: five workstreams (attention, dense fusion, MoE, prefill, dynamic draft spans); package `kv8-r2` (`engines/loom/build.sh`), preset `xtx-r2`: short code / prose / edit 141 / 121 / 133 -> 193 / 146 / 176 t/s, 64K 114 / 104 -> 148 / 108, 195K 90 / 75 -> 104 / 82, 64K read 28.8 -> 22.0 s, 195K read 138 -> 100 s, recall 3/3.
- [ ] **Reduced draft head.** 32K-token draft vocabulary (`experiments/inkling-loom/r2/spec/`): head read 259 -> 42.5 MB a draft step (*est.* +5%). The first build failed registration; the fix is built, not loaded. Done when a package with it registers and short code / prose / edit are measured against `kv8-r2`.
- [ ] **Faster global flash attention for prompt reads.** ~27 of ~123 TFLOP/s; ~53% of a 187K read. The prefetch variant (`PREFILL_ATTN=pf`) passes its test. Done when a 64K and a 187K read are timed against `kv8-r2` (22.0 / ~95 s) with recall 3/3.
- [ ] **Dynamic spans over more lengths.** Padding tokens now skip the experts, so odd spans can pay. Done when static step costs at depths 1-7 are measured and `dynspan.py --lengths ...` on a depth-7 preset is compared with `xtx-r2`.
- [ ] **`--sconv` and span-v2.** `dense_edit.py --sconv` passes its kernel tests; span-v2 (`experiments/inkling-loom/kernels/spa_p4.loom`) predates round 2. Done when each is measured end to end against `kv8-r2`.
- [ ] **The drafter's KV as a 4K ring.** It stores the whole context but reads 4K. Done when 262,144 context loads with the drafter and prefix cache on and 195K speed holds (the freed ~0.8 GB would also allow a 1,536-2,048 prompt chunk).
- [x] **Several agents taking turns.** Done 2026-11-24: `llamacpp_tuner/parking.py` + preset `xtx-park` (elastic memory) park each chat in host RAM through Loom checkpoints; 204,800 tokens a chat; greedy answers match alone vs round robin vs all at once; a 189K chat returns in 3.7 s vs a 96 s re-read.
- [x] **Temperature 1 at greedy speed.** Done 2026-11-24: exact top-k in `g_head_select` (`tools/spec/topk.py`, package `kv8-r3`): seeded T=1 text byte-identical, code / prose / 66K 122 / 89 / 97 -> 171 / 132 / 125 t/s.
- [x] **The agora 503: Loom failed at ~99K with parking.** Done 2026-11-25: a pin held through a full re-read doubled the chat in VRAM; the live turn now sends its pin (Loom refuses first, lct releases it), tool arguments keep "—" as written (the re-reads' cause), and Loom runs without io_uring (no sudo at start). Failed at 107K before, passes after (`experiments/inkling-loom/parking/reread.py`).
- [x] **One dropped call turns parking off.** Done 2026-11-25: a checkpoint call Loom closes without an answer goes again once after 0.5 s, and a pin that does not come back 201 is released by name (a dropped try may have made it); only a second drop turns parking off. Loom's drops were seen in one 20-minute window (4 flows, io_uring off) and not since (0 of 16 flows, 0 of 80 concurrent calls); their cause in Loom is unknown.
- [x] **The 20:27 503: a cut turn's retry.** Done 2026-11-25: Claude Code retries a turn cut by max_tokens with max_tokens 128,000; restoring the chat's older pin made Loom keep the cut state beside the reservation (85K + 181K). A cut turn now releases the pin and the retry reads afresh (checked through lct: cut, retry, next pin 201).
- [ ] **Esc mid-reply leaves the chat's pin behind Loom's row.** A restore after it keeps the partial output beside the new reservation (bounded by how long the reply ran). Releasing the pin while the abandoned stream ends made Loom hang or reset the next pin (4 of 4 through lct, never straight to Loom). Done when lct releases it safely (e.g. at the next request) and `experiments/inkling-loom/parking/esc.py` keeps parking on.
- [ ] **Prompt chunk 1,024 with parking.** A restored chat corrupts on follow-ups over one chunk at 1,024 (512 is clean, stock Loom at 512 is clean). Done when the cause is found (our kernels or Loom) and `experiments/inkling-loom/parking/suffix3.py ... eager-rewind 6000` matches a fresh read at 1,024 (fresh reads ~20% faster).
- [ ] **Images near the limit.** An image request at ~190K gets 503 (the image component needs ~0.5 GB). Done when the drafter-KV ring (above) frees room and an image at 190K answers.
- [x] **Image input for Inkling.** Done 2026-11-22: `inkling2v` encoder as a Loom vision family, package `kv8-r2v` (Q8_0 projector, 196K context kept, text speed and output unchanged); `messages.py` passes Claude images and tool-result screenshots.
- [ ] **Inkling's quality on our own tasks.** Only reports so far. Done when `tmp/ab-eval` (or forseti) scores it beside the 27B and Flash-Next.

- [x] **Keep-awake on by default.** `lct serve` holds AMD GPUs awake for every profile and stack; `--no-keep-awake` opts out; does nothing without ROCm. Done 2026-11-15: 122 tests; live `ornith-vk` with no flag logged the hold and stayed awake while idle.
- [x] **Keep the XTX awake while lct serves on it.** The display-less XTX runtime-suspends after ~5 s idle and moves a Vulkan server's model to RAM (101 / 73 vs 129 / 82 t/s). A HIP context held by `lct serve` keeps it awake with no root (tested: awake while held, asleep ~8 s after). Done when a profile option holds it for the server's life, tests pass, and live `ornith-vk` stays awake while idle and sleeps after `lct down`. Done 2026-11-15: `lct serve --keep-awake` (profile `ornith-vk`); awake through 20 s idle gaps at 129-132 / 81 t/s (short / 200K); lct's hold is gone after `lct down`. Not yet seen: the card sleeping after a model server stops, because the driver kept it awake after an earlier teardown.
- [x] **A 200K model for the XTX while gaming.** Best quality at 200K+ and 100+ t/s on the XTX alone. Done 2026-11-15: nothing reaches 100 t/s at 200K; `ornith-vk` (llama.cpp b12415 Vulkan, `-ub 256`) gives 129-140 / 102 / 84 t/s vs HIP 106 / 57 / 39; MTP and hipfire lose; table in `skills/tune-local-model/references/host-7900xtx.md`.
- [x] **Local video: MiniMax H3 on ComfyUI.** `lct setup --backend comfyui`, the `video` profile, `lct video make/edit/extend/upscale/join/status/guide`, a Video tab in the TUI and the `make-video` skill. Done 2026-11-07: text, photo, extend, edit and upscale made real clips on the 7900 XTX, checked by eye and Whisper; times in the skill.
- [x] **Serve aliases.** `lct serve <name>` expands arguments saved in `aliases.toml` (cache dir); later options override. Done: commit `9c53d08`, two CLI tests.
- [x] **Adopt the long-task framework.** `AGENTS.md` routine, `PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `CLAUDE.md` symlink. Done when all four exist within their caps and are committed.
- [x] **TUI shell.** `lct tui` opens a Textual app with Serve / Download / Benchmark tabs, a shared output log and footer shortcuts. Done when a `run_test` smoke test renders at widths 40, 80 and 120.
- [x] **Serve tab.** Load a profile (alias) into a form, edit model / projector / ctx / host / port / extra args, start and stop the server, save the form as a profile. Done when a test starts a fake server through the form and stops it.
- [x] **Download tab.** Search a repository, list its GGUF files with sizes and a downloaded mark, download the selected one with an optional projector. Done when a test fills the table from a mocked listing.
- [x] **Benchmark tab.** Run `llama-bench -o jsonl` on a downloaded model with prompt / gen / depth / repeats / extra args; show results in a table; stop mid-run. Done when a test parses jsonl lines into rows.
- [x] **Redesign the TUI in forseti's style.** Keyboard-driven, no boxes or buttons, near-black theme with one indigo accent, profiles as the unit on Serve. Done: screenshots at 80/120, 8 TUI tests.
- [x] **Inline profile editing and live Hugging Face search.** Settings edit in place and autosave; Download searches as you type and shows repository details. Done: 47 tests, screenshots at 90/120.
- [x] **Retire unused Swift aliases.** Done 2026-12-20: retain the measured 96K DFlash2 `swift-qwen` profile.
- [x] **Merge to main.** Merged as PR #1.
- [x] **Kanagawa Dragon theme.** TUI colours match the user's nvim and alacritty. Done: screenshots at 120, 52 tests.
- [x] **Several servers at once.** `[stacks]` in `aliases.toml`; `lct up/down/ps`; the TUI runs and tracks many servers (state, address, RAM). Done: 55 tests, live `lct up local`.
- [x] **CPU side lane and embeddings.** Profiles `side` (Qwen3.6-35B-A3B on CPU, port 6869, model name `side`) and `embed` (Qwen3-Embedding-0.6B, port 6870), stack `local`. Done when both answer after `lct up local`.
- [x] **N-gram drafting on the 27B.** Rejected: `draft-mtp,ngram-mod` made a code edit slower (120 → 105 t/s), prose unchanged (~60). MTP alone stays.
- [x] **Live usage and a resizable log in the TUI.** Per-server CPU/RAM/VRAM, machine CPU/RAM/GPU/VRAM, draggable `Output` rule; `lct ps` shows VRAM. Done: 58 tests, screenshots at 90/120.
- [x] **Live dashboard tab.** `lct tui` page 5: request lanes, speed and activity over time, recent requests, tool counts, parsed from server logs (`live.py`). Done: tests, screenshots at 80/100/140, the live Strata server.
- [x] **Jeeves backend.** `--backend jeeves` runs PostHog/jeeves on its own PyTorch venv; profiles, `lct up/down/ps` and the TUI treat it like llama-server. Done: 64 tests, live fp8 run on the 7900 XTX.
- [x] **Strata backend.** `--backend strata` starts a Strata run config (`strata-<model>.json`); profiles, `lct up/down/ps` and the TUI treat it like llama-server. Done: 68 tests, live `lct up/down strata-flash-next`.
- [x] **Setup without a compiler.** `lct setup` downloads a prebuilt llama.cpp release (Vulkan; Metal on macOS) and checks it runs; source build only for `nvcc` or `--cmake-arg`. Done: 73 tests, fresh `LCT_HOME` install in 3 s finds the GPU, README install steps.
- [x] **Pick the build by GPU.** `nvidia-smi` → prebuilt CUDA 12.8 + bundled runtime; else Vulkan; macOS Metal; `lct setup` lists the devices it found. Done: 74 tests, live Vulkan, simulated CUDA. A real NVIDIA run is still owed.
- [x] **MTP n-max sweep on prose.** `swift-qwen` with `--spec-draft-n-max` 2, 3, 4; short replies, `--metrics` for acceptance. Done when the best n is in the profile and `PROGRESS.md`. Done: n2 best on prose (61.6), n4 on code; DFlash2 beat both.
- [x] **Vulkan PR #25666 build.** Build it beside the current one; compare MTP acceptance and prose t/s. Done: no gain on the 7900 XTX.
- [ ] **Longest lossless context.** Q4_K_S + q8_0 KV, text-only, FA scratch budgeted (~170k est., `docs/qwen27b-speed-research.md` §4). Done when a deep prompt runs with no GTT spill and the ctx is in the profile.
- [x] **DFlash2 code profile.** `incoai/Qwen3.8-27B-DFlash2-GGUF` with `--spec-type draft-dflash`, n 4–5, vs MTP on code and prose. Done: n5 adopted in `swift-qwen` at 96k.
- [ ] **Profile the speculation cycle.** A 5-token verify costs 1.13× one step, but a DFlash2 cycle adds ~11 ms more (drafter, sampling, DeltaNet state). Done when that 11 ms is broken down per part, to decide if an engine or llama.cpp patch is worth it.
- [x] **Better model + Flash-Next speed research.** Done: `docs/flash-next-speed-research.md` (no better model fits; tuned config `strata-swift-iq3_xxs-tuned.json`: prompts 2.2×, decode +3–15%; the Strata crash is a ROCm bug, patched).
- [x] **Adopt the tuned Strata config.** Point profile `strata-swift-flash-next` at `strata-swift-iq3_xxs-tuned.json` and pick the VRAM reserve with the user. Done 2026-10-14: reserve 2000 (both monitors stay on this GPU, desktop keeps ~0.86 GB); `lct up local-flash` serves it; 35k prompt ~2,730 t/s (206k not re-run).
- [ ] **Report the ROCr BlitSdma over-read** (ROCm/rocm-systems and Arch `hsa-rocr`) from `tmp/strata-tuning/rocr-fix/ISSUE.md`, with the user's OK. Done when both are filed.
- [ ] **Keep the CPU under ~90 °C in long runs** (user chose a power limit: service `cpuPowerLimit` in `~/dotfiles/nix/linux/default.nix`, PL1 75 W / PL2 125 W), then replay the 8 past tasks on the tuned config. Done when pass rate and minutes compare to the 66 min / 5-of-8 baseline.
- [ ] **Higher-bit Flash-Next (UD-IQ4_XS) on Strata.** 94 GB download, resident low-RAM mode. Done when the 8-task replay compares it to IQ3_XXS.
- [x] **Strata decode 2x on gfx1100 (engine work).** Done 2026-10-14 (rounds 3-4, engine `eb17930a`, bit-exact decode changes + a PLE table fix): live greedy code 92 -> 138, prose 76 -> 101, edit 78 -> 122 t/s (1.3-1.6x, not 2x). Notes: `docs/flash-next-speed-research.md`.
- [ ] **Strata decode: the CPU expert pool and the critical-path launch chain.** The pool is 33% of a code round (compute-bound under the 75 W cap, DDR5 shared with the PCIe DMA). Node cuts pay only on the critical path (9 per GDN layer, 21 per QSA layer; round 8's shadow folds gave ~0). Done when either drops 20%+ in generate mode with bit-identical windows. Progress 2026-11-02: launch cuts + next-layer prefetch in GPU waits gave +3-6% (decode bundle); the pool itself is untouched.
- [x] **Fit Strata's MTP drafter to Swift IQ3_XXS.** Done 2026-10-18 (round 9b): `Strata-data/mtp/rt-sd2-swift`, drafts held per round +3% offline, temp-1 decode ~+3%.
- [x] **Adopt the Swift expert profile and 13 pool workers.** Done 2026-10-13 with Strata 0.1.43, `STRATA_ADAPT_LAG=2` and the env node cuts: live greedy code 92 -> 110, edit 78 -> 96, prose 76 -> 81 t/s (`docs/flash-next-speed-research.md`, round 2).
- [ ] **More of the n-gram table in RAM.** Shrink the RAM conversation cache (16 -> ~8 GiB) now that the disk tier catches evictions. Done when cold prompt reads and the decode stall rate are measured both ways on the same prompts.
- [ ] **One-chunk prompt reads with warm n-gram rows.** `--prefill auto:32768` cut GPU time 4-17% but lost to cold rows (round 11). Done when 20-35K reads and KL at 33K are measured with the rows cached.
- [ ] **Prefetch each layer's own hit experts during waitB.** Untested extension of `STRATA_WAIT_PF`. Done when measured priced and bit-exact on code/prose/edit.
- [ ] **Persistent pre-expert kernel (+5-6% est.).** Only with the user's OK: in-kernel waits, and a hung GPU resets the desktop. Done when a bounded-wait prototype is bit-exact and measured.
- [ ] **GDN state pass merged into the next window (~+0.6%).** Done when bit-exact and priced.
- [ ] **Measure the new setup on real agent sessions.** `python3 bench/agent_time.py <strata config>` after a few long sessions: cold re-reads, disk restores, search waits vs runs 51 and 61. Done when the numbers are in `PROGRESS.md`.
- [ ] **Re-sweep upstream Strata, Basalt and r/LocalLLaMA.** Reddit RSS ends 2026-11-13; find another route first. Done when new leads are ranked in the research doc.

## Fine-tuning: a small house-style model (on `main` since 2026-11-15)

One 4B model that rewrites text in the user's style: drafts shortened and de-slopped, short Slack/GitHub replies, PR/ticket/standup bullets. Why this task and the order: `DECISIONS.md` 2026-11-11. Mined data and scripts: `tmp/ft-mine/` (gitignored, this PC).

- [x] **`lct logs export`.** Move `tmp/ft-mine/extract.py` into lct (stdlib only): prompts and subagent briefs from Claude Code, Pi, opencode and Codex as JSONL. Done when tests on small fixture logs of each source pass and its PC output matches the script's row count. Done 2026-11-11: 3 tests on fixtures of all four sources; PC output 4,270 rows, same as the script per session.
- [x] **Style pairs.** Mine (long reply → "shorter/simpler/no slop" ask → rewrite) triples on the PC and Mac (`tmp/ft-mine/count_pairs.py` finds ~1,240 raw); drop pairs re-asked, keep a chain's last rewrite, dedupe, scrub secrets, tag rewrite/reply/description. Done when `tmp/ft-style/{train,test}.jsonl` exist with a 200-pair real test set and counts in `PROGRESS.md`.
- [~] **Synthetic rewrites.** Opus subagents rewrite ~3k long replies from the logs by the user's writing rules (`~/.claude/CLAUDE.md` "Writing style"). Done when ~4k training pairs pass length and banned-word checks; real pairs never enter it from the test set.
- [x] **Training env.** ROCm torch + peft + trl venv in `tmp/ft-venv`; bf16 LoRA (no bitsandbytes). Done when a 50-example SFT saves an adapter that loads. Done 2026-11-11: Qwen3.5-4B, 50 examples, 2 epochs in 21 s, peak 10.0 GiB; adapter loads and answers.
- [ ] **SFT.** Qwen3-class 4B base, 2-3 epochs, checkpoint every 200 steps. GPU: needs the user's OK and Flash-Next down (`lct down local-flash`). Done when the adapter and loss curve are saved.
- [ ] **DPO.** Real pairs: the user's accepted rewrite chosen, the long reply rejected. Done when it beats SFT on the test set's length and banned-word scores.
- [x] **`lct import`.** Merge a LoRA, convert with llama.cpp's `convert_hf_to_gguf.py`, `llama-quantize`, save an alias. Done 2026-11-11 (branch `feat/import`): 4 tests; a random LoRA on Qwen3-0.6B imported, served from its alias on CPU, and its merged F16 matched `--lora` at run time token for token. `house-style` itself waits for SFT.
- [ ] **Eval vs Opus.** 200 test pairs, blind judge plus length/banned-word checks; the user reads 20 blind samples. Done when win/tie rates and the user's go/no-go are in `PROGRESS.md`.
- [ ] **Wire it in.** Serve on the Mac (M4 Pro) through lct; a `house-style` skill that agents call before showing text (falls back to the big model if down); Pi/Paseo provider entry; clipboard `tone` hotkey. Done when each path rewrites one real draft.
- [ ] **`skills/finetune`.** Write the method from this run: picking a task from logs, pair mining, cleaning, SFT → DPO, eval, GPU safety. Done when a fresh session could repeat the run from it.
