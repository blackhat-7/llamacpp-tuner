# Local inference trials on the RX 7900 XTX

September–December 2026. Arch Linux, Radeon RX 7900 XTX 24 GB (gfx1100), optional RTX 4070 12 GB, Core i5-13600K and 96 GB DDR5. Earlier runs used DDR5-4800 and later runs used DDR5-5200. The trials used different tasks and builds. Compare paired rows within each trial. Verify availability, terms of use and device support before a new deployment.

All paths below are relative to the lct checkout. `examples/7900-xtx.toml` holds recipes. Their names require local setup. Several use the same port and card. Check `lct profiles --json` and `lct ps --json` before running anything.

## Nano on Pyroclast, December 26–27

`mistral-nano-pyroclast` uses Pyroclast 0.6.1 on the XTX, NemoChonk Nano 95B A7B Preview with MXFP4 experts and Q8_0 dense weights, Unsloth Q8_0 MTP, FP16 KV and 262,144 tokens. The text-only example uses one active slot. The separate `mistral-nano` recipe uses Valinor and DFlash2. See `engines/pyroclast/README.md` for the exact files, build and license.

- **Protect individual streams.** At temperature 1, reading a cold 228K prompt during a 209K reply cut that reply to 32.5 tokens/s with two slots. With `--slots 1 --park 20`, the same pair generated at 128 and 135 tokens/s. Other requests queued. A busy run took up to 327 seconds to first token. The 20 GiB RAM cache grows as chats are displaced. Six short requests once reached 340 combined tokens/s. This did not predict long-chat speed.
- **Measure the right stage.** `--reserve 2 --bar 0.42 --memory 64 --swaps 24` plus the patched kernels read 208,749 tokens at 4,484 tokens/s and generated 768 tokens at 132.4 tokens/s in one paired max-effort run. The draft searched 65,536 tokens and the target scored all 262,144. With fixed expert placement, 576/576 seeded tokens matched with and without drafts. Moving experts between devices can change summation order.
- **Keep dense INT8 experimental.** All four modes passed seven checks at high effort, seed 42 and temperature 1. At 208K, quantizing dense inputs for prefill cut prompt throughput by 19%. For generation it cost 4.1% on a fixed task mix. The trial that finished 0.62 s sooner wrote 375 fewer tokens. See `docs/nano-int8-research.md` for distribution checks and `experiments/benchmarks/README.md` to reproduce.
- **Check observability.** Wait for a working endpoint before timing. `/stats` can answer while loading. Track `active`, `decoding` and `queued`. Completed log summaries distinguish fresh reads from cached tokens. Multi-slot read timers can include queue time.

## Muse Glimmer 1.5 on Glimmer Turbo, December 19–26

`muse-glimmer15` uses the `next` build, official INT4 GGUF and matched DFlash2, FP16 KV, one slot and 24 GiB saved-chat RAM. This text recipe leaves off the projector. See `docs/muse-glimmer15-research.md` and `engines/llama.cpp/muse-turbo/README.md`.

- The 4070 helped the XTX process cold prompts. Putting only the draft on the 4070 slowed both stages. With 2,048-token microbatches, the dual-GPU build read about 1,835–1,850 tokens/s at 200K.
- A 145-token shared header kept the second GPU idle. Replaying short prefixes on qualifying prompts cut first-token time at 204,760 tokens from 222.04 s to 110.61 s at temperature 1. Follow-ups read only 23 new tokens. Different output limits make this a first-token comparison only.
- `GLIMMER_CHAT_CACHE=1` shares history and `SPEC_TREE_LOOKUP=1` proposes prompt copies. Test alternating chats and edits separately from fresh code. Prompt copies improved edits without a general 200K generation gain. See `experiments/glimmer/chats.py`.

## Qwen4 on Strata, December 4–13

`qwen4-swift-abl` uses the Swift/LiberShift UD-Q6_K_XL recipe on Strata v0.2.26 with a 4070 expert helper. Two 262,144-token slots, FP16 KV, lean December 7 MTP, 16K prompt chunks, an 8 GiB saved-chat cache plus disk spill and the 20 GiB n-gram table in RAM. Vision runs on CPU. See `engines/strata/qwen4/build.sh`, `engines/strata/qwen4/strata-qwen4-swift-abl.json` and the December entries in `DECISIONS.md`.

- Stock Qwen4, December 9, six runs at temperature 1 per task. Fusing launches lifted median code from 257 to 266 tokens/s and prose from 148 to 152. Later FP16 prompt kernels, tuned matrix shapes and larger chunks read a 197K prompt in 38 s. The earlier four-slot and 1M tests in `docs/qwen4-research.md` used different builds.
- Swift/LiberShift solved 82% ±7 of the Forseti tasks versus 81% ±3 for pooled stock runs. It used 32K versus 45K tokens per correct result. The score difference alone is inconclusive. This is a different model, and the recipe also enables loop recovery. Do not carry either change into an exact engine comparison.
- Verify effort mapping. The patch sends medium to high and high to xhigh. On gfx11 `STRATA_PF_GEMM=0` prevented token-zero failures on long prompts. Qwen4 stores the hyper-connection weights as Q8_0. Check the file type before reusing that setting.

## Earlier trials and failure modes

- **Inkling-2-Mini.** `inkling` uses Loom `kv8-r3v`, elastic memory and the `xtx-park` preset at 204,800 tokens. The 8-bit KV recipe predates the full-precision rule. Within that recipe, exact top-k raised short code/prose speeds from 122/89 to 171/132 tokens/s at temperature 1. Parking restored a 189K history in 3.7 s versus a 96 s reread. See `engines/loom/README.md` and `docs/inkling-loom-research.md`.
- **Flash-Next.** The mixB build puts experts on the 4070, protects frequently used experts during adaptation and returns weighted sums to the XTX. The disk cache restored 200K chats in 3.9 s versus 70 s. Older speed reports include expert skipping and reduced precision. Retest the current settings with all experts. Check model shards and symlink targets first. See `docs/flash-next-speed-research.md` and `docs/dual-gpu-research.md`.
- **Dense Qwen3.8-27B.** Vulkan won generation while HIP read faster on one build. On Swift Q4_K_S at temperature 1, a five-token DFlash2 draft gave 129 tokens/s on code and 59.8 on prose. It used about 1.1 GB more VRAM than MTP, lowering the context from 112K to 96K. On this hybrid model, changing tools or moving a system message could lose the prefix entirely. An image first loaded up to 1.16 GB of extra weights. See `docs/qwen27b-speed-research.md`.
- **Other workloads.** A CPU helper generated titles quickly but a 3K-token cold prompt took 33 s. Competing servers forced large experts back to disk. Jeeves's first ROCm start spent about 20 minutes compiling. Its FP8 test reached 99.38% against a 99.5% target.
- **AMD diagnostics.** Check Resizable BAR, memory spill and the kernel log. A displayless card moved Vulkan weights into system RAM during idle suspend. Long Vulkan reads with a 2,048-token microbatch twice triggered the GPU watchdog. A 256-token microbatch completed the 200K Ornith trial. Keep GPU power limits unchanged and avoid unattended load. CPU expert workers reached 100 °C under sustained load.
- **ROCm 7.2.4.** A copy-ring bug aborted Strata around once per 90 requests. See `engines/rocr/README.md` for the matching reproducer and fix. The experimental PM4 graph replay caused full GPU resets. Leave it disabled.
