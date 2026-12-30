# Pyroclast on RDNA3

Builds [Pyroclast 0.6.1 with the long-chat fix](https://github.com/AlienTekOrigin/Pyroclast/commit/dc4991cfbc6f645064bba275b630e04661b15362) with ROCm 10.2 and Rust 1.99.1 for `gfx1100`. Its license permits noncommercial use. The source patch retains the upstream license.

From the repo root, check `uv run lct ps` and make sure port 6868 and the GPU are free. Review the [reference profiles](../../examples/7900-xtx.toml) before use. The model and draft are separate downloads.

```bash
uv run lct setup --backend pyroclast
uv run lct pull loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF --file NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf --no-mmproj
uv run lct pull unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --file mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --no-mmproj
LCT_PROFILES=examples/7900-xtx.toml uv run lct up mistral-nano-pyroclast
```

The reference profile listens on `127.0.0.1:6868`. To enable an additional listener, set `--host` to a specific local IPv4 address in your own profile. The patch keeps the browser origin check and accepts requests with the configured host. Requests can set `reasoning_effort` to `max`, including in llama.cpp-style `chat_template_kwargs`. Default Nano sampling follows Mistral's temperature 1, top-p 1 and min-p .005. Default reasoning effort is high.

The target is the existing `loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF` MXFP4_MOE file with native MXFP4 experts and Q8_0 dense weights. The draft is Unsloth's `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, stored alongside other downloads under `$LCT_HOME/models/unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF`. The profile uses F16 KV, 262K context, one active slot, a 20 GiB parked-chat cache and text-only input. The two Nano profiles and Glimmer share a GPU and port.

Stop the server with `uv run lct down mistral-nano-pyroclast` before starting Glimmer. `mistral-nano` retains the Valinor engine. The 262,144-token limit applies to each chat. Concurrent requests wait in the server queue while one chat uses the GPU.
Check `curl -s http://127.0.0.1:6868/stats` for `active`, `decoding` and `queued`.

The first load on the XTX took 30 s. Chat, streaming, tool follow-up, context metadata and max effort passed. `same --at 128 --n 32` gave 32/32 identical tokens with and without drafts at temperatures 0, 0.7 and 1. Logs for the first Pyroclast smoke test are in `$LCT_HOME/pyroclast/` and the profile log in `$LCT_HOME/servers/`.

## Reusing a document with a new question

The pin includes the [upstream fix for short reads after 163K](https://github.com/AlienTekOrigin/Pyroclast/issues/86).
Older builds could overrun the position search buffer. Rebuild before testing a long chat.

On a single slot with KV in VRAM, `nano.patch` also saves the most recent
complete 2,048-token mixer state at least 64 tokens before the last chunk
ends. It uses the existing checkpoint pool. When the question changes in
the same user message, the engine can resume inside that chunk. Keeping
the normal end checkpoint still lets a new message reuse the whole prompt.
See the [paired branch test](../../experiments/benchmarks/README.md#nano-document-branches).

## Long research sessions

Use `--slots 1 --park 20` to protect generation speed. The server accepts
requests concurrently and processes them in order. It saves displaced chats
in RAM so a returning agent can reuse its history. With F16 KV, a 200K chat
needs about 2 GiB plus checkpoints. The cache grows on demand.

On the XTX at temperature 1 and max effort, two cached 209K and 228K
requests generated at 75–87 tokens/s each. When the 228K prompt arrived
uncached two seconds into the 209K answer, the active stream fell to
32.5 tokens/s. Reading new prompts during generation broke the 60 tokens/s
target. A 16-slot run had previously reached 340 combined tokens/s with
six short prompts. That result does not predict individual long-chat speed.

Measure each stream from its first generated token through its last.
Track time to the first token separately. The first 209K test behind six
research requests waited 327 seconds for its first token, including 49 seconds
of prompt processing. It then generated at 127 tokens/s.

With one slot, the same staggered test gave 128 and 135 tokens/s. Across
eight streamed requests of 208,749 and 228,098 prompt tokens with 768 or
1,024 generated tokens, the slowest averaged 126.7 tokens/s. These were
research questions following a large source dump. The client counted
reasoning and visible text. Other research requests were live during the
single-slot test.

Six more simultaneous 209K requests generated at 120–134 tokens/s each
after waiting 193–223 seconds for their first token behind other work.
During a separate live research reply, the server token counter did not
advance for about three seconds. The queue protects average generation
speed but cannot guarantee a minimum every second.

## Nano on the 7900 XTX, 2026-12-26

The profile uses `--reserve 2 --memory 64 --swaps 24 --bar 0.42`.
The smaller reserve left room for 4,922 target experts at startup, up from
4,266. The cache now puts more weight on recent expert use
and can move up to 24 per pass. The higher draft threshold stops a chain
sooner when the next guess is unlikely to pay. Keep 2 GiB free for the
driver and other applications. Stop Nano before another large GPU load.

`nano.patch` changes only how Nano proposes and processes tokens.

- With full-vocabulary sampling, the draft uses the target's random draw
  for each position and token. Multiplying only the draft logits by 1.4
  before adding that noise gave the best results in the short trials.
  It searches 65,536 common tokens. The target still scores all 262,144
  tokens, applies the client's sampling settings and checks each guess.
- For Q8 prompt matrices, eight waves share a 128 × 128 tile. Each wave
  computes half as many results as before. FP16 inputs, FP32 sums and
  the order of the products stay the same. Three GPU comparisons gave
  identical output bytes, including partial tiles.

### Results

Single stream, temperature 1, top-p 1, min-p 0.005, FP16 KV, 262,144
context. Each row is one before/after pair. Rates count reasoning and
visible tokens. Small differences can vary between runs.

| Request | Before, tokens/s | After, tokens/s |
| --- | ---: | ---: |
| B-tree vs LSM, 1,200 output tokens | 153.7 | 162.3 |
| Odyssey essay, 1,200 output tokens | 154.9 | 160.1 |
| C++ LRU cache, 512 output tokens | 157.5 | 168.8 |
| Research at 208,749 tokens, 768 output tokens | 122.2 | 132.4 |
| Cold prefill, 15,589 tokens | 4,780 | 4,851 |
| Cold prefill, 208,749 tokens | 4,424 | 4,484 |

The first two rows use [Basalt's prompts](https://github.com/antoinewakim/Basalt-4090/tree/9596d7be90f318a1372debfc847a136ba7e7851a/data/bench/mistral5)
with low reasoning effort and seed 1. The research test uses max effort
and seed 42. The 209K prompt took 47.19 s before and 46.55 s after.
Local scripts and results are in `tmp/fast26/` (`bench.py`, `matched.py`,
`r4.log`, `candidate.log`, `matbase.log`, `matcandidate.log`, `candidate.same`).

With expert placement fixed, `same --at 128,4096 --n 96` matched all
576 tokens with drafting on and off. When experts move between CPU and
GPU, summation order can change. Some seeded answers diverged between
the two server builds.

The [4090 comparison](https://github.com/antoinewakim/Basalt-4090/blob/9596d7be90f318a1372debfc847a136ba7e7851a/src/program/bench_common.hpp)
uses temperature 0.6 for conversation and prose. Its [precision notes](https://github.com/antoinewakim/Basalt-4090/blob/9596d7be90f318a1372debfc847a136ba7e7851a/docs/precision/mistral5.md)
describe 8-bit activations, 8-bit KV and an approximate output shortlist.
We kept full target scoring and the existing precision. The XTX reads the
856 MB output head at 901 GB/s. At 1.8 tokens per pass, 210 tokens/s
requires a pass under 8.6 ms. Conversation took about 11.1 ms per pass.
