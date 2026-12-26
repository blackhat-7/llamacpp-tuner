# Pyroclast on RDNA3

Builds [Pyroclast 0.6.1](https://github.com/AlienTekOrigin/Pyroclast/tree/ffb1d4a937e7e0537803e3d708c643973bdd7668) with ROCm 10.2 and Rust 1.99.1 for `gfx1100`. Its license permits noncommercial use. The source patch retains the upstream license.

```bash
lct setup --backend pyroclast
lct down muse-glimmer15
lct up mistral-nano-pyroclast
```

The profile serves the same Nano alias on `127.0.0.1:6868` and the PC's Tailscale IP `100.64.0.1:6868`. The patch keeps the browser origin check and accepts requests with the configured host. Requests can set `reasoning_effort` to `max`, including in llama.cpp-style `chat_template_kwargs`. Default Nano sampling follows Mistral's temperature 1, top-p 1 and min-p .005. Default reasoning effort is high.

The target is the existing `loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF` MXFP4_MOE file with native MXFP4 experts and Q8_0 dense weights. The draft is Unsloth's `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, stored alongside other downloads under `$LCT_HOME/models/unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF`. The profile uses F16 KV, 262K context, one active slot, a 20 GiB parked-chat cache and text-only input. The two Nano profiles and Glimmer share a GPU and port.

To return to Glimmer, run `lct down mistral-nano-pyroclast` and `lct up muse-glimmer15`. `mistral-nano` retains the Valinor engine. The 262,144-token limit applies to each chat. Concurrent requests wait in the server queue while one chat uses the GPU.
Check `curl -s http://127.0.0.1:6868/stats` for `active`, `decoding` and `queued`.

The first load on the XTX took 30 s. Chat, streaming, tool follow-up, context metadata and max effort passed. `same --at 128 --n 32` gave 32/32 identical tokens with and without drafts at temperatures 0, 0.7 and 1. Logs for the first Pyroclast smoke test are in `$LCT_HOME/pyroclast/` and the profile log in `$LCT_HOME/servers/`.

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
