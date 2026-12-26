# Pyroclast on RDNA3

Builds [Pyroclast 0.6.1](https://github.com/AlienTekOrigin/Pyroclast/tree/ffb1d4a937e7e0537803e3d708c643973bdd7668) with ROCm 10.2 and Rust 1.99.1 for `gfx1100`. Its license permits noncommercial use. The source patch retains the upstream license.

```bash
lct setup --backend pyroclast
lct down muse-glimmer15
lct up mistral-nano-pyroclast
```

The profile serves the same Nano alias on `127.0.0.1:6868` and the PC's Tailscale IP `100.64.0.1:6868`. The patch keeps the browser origin check and accepts requests with the configured host. Requests can set `reasoning_effort` to `max`, including in llama.cpp-style `chat_template_kwargs`. Default Nano sampling follows Mistral's temperature 1, top-p 1 and min-p .005. Default reasoning effort is high.

The target is the existing `loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF` MXFP4_MOE file with native MXFP4 experts and Q8_0 dense weights. The draft is Unsloth's `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, stored alongside other downloads under `$LCT_HOME/models/unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF`. The profile uses F16 KV, 262K context, 16 concurrent slots, 8 GiB parked-chat cache and text-only input. The two Nano profiles and Glimmer share a GPU and port.

To return to Glimmer, run `lct down mistral-nano-pyroclast` and `lct up muse-glimmer15`. `mistral-nano` retains the Valinor engine. The 262,144-token limit applies to each chat. All slots share GPU memory. The Live tab shows each slot separately.
Check `curl -s http://127.0.0.1:6868/stats` for `slots` and `agents`.

The first load on the XTX took 30 s. Chat, streaming, tool follow-up, context metadata and max effort passed. `same --at 128 --n 32` gave 32/32 identical tokens with and without drafts at temperatures 0, 0.7 and 1. No long-context quality or speed comparison has run. Logs for the first Pyroclast smoke test are in `$LCT_HOME/pyroclast/` and the profile log in `$LCT_HOME/servers/`.

## Concurrency

The Nano profile accepts 16 active requests. Pyroclast rotates up to six through
each GPU pass. More requests wait in the queue. If contexts outgrow GPU memory,
the engine can pause a chat or delay admission. Keep the default 4 GiB GPU reserve.
For fastest combined generation on short prompts, send six requests at once.

On the XTX, one batch per size at temperature 1 with 384 generated tokens per
request gave 271, 340, 323 and 279 combined tokens/s at 4, 6, 12 and 16 clients.
All 20 requests in a burst finished. With a shared source file, 16 simultaneous
33,136-token prompts each generated 256 tokens at 145 tokens/s combined.
All 16 returned their own identifier. This does not establish that 16 full
262K chats fit together.
