# Pyroclast on RDNA3

Builds [Pyroclast 0.6.1](https://github.com/AlienTekOrigin/Pyroclast/tree/ffb1d4a937e7e0537803e3d708c643973bdd7668) with ROCm 10.2 and Rust 1.99.1 for `gfx1100`. Its license permits noncommercial use. The source patch retains the upstream license.

```bash
lct setup --backend pyroclast
lct down muse-glimmer15
lct up mistral-nano-pyroclast
```

The profile serves the same Nano alias on `127.0.0.1:6868` and the PC's Tailscale IP `100.64.0.1:6868`. The patch keeps the browser origin check and accepts requests with the configured host. Requests can set `reasoning_effort` to `max`, including in llama.cpp-style `chat_template_kwargs`. Default Nano sampling follows Mistral's temperature 1, top-p 1 and min-p .005. Default reasoning effort is high.

The target is the existing `loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF` MXFP4_MOE file with native MXFP4 experts and Q8_0 dense weights. The draft is Unsloth's `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, stored alongside other downloads under `$LCT_HOME/models/unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF`. The profile uses F16 KV, 262K context, four concurrent slots, 8 GiB parked-chat cache and text-only input. The two Nano profiles and Glimmer share a GPU and port.

To return to Glimmer, run `lct down mistral-nano-pyroclast` and `lct up muse-glimmer15`. `mistral-nano` retains the Valinor engine. Four clients share the GPU and context capacity. The Live tab shows each slot separately.
Check `curl -s http://127.0.0.1:6868/stats` for `slots` and `agents`.

The first load on the XTX took 30 s. Chat, streaming, tool follow-up, context metadata and max effort passed. `same --at 128 --n 32` gave 32/32 identical tokens with and without drafts at temperatures 0, 0.7 and 1. No long-context quality or speed comparison has run. Logs for the first Pyroclast smoke test are in `$LCT_HOME/pyroclast/` and the profile log in `$LCT_HOME/servers/`.

On the XTX, four concurrent short Python requests with 512 generated tokens each
took a median 7.03 s across three batches, down from 13.54 s on 0.5.7.
Combined throughput rose from 151 to 291 tokens/s at temperature 1. Each
concurrent reply ran at about 77 tokens/s. This measures short prompts only.
