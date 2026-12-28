# Handoff

- Linux passed 308 tests, lint, format and types on Python 3.11 and 3.13. The cgroup test requires user systemd. macOS coverage is simulated. Native Windows lacks POSIX process controls.
- Verified CPU chat and embeddings, an installed wheel and a custom HTTP server. Installer failures and Loom used fixtures.
- The next Nano target is 210 tokens/s at temperature 1. Protect 60 tokens/s per generating agent at 200K+ context. Keep one slot, 20 GiB parked and FP16 KV. [Dense INT8 was slower](docs/nano-int8-research.md).
- Check `lct ps` on the host before switching models. The reference machine last served `muse-glimmer15` on 6868 with `engines/llama.cpp/muse-turbo/build.sh next`. Its `local-flash` profile lacks IQ4_XS shards.
- For reference hardware see [7900 XTX trials](skills/tune-local-model/references/host-7900xtx.md). Copy Strata configs before testing. Keep Loom prompt chunks at 512 for parked chats. Avoid long Vulkan prompts at `-ub 2048` and never run experimental PM4 replay on this host.
