# Handoff

- The leaderboard release passed 567 tests, lint, format and types on Linux with Python 3.11. The previous 308-test baseline also passed on 3.13. The cgroup test requires user systemd. macOS coverage is simulated. Native Windows lacks POSIX process controls.
- Run `lct board --mine`, press 3 in `lct tui` or run `uv run --extra boards lct board web`. [Board guide](docs/boards.md). The initial catalog contains 102 builds and 51 observations. No independently reproduced winner. Rules v2 uses occupied input plus 4,096 reply tokens by default. Download fresh snapshots for the new ranking rules.
- [Live validation](llamacpp_tuner/boards/site/board-validation.txt) includes two 200K code requests. They queued and only one passed. Preserve both outcomes and measure concurrent generation before claiming two-agent performance.
- Verified CPU chat and embeddings, an installed wheel and a custom HTTP server. Installer failures and Loom used fixtures.
- The next Nano target is 210 tokens/s at temperature 1. Protect 60 tokens/s per generating agent at 200K+ context. Keep one slot, 20 GiB parked and FP16 KV. [Dense INT8 was slower](docs/nano-int8-research.md).
- Check `lct ps` on the host before switching models. The reference machine last served `muse-glimmer15` on 6868 with `engines/llama.cpp/muse-turbo/build.sh next`. Its `local-flash` profile lacks IQ4_XS shards.
- For reference hardware see [7900 XTX trials](skills/tune-local-model/references/host-7900xtx.md). Copy Strata configs before testing. Keep Loom prompt chunks at 512 for parked chats. Avoid long Vulkan prompts at `-ub 2048` and never run experimental PM4 replay on this host.
