# Progress

## Portable lct · 2026-12-28

- Start at `README.md` for a working chat or `skills/run-local-model/SKILL.md` for an agent.
- Fresh clones have no active profiles. Use `lct save NAME MODEL ...` or set `LCT_PROFILES` to a trusted TOML file.
- The checkout’s `profiles.toml` is private. Reviewed build recipes live in `examples/7900-xtx.toml`. Copy only the profiles you need.
- Use `lct profiles --json`, `lct models --json` and `lct ps --json` for discovery. `lct up --timeout 60 NAME` leaves slow servers running.
- `--backend command` handles external TCP servers. Verify the actual API after the port opens. See `docs/architecture.md` for built-in adapters.
- The terminal UI keeps duplicate filenames distinct. Video commands live in `llamacpp_tuner/video_cli.py`.
- Linux checks passed with 263 tests, lint, format and types. Verified a fresh checkout, a real CPU Qwen chat and a wheel running an embedding model alongside an external server.
- macOS process behavior has simulated coverage only. Native Windows lacks the POSIX process and file controls. No GPU benchmark or video render in this session.

## Engine work

- The next research task is in `PLAN.md`. Do not assume the active model. Check the host with `lct ps` before any change. A sandbox may see a different process list.
- The reference host was serving `muse-glimmer15` on 6868. Use `engines/llama.cpp/muse-turbo/build.sh next`. Keep F16 KV and full verification.
- Nano on Pyroclast 0.6.1 uses one active slot, 20 GiB parked and 262K context. Aim for at least 60 tokens/s per generating agent at 200K+. The 210 tokens/s target remains open.
- Compare temperature 1 streams with `python experiments/benchmarks/agent.py --output tmp/base.json`. Add `--long` for 208K only with approval. Use `--baseline tmp/base.json` and a new output for the candidate.
- Keep dense INT8 experimental. It slowed prefill and decode. See `docs/nano-int8-research.md`.
- Prior measurements and failure modes are in `skills/tune-local-model/references/host-7900xtx.md`. Pins and build steps are in `engines/README.md`.

## Gotchas

- Run tests in the foreground so child servers receive SIGINT. The cgroup test needs a working user systemd manager.
- Benchmark Strata with copied configs. It updates learned profiles on exit. On gfx1100 keep `STRATA_PF_GEMM=0` to avoid token-zero output.
- Keep Loom’s prompt chunks at 512 for parked Inkling chats. A 1,024-token chunk corrupted long follow-ups.
- Check links before deleting shards. On the reference machine `local-flash` still lacks its IQ4_XS shards.
- Long Vulkan prompts at `-ub 2048` tripped the GPU watchdog. Never run the experimental PM4 replay on the reference host.
