# Progress

## Getting started · 2026-12-28

- Start with `README.md` for a working chat or `skills/run-local-model/SKILL.md` for an agent. Find commands and troubleshooting in `docs/usage.md` and design choices in `docs/architecture.md`.
- Both GIFs live in `docs/assets/`. The dashboard shows the actual terminal UI with sample data. The stack replays CLI output from Qwen2.5 chat and Qwen3 embeddings on CPU.
- Fresh clones have no active profiles. Use `lct save NAME MODEL ...` or set `LCT_PROFILES` to a trusted TOML file.
- The checkout’s `profiles.toml` is private. Reviewed build recipes live in `examples/7900-xtx.toml`. Copy only the profiles you need.
- Use `lct profiles --json`, `lct models --json` and `lct ps --json` for discovery. `lct up --timeout 60 NAME` leaves slow servers running.
- `serve.py` parses launches for the CLI, terminal UI and video jobs. `--quant` and `--file` always select a repository. Use absolute paths for local files.
- `up` starts the arguments it validated. It detects changed arguments on servers started with this version. Check external configs separately. Press F5 to reload the terminal UI.
- `--backend command` requires an observable TCP listener in the launched process tree. Check the API separately. See `docs/architecture.md` for built-in adapters.
- The Loom Messages bridge reports interrupted streams and keeps interleaved tool arguments together. ComfyUI jobs check the managed data directory and server.
- Linux checks passed with 308 tests, lint, format and types on Python 3.11 and 3.13. Verified an installed wheel, CPU chat and embeddings, a separate HTTP server and both GIFs. Setup failures and Loom used local fixtures.
- macOS has simulated coverage only. Native Windows lacks the POSIX process and file controls. No GPU benchmark or video render in this review.

## Engine work

- The next research task is in `PLAN.md`. Do not assume the active model. Check the host with `lct ps` before any change. A sandbox may see a different process list.
- The reference host was serving `muse-glimmer15` on 6868. Use `engines/llama.cpp/muse-turbo/build.sh next`. Keep F16 KV and full verification.
- Nano on Pyroclast 0.6.1 uses one active slot, 20 GiB parked and 262K context. Aim for at least 60 tokens/s per generating agent at 200K+. The 210 tokens/s target remains open.
- Compare temperature 1 streams with `python experiments/benchmarks/agent.py --output tmp/base.json`. Add `--long` for 208K only with approval. Use `--baseline tmp/base.json` and a new output for the candidate.
- Keep dense INT8 experimental. It slowed prefill and decode. See `docs/nano-int8-research.md`.
- Prior measurements and failure modes are in `skills/tune-local-model/references/host-7900xtx.md`. Pins and build steps are in `engines/README.md`.

## Gotchas

- The cgroup test needs a working user systemd manager. Use `--force` once to repair a partial Jeeves or ComfyUI install from before this review.
- Benchmark Strata with copied configs. It updates learned profiles on exit. On gfx1100 keep `STRATA_PF_GEMM=0` to avoid token-zero output.
- Keep Loom’s prompt chunks at 512 for parked Inkling chats. A 1,024-token chunk corrupted long follow-ups.
- Check links before deleting shards. On the reference machine `local-flash` still lacks its IQ4_XS shards.
- Long Vulkan prompts at `-ub 2048` tripped the GPU watchdog. Never run the experimental PM4 replay on the reference host.
