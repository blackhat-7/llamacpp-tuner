# Changing lct

Work on one task at a time. Read the relevant code before editing.

1. Read [the handoff](PROGRESS.md), the relevant task in `PLAN.md`, then matching entries in `DECISIONS.md`. Search by engine or feature. Later decisions can supersede older ones.
2. Run `git log --oneline -5` and the checks below. Report discrepancies with the handoff.
3. Mark the requested task `[~]` in the plan. When continuing the queue, find the next task with `grep -m1 '^- \[ \]' PLAN.md`.
4. Reproduce bugs through the affected interface. Test the fix and important failure paths. Repeat the checks. Never weaken checks or hide failures.
5. On success mark the task `[x]`, rewrite the handoff and append lasting decisions. Commit with the reason for the change and push.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

## Engineering rules

- Prefer simple code and existing dependencies. Type public functions. Comment on reasons.
- Keep writable paths in `cache.py`. Libraries raise exceptions. The CLI and UI explain how to recover.
- Use `huggingface_hub` for downloads and native engine tools for serving and benchmarks. Verify exact filenames and all shards. Allow any quantization name. Never substitute another.
- Keep runtime flags explicit and hardware advice in skills. Keep `profiles.toml` private.
- For engine changes, follow [the measurement and adoption rules](docs/architecture.md#from-experiment-to-profile). Preserve quality. Lossy changes need explicit approval and a decision entry.

## Handoff

Use short sentences and concrete paths, flags and commands. Limit `AGENTS.md` to 80 lines and `PROGRESS.md` to 40. Record current state and gotchas once. Keep each task and its completion check on one line, each decision within three. Put detailed results in `docs/`.
