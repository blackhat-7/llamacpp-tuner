# lct — agent guide

## Using lct for someone

Start with [Run a local model](skills/run-local-model/SKILL.md). For other tasks, [choose a model](skills/select-local-model/SKILL.md), [tune an engine](skills/tune-local-model/SKILL.md) or [make a video](skills/make-video/SKILL.md).
Use `lct` after installation or `uv run lct` in a clone. Inspect `profiles --json`, `models --json` and `ps --json` first.
Preserve existing servers. Verify a real request and report the endpoint, model ID and stop command. See the [user guide](docs/usage.md).

## Developing lct

For repo changes read these in order first. `AGENTS.md` · `PROGRESS.md` · `PLAN.md` · `DECISIONS.md`. The development routine below applies only to repo changes.

`lct` runs big open models fast on local hardware, mainly for coding agents. The repo holds the engine work behind it
(patches, our kernels, model packs, drafters, run configs) and the research behind each change. The Python CLI does
six things:

1. run llama.cpp, Strata, Loom, Jeeves, Pyroclast, ComfyUI or a custom command (`llamacpp_tuner/backends/`, one module each)
2. download an exact GGUF quantization and optional projector, or import a fine-tuned LoRA (`lct import`)
3. start a server with explicit pass-through arguments, directly or from a saved profile; `lct up/down/ps` run several detached at once (stacks)
4. list profiles, servers and downloaded GGUF files with optional JSON
5. make and edit video clips with MiniMax H3 on ComfyUI (`lct video`; ComfyUI runs as the `video` profile)
6. manage profiles and stacks and monitor live requests in a terminal UI (`lct tui`)

See [how lct works](docs/architecture.md) for design decisions, backend hooks and the optimization workflow.

- `profiles.toml`: ignored private config. `lct profiles --json` shows the active file. Track portable recipes in `examples/`.
- `engines/<engine>/`: pin, patches or kernels, `build.sh`, README. `experiments/`: research tools, any method.
- `tmp/` (`$LCT_HOME`): downloads, builds, logs, scratch. Never the only copy of something a profile needs.

Keep model recommendations and tuning methodology in `skills/`.

## Commands

```bash
uv run pytest          # tests
uv run ruff check .    # lint
uv run ruff format --check .  # format check
uv run pyright         # types
uv run lct tui         # the terminal UI
```

## Session routine

1. **Orient.** Read the four files. Run `git log --oneline -5`, then the four checks above. Confirm reality matches `PROGRESS.md`. Say so if it does not.
2. **Pick one task** — the top unchecked line in `PLAN.md`. Mark it `[~]`.
3. **Do only that task.** Read the code before changing it.
4. **Verify** with the task's own done-check plus the four checks.
5. **Leave the trail.** Tick `[x]` in `PLAN.md`. Rewrite `PROGRESS.md`. Append to `DECISIONS.md` if you chose something a later reader might undo. Commit saying what and why, then `git push`.
6. **Stop.** Checks green, nothing half-done.

**A task is not finished until step 5 is finished.** Report honestly at step 4: a failing check gets written down, never worked around.

## Project rules

- Prefer the simplest correct solution. Keep code short, clear and maintainable.
- Keep quantization names open-ended strings. Never add a fixed quant allowlist.
- Verify exact Hugging Face filenames; never silently fall back to another quant.
- Prefer `huggingface_hub` and llama.cpp behavior (`llama-bench`, `llama-server`) over custom download, cache or benchmark code.
- Keep runtime flags explicit. Do not guess hardware-specific "optimal" arguments.
- Library code raises exceptions; Click commands and the TUI turn them into actionable user errors.
- Public functions have type hints. Code comments say **why**, never what.
- Keep user-writable paths in `cache.py`; package directories may be read-only.
- Do not add dependencies unless the standard library or an existing dependency cannot do the job.
- **Never run long GPU benchmarks unprompted.** The host has crashed under sustained load. Short model loads are fine.
- Never weaken a test, type or check to get green.
- **Adopt = reproducible.** A change is adopted only when `engines/` rebuilds it and a profile in `examples/` points at it, with a `DECISIONS.md` line. Experiment any way you like first.
- **Never trade quality for speed.** A speedup must give the same tokens or differ only by rounding (summation order, GPU vs CPU math). No skipped or deferred experts, lower-precision weights, activations or KV, thinking caps or relaxed drafting. Quote speed at temperature 1, what clients get; greedy runs are only for exactness checks. A lossy setting needs the user's OK and a `DECISIONS.md` line.

## Writing rules

These keep the four files usable by a fresh reader with no memory of this session.

- **Write for someone who knows nothing.** Name files, flags and commands.
- **Plain words, short sentences, one idea each.**
- **Rewrite `PROGRESS.md`, never append to it.** It is a handoff note, not a log.
- **Size caps:** `AGENTS.md` ≤ 80 lines · `PROGRESS.md` ≤ 40 lines · `PLAN.md` one line per task · `DECISIONS.md` ≤ 3 lines per entry.
- Past a cap, cut. Detail belongs in `docs/`, code comments or the commit message.
- **Record gotchas, not narrative.** One line each, in `PROGRESS.md`.
