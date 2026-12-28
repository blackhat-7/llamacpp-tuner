# Architecture

lct serves local models through several engines. Every engine change we adopt must be rebuildable from this repo:
a fresh clone, the build scripts and the model downloads give back what the profiles serve. `tmp/` is scratch,
never the only copy of anything we rely on.

## Layout

| Path | Holds | In git |
|---|---|---|
| `llamacpp_tuner/` | CLI (`cli.py`), terminal UI (`tui.py`, `tui_live.py`), library modules | yes |
| `llamacpp_tuner/backends/` | one module per engine lct runs, and the registry `BACKENDS` | yes |
| `profiles.toml` | private checkout profiles and stacks | no |
| `examples/` | portable reference profiles for specific builds | yes |
| `engines/<engine>/` | how to rebuild an engine with our changes: pin, changes, `build.sh`, `README.md` | yes |
| `experiments/<study>/` | research tools and studies, any method | yes, small files only |
| `bench/` | measurement tools reused across studies | yes |
| `docs/` | research write-ups with the measured numbers; this file | yes |
| `skills/` | agent skills: model choice, serving, tuning, video | yes |
| `$LCT_HOME` | downloads, engine builds and outputs, server state and logs, scratch | no |

`$LCT_HOME` defaults to `tmp/` in a checkout and to `~/.cache/lct` for an installed lct.

## Profiles

`cache.py` resolves all writable locations. `LCT_PROFILES` selects one file. Defaults are the checkout’s ignored `profiles.toml` and an installed tool’s `$LCT_HOME/aliases.toml`. A checkout can share a data directory while keeping separate profiles. The managed server namespace and logs belong to the data directory.

- `profiles.py` reads TOML, validates names and stack members, and expands `${LCT_HOME}` in arguments. `edit_profiles()` locks the directory across each edit and replaces the file in one operation. This protects concurrent lct writers. A text editor does not take this lock. Rewrites drop comments.
- [`serve.py`](../llamacpp_tuner/serve.py) defines the Click command and the parser shared by the CLI, TUI and video jobs. A profile need not have its models or binaries on disk until launch. Repeated `--env` entries accumulate and the last value for a key wins.
- `servers.py` launches a new session for each profile. The child reads the validated arguments from standard input. Concurrent edits cannot change that launch. The state file records the PID, process creation time and a digest of the arguments so `up` can detect changed settings. This check cannot detect a change to a model file, an external config or the inherited environment.
- On Linux with a working user systemd manager, each server also gets a separate scope. The CLI and TUI share logs and check process identity before stopping a group. Saved commands are trusted code.
- The tracked [hardware recipes](../examples/7900-xtx.toml) are opt-in. Keep paths portable and default to loopback. Document prerequisites in the engine folder. Never commit your active file.

## Backends (Python)

For a new executable, try [the command backend](../README.md#run-another-engine) first. It runs the given arguments and checks the local TCP listener against the child process tree. The TUI shows its log and resource usage. Check model health separately through the engine's API.

For native option mapping, installation or readiness messages, use [Strata](../llamacpp_tuner/backends/strata.py) as a small example.

1. Add `llamacpp_tuner/backends/<name>.py`. Follow the [Backend protocol](../llamacpp_tuner/backends/base.py). Keep engine-specific imports lightweight so other users can still open the CLI.
2. Implement `validate(options)` without starting processes or reading model files. Raise `UnsupportedOptionError` for incompatible flags. Call it from `serve(model, options, env)` before mapping flags. Pass an argument list to `run_process`. Keep sampling and hardware choices explicit.
3. Implement `setup(force, cmake_args, torch_index)` and `address(line)`. The latter sees logs from other engines too. Return a URL only for a distinctive ready message and an empty string otherwise. Use `build_engine` for repository recipes.
4. Register the module in [BACKENDS](../llamacpp_tuner/backends/__init__.py). This supplies both CLI choices and the log parser. The TUI assumes GGUF by default. Adjust `tui.profile` if your model is a directory, config or executable. Add request counters only if the engine exposes them.
5. Test option mapping, rejected options, missing files, noisy output, readiness and stop. [The command test](../tests/test_command.py) uses a real CPU-only child. Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run pyright`.

`messages.py` supplies Loom's Anthropic Messages bridge. The first tool call streams live. It buffers later calls by index so interleaved arguments stay in the right block. An interruption before the finish reason produces an error and skips checkpoint storage.

`video_cli.py` uses the `video` profile with ComfyUI's managed data directory. `video.py` builds workflows and renders clips.

## Engines: the pattern

```
engines/<engine>/
  README.md   upstream and exact pin; our changes, one line each (what, measured effect, research doc);
              toolchain; outputs; how to check a build
  build.sh    idempotent: fetch upstream at the pin, apply our changes, build, install under $LCT_HOME
  ...         the changes in the engine's own form: patches/ (git format-patch), kernels, transform
              tools, config templates, presets
```

- Pins are exact: a tag or commit, a package revision, a release build number.
- Outputs go only under `$LCT_HOME`. A script never overwrites an output that differs without `--force`.
- A changed build gets a new name (Strata names builds by source tree hash; Loom takes `--output`), so old and new
  sit side by side and a profile rolls back by pointing at the old one.
- An artifact too big for git or too slow to remake gets a recipe and a stated source. If it has neither, the
  README says so.

See the [build index](../engines/README.md) for pins and supported hardware. Jeeves and ComfyUI install through `lct setup --backend NAME`.

## Making an optimization

1. **Experiment any way.** Branch the engine checkout that `build.sh` made, edit kernels, transform models, sweep
   configs, try a new engine. Keep scratch in `$LCT_HOME`. Scripts worth keeping go to `experiments/<study>/`.
2. **Measure.** Use `bench/` or your own tools. Record numbers and the method in `docs/<topic>-research.md`.
3. **Adopt by making it reproducible.** Put the change into `engines/<engine>/` (export patches, add the kernel or
   build step), point the reference profile in `examples/` at the new output, and add a `DECISIONS.md` line.
   A change that lives only in `tmp/` or in an unpushed branch is not adopted.
