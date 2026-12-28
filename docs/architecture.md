# How lct works

lct starts local model servers. The **engine** loads the model and runs inference in its own process.
The **backend** is the Python module that knows how to start that engine. The command line and
terminal UI can share launch code across engines with different dependencies, model formats and APIs.

```mermaid
flowchart LR
    Managed["lct up, UI or video"] --> Manager["servers.py"]
    Manager -->|detached| Serve["serve.py"]
    Foreground["lct serve"] --> Serve
    Serve --> Backend["Backend"]
    Backend --> Engine["Engine process"]
```

For commands, see the [usage guide](usage.md). For the history behind these choices, see
[DECISIONS.md](../DECISIONS.md). Later entries can supersede earlier ones.

## Design choices

| Choice | Why it matters |
| --- | --- |
| Python for the CLI and terminal UI | Click and Textual can call the same functions. The engine handles inference and its own GPU kernels. |
| Start engines as separate processes | Each engine can use its own runtime and libraries. A new server can run through `command` before anyone writes an adapter. |
| Keep flags explicit | Settings that work on one GPU can exhaust memory on another. Profiles record the exact choices. Hardware recommendations live in [skills](../skills/). |
| Separate machine output from the dashboard | Agents can read JSON without parsing terminal layouts. Users can change the view without changing their automation. |
| Keep profiles private and builds reproducible | A new clone starts empty. Contributors can publish a build recipe without publishing their active paths, listeners or secrets. |

## Profiles

A **profile** is a name for the arguments after `lct serve`. A **stack** groups profile names.
The CLI, terminal UI and video jobs use the same Click parser in [`serve.py`](../llamacpp_tuner/serve.py).
You can validate a command before downloading the model or installing the engine.

- [`cli.py`](../llamacpp_tuner/cli.py) expands `lct serve NAME` before parsing. Later options override
  saved values for one run. A new `--extra-args` replaces the whole string. Repeated `--env` entries
  accumulate and the last value for a key wins.
- [`profiles.py`](../llamacpp_tuner/profiles.py) reads profiles and stacks together, checks names and
  membership, and expands `${LCT_HOME}` when the path needs no quoting. `edit_profiles()` locks the
  directory so concurrent lct edits preserve each other's changes. Atomic replacement keeps readers
  from seeing a partial file. Text editors can bypass the lock. Rewrites drop comments.

[`cache.py`](../llamacpp_tuner/cache.py) keeps writable paths outside the Python package.

| Setting | Source checkout | Installed tool |
|---|---|---|
| `LCT_HOME` for models, builds, logs and server state | `tmp/` | `$XDG_CACHE_HOME/lct` or `~/.cache/lct` |
| `LCT_PROFILES` for private settings | ignored `profiles.toml` at the repo root | `$LCT_HOME/aliases.toml` |

Two profile files can share the same running servers by name. Set both variables to separate locations
for isolated tests. Profiles can launch arbitrary programs. Review [shared recipes](../examples/7900-xtx.toml)
before copying them. Use portable paths and loopback addresses in shared recipes. Keep secrets out of profiles.

## Server lifecycle

`lct serve` stays in the foreground, outside `lct ps`. Stop it with Ctrl+C.
`lct up` and the terminal UI share the same detached servers. They can outlive either interface.

1. **Select.** `lct up` expands stacks, removes duplicates and validates all selected arguments before
   starting any server. It reuses running servers with matching settings.
2. **Launch.** [`servers.py`](../llamacpp_tuner/servers.py) uses a lock to prevent duplicate starts.
   Each profile gets a new session. The child reads the checked arguments from standard input so a
   concurrent edit cannot change the launch. When a Linux systemd user manager is available, each
   server gets its own scope to isolate it from the caller's shutdown or memory failure.
3. **Track.** `$LCT_HOME/servers/NAME.json` records the process ID, creation time and a digest of the
   arguments. The digest lets `up` detect changed arguments without storing their values.
   Check external configs, model contents and inherited environment variables separately.
4. **Wait.** `up` reads `servers/NAME.log` for the ready message. A timeout leaves servers running.
   One failed member can leave others up. Use `lct ps --json` to check each process. A null URL means
   lct has yet to find an address.
5. **Stop.** `lct down NAME` checks process identity before sending SIGINT to the group. This protects
   unrelated jobs when the OS reuses a process ID. Bare `lct down` targets every managed server in this
   data directory.

## Model selection

For GGUF models, [`downloader.py`](../llamacpp_tuner/downloader.py) applies the same rules to Hugging Face
file listings during `pull` and cached files during `serve`. Serving resolves files offline. With
`--quant` or `--file`, the model argument always names a repository. A local path with the same name
cannot change that choice.

Quantization names are open-ended. Match the requested name exactly and require all shards. If several
models match, ask for `--file`. Never substitute a different quantization. Select vision projectors
separately. `huggingface_hub` handles transfers. For `lct import`, [`lora.py`](../llamacpp_tuner/lora.py)
merges an adapter into local base weights and produces a GGUF.

## Backends (Python)

For an installed TCP server that runs in the foreground, try [`--backend command`](usage.md#run-an-installed-server).
[`command.py`](../llamacpp_tuner/backends/command.py) splits quoted arguments without a shell and
substitutes `{host}` and `{port}`. It connects to the local TCP port and checks that the child or a worker
owns the listener. Another process could claim the port during startup. If ownership cannot be verified,
startup fails. Test the model separately through its API.

For a [built-in backend](usage.md#engines), lct can install the engine, map options and recognize its ready message.
To add one, create `llamacpp_tuner/backends/<name>.py`.
The [registry](../llamacpp_tuner/backends/__init__.py) supplies both CLI choices and log parsers.
Use [Strata](../llamacpp_tuner/backends/strata.py) as an example of the [Backend protocol](../llamacpp_tuner/backends/base.py).

| Hook | Responsibility |
|---|---|
| `validate(options)` | Reject incompatible flags with `UnsupportedOptionError` without reading models or starting processes. |
| `serve(model, options, env)` | Call `validate`, resolve inputs and pass an argument list to `run_process`. Keep hardware and sampling options explicit. |
| `setup(force, cmake_args, torch_index)` | Install the engine. Use `build_engine` for checkout recipes. |
| `address(line)` | Return the URL only for a distinctive ready message. Other engines' logs can reach this hook. Return `""` otherwise. |

Register the module in `BACKENDS`. Keep imports light because every CLI command loads the registry.
Raise exceptions in library code. The CLI and terminal UI turn them into messages the user can act on.
For inputs other than GGUF, check `profile()` and `NATIVE_INPUTS` in [`tui.py`](../llamacpp_tuner/tui.py).

### Engine-specific requests

- **Loom** can drop its model if generations overlap. [`messages.py`](../llamacpp_tuner/messages.py)
  queues them and translates Anthropic Messages. It streams the first tool call and buffers later calls
  by index to keep arguments together. An interrupted stream without a finish reason reports an error
  and skips the [chat checkpoint](../llamacpp_tuner/parking.py).
- **ComfyUI** runs under the `video` profile. [`video_cli.py`](../llamacpp_tuner/video_cli.py) checks the managed
  data directory and server before submitting [workflows](../llamacpp_tuner/video.py). The terminal UI
  omits ComfyUI profiles and their stacks from its library.

## Monitoring

`servers.py` reads CPU and RAM use with psutil. The terminal UI samples each GPU separately using
Linux sysfs for AMD and `nvidia-smi` for NVIDIA. The video memory check uses only the first AMD card
because adding free memory across devices would overstate what fits.

[`live.py`](../llamacpp_tuner/live.py) reads llama.cpp, Strata and Pyroclast request logs.
Strata adds slot and cache data from `/metrics`. Pyroclast logs only completed requests, so the UI
polls `/stats` during generation and clears active counters if polling fails.
[`tui_live.py`](../llamacpp_tuner/tui_live.py) plots speed per completed reply on Serve and per second on Live.
Engine timings can differ from client latency.

## Engine builds

Keep native patches, kernels, model conversions and config templates with the [engine](../engines/README.md).
A pinned upstream version and local changes let a fresh checkout rebuild the server without a separate fork.
Each folder's `README.md` should document the pin, toolchain, changes, artifacts and verification steps.
Give large files a source and a recipe. Document any gaps.

`build.sh` writes outputs under `$LCT_HOME` by default. Check each script before rebuilding.
Strata names builds by source tree hash and Loom accepts `--output`, so a profile can switch back by path.
Pyroclast installs over a fixed executable. Use a separate data directory to compare builds.

### From experiment to profile

1. **Experiment.** Keep scripts and small inputs in [`experiments/<study>/`](../experiments/README.md).
   Use [`bench/`](../bench/) for shared tools and `$LCT_HOME` for scratch.
2. **Measure.** Compare the same workload at temperature 1. Use greedy runs only to check exactness.
   Accept only identical tokens or differences due to rounding. Preserve weight, activation and
   key/value cache precision. Never skip or defer an expert. Verify drafts fully and leave
   reasoning uncapped. A lossy change needs explicit approval and a decision entry.
   Run long GPU benchmarks only on request.
3. **Adopt.** Record methods and results in `docs/<topic>-research.md`. Make `engines/` rebuild the
   change, point a profile in [`examples/`](../examples/) at it and record why in [DECISIONS.md](../DECISIONS.md).
   Never leave a required file or recipe only in `tmp/` or an unpublished branch.

## Verification

Use [CLI tests](../tests/test_cli.py) for option mapping, [profile tests](../tests/test_profiles.py)
for edits and [server tests](../tests/test_servers.py) for process identity.
[Command tests](../tests/test_command.py) run a CPU-only child and cover port races and shutdown.
Test rejected flags, missing files, unrelated log lines and interrupted requests when relevant.

Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run pyright`.
