# lct

Run local model servers from a terminal or a coding agent. Download an exact GGUF, save a launch command, start several servers together and watch requests in a terminal UI. Use a built-in backend or bring an executable you already have.

**For agents** read [Run a local model](skills/run-local-model/SKILL.md). For engine developers, see [how to add a backend](docs/architecture.md#backends-python). Hardware-specific builds and [measurements](skills/tune-local-model/references/host-7900xtx.md) are optional.

## First chat

Use Linux or macOS with Python 3.11+, [uv](https://docs.astral.sh/uv/) and Git. On Windows use a Linux environment. The process manager needs POSIX signals and file locks. Check disk space before downloading models and review their terms.

```bash
uv tool install git+https://github.com/blackhat-7/llamacpp-tuner
lct setup
lct pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --quant Q4_K_M --no-mmproj
lct save chat Qwen/Qwen2.5-0.5B-Instruct-GGUF --quant Q4_K_M --no-mmproj --host 127.0.0.1 --port 8080
lct up --timeout 120 chat
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name a moon of Mars in one word."}],"max_tokens":64}'
lct down chat
```

From a clone, use `uv run lct` in place of `lct` throughout. The example uses a small text model. If you already have a GGUF, use `lct serve /absolute/path/model.gguf --host 127.0.0.1 --port 8080` and stop it with Ctrl+C.

`lct setup` looks for `llama-server` on PATH and then in its cache. If neither exists, it looks for a llama.cpp release for the platform. NVIDIA uses CUDA on x86-64 when `nvidia-smi` is present. Other Linux machines use Vulkan. macOS uses Metal. A release must exist for the OS and architecture.

- Check the devices listed by setup. With no GPU available, try CPU inference with `--extra-args '-dev none'` on a compatible build.
- To choose a binary, pass `--server /path/to/llama-server`. For a source build, install CMake, a compiler and the backend's development tools. Example for Vulkan, `lct setup --force --cmake-arg=-DGGML_VULKAN=ON`.
- `lct pull` verifies the requested quantization and fetches every shard. Use `--file exact/name.gguf` instead of `--quant` to disambiguate. For vision, omit `--no-mmproj` on both commands. Pick a projector with `--mmproj-file` when pulling and `--mmproj PATH` when serving.
- `lct serve` resolves files offline. With `--quant` or `--file`, MODEL is always a repository ID. For a local file, give its path alone. Use absolute paths in saved profiles so they work from any directory.
- Set environment variables with repeated `--env NAME=VALUE`. Use `--no-keep-awake` to skip keeping idle AMD devices powered.

## Run another engine

Use `command` with any installed server that runs in the foreground and listens on a local TCP port. No Python changes or `lct setup` required. Replace MODEL with the argument your engine expects.

```bash
lct save experiment vllm --backend command --port 8000 \
  --extra-args 'serve MODEL --host {host} --port {port}'
lct up --timeout 120 experiment
lct ps --json
lct down experiment
```

The executable is resolved on PATH or by its path. lct splits `--extra-args` into words using shell quoting, then replaces literal `{host}` and `{port}` inside each word. It never invokes a shell. Specify a local IP or `localhost` for `--host` (default `127.0.0.1`). The port is required. **Pass the bind options your engine needs.** lct only substitutes the placeholders you include. The engine controls its actual listeners, authentication and API.

lct checks that the port accepts connections and that the executable or one of its workers owns the listener. If the OS denies access to that information, startup fails. Check the engine's own health endpoint and send a small request before using it. For built-in backends, lct reads the engine's ready message. Request metrics depend on the engine.

## Profiles and stacks

A profile stores the arguments after `lct serve`. Use `lct save --force NAME ...` to replace one. `lct profiles` shows the active file and all names. Edit that file to group profiles under `[stacks]` after the profile lines. Use separate ports. Check combined memory needs before starting the stack.

```toml
chat = '"/models/my chat.gguf" --host 127.0.0.1 --port 8080'
embed = '/models/embed.gguf --host 127.0.0.1 --port 8081 -e "--embedding --pooling last"'

[stacks]
local = ["chat", "embed"]
```

| Task | Command |
|---|---|
| Override a profile for one foreground run | `lct serve chat --ctx 8192` |
| Start both servers and wait up to 120 seconds | `lct up --timeout 120 local` |
| Monitor, edit or copy profiles | `lct tui` |
| Stop just those servers | `lct down local` |
| Read the file path, names and stack members | `lct profiles --json` |
| Read downloaded file paths, sizes in bytes and projector flags | `lct models --json` |
| Read managed PIDs, URLs and memory in bytes | `lct ps --json` |

`up` without a timeout waits until each server announces readiness or exits. A timeout leaves servers running. Check `lct ps` and `servers/NAME.log` in the data directory. A null JSON URL means the address is unknown. Foreground runs are outside `ps`. Bare `lct down` stops **all** managed servers in this data directory.

Editing a profile leaves its running server unchanged. If `up` detects different launch arguments, check who is using that server before running `lct down NAME` and `lct up NAME`. Servers started with older lct versions may lack this check. Each profile can appear once per stack.

| Location | Installed tool | Source checkout |
|---|---|---|
| Data (`LCT_HOME`) | `$XDG_CACHE_HOME/lct` or `~/.cache/lct` | `tmp/` |
| Profiles (`LCT_PROFILES`) | `aliases.toml` inside the data directory | ignored `profiles.toml` at the repo root |

Use `LCT_PROFILES` to choose a persistent file outside the cache. Changing only this file still shares running servers by name. Use separate `LCT_HOME` directories for independent deployments. Profile edits rewrite TOML and drop comments. For portable paths, write `${LCT_HOME}/...` when the data path needs no shell quoting. Otherwise use quoted absolute paths.

Profiles can run arbitrary programs. Review imported files before starting them. Keep secrets out of profiles and logs. The [7900 XTX recipes](examples/7900-xtx.toml) require specific builds, models and devices. Copy only the entries you need. **Upgrading an old checkout?** Back up your tracked `profiles.toml` before pulling and restore it as your private file. Fresh clones start empty.

## Engines

| Backend | Runs | Set up |
|---|---|---|
| `command` | an installed TCP server | install the engine separately |
| `pyroclast` | Nano with native MXFP4 on Linux gfx1100 | [build and model requirements](engines/pyroclast/README.md) (clone) |
| `llama` (default) | GGUF supported by your llama.cpp build | `lct setup` |
| `strata` | big mixture-of-experts models: hot experts on the GPU, the rest on the CPU | `lct setup --backend strata` (clone) |
| `loom` | AMD's engine, with our tuned Inkling-2-Mini package | `lct setup --backend loom` (clone) |
| `jeeves` | PostHog's reasoning classifier, on PyTorch | `lct setup --backend jeeves` |
| `comfyui` | MiniMax H3 video (see [Video](#video)) | `lct setup --backend comfyui` |

- **Strata** serves a run config: `lct serve strata-config.json --backend strata --port 6868`.
- **Loom** serves a package directory, with `loom-serve` in a `venv` beside it:
  `lct serve ~/loom/Inkling-2-Mini --backend loom --extra-args '--preset=chat --device=amdgpu'`. lct adds
  Anthropic's `/v1/messages` for Claude Code, runs one generation at a time, and turns io_uring off for Loom, so
  it needs no sudo.
- **Jeeves** answers `POST /v1/systemone`, not the OpenAI API; `--ctx` becomes its `--max-len`. Set it up with
  `--torch-index https://download.pytorch.org/whl/rocm7.2` on AMD, then
  `lct pull PostHog/jeeves --all` and `lct serve PostHog/jeeves --backend jeeves --ctx 4096`.

Our engine builds, each pinned and rebuilt from [`engines/`](engines/README.md):

```bash
uv run lct setup --backend strata      # Strata v0.2.9 + our 33 patches, and run configs
engines/strata/qwen4/build.sh          # Strata v0.2.26 + our patches for Qwen4-35B-A3B, model files, configs
uv run lct setup --backend loom        # the tuned Inkling-2-Mini Loom package
engines/llama.cpp/build.sh b12415-vk   # a named llama.cpp build that a profile points at
```

They are tuned for an RX 7900 XTX, with an RTX 4070 as Strata's helper. Each folder's README says what to change
for other hardware. How the pieces fit: [`docs/architecture.md`](docs/architecture.md).

## Video

`lct video` makes and edits clips with sound using [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) on
[ComfyUI](https://github.com/Comfy-Org/ComfyUI): dialogue with lip sync, effects and music in one pass, 4-15 s
at 24 fps. It needs a 24 GB GPU, ffmpeg and about 80 GB of disk.

```bash
lct setup --backend comfyui --torch-index https://download.pytorch.org/whl/rocm7.2   # AMD; omit the index on NVIDIA
lct video make "a fox runs through snow at dusk" --seconds 5 --quality draft
lct video make --prompt-file shot.txt --photo me.jpg --seconds 10 --aspect 9:16
lct video edit clip.mp4 --prompt-file change.txt   # new dialogue, person, outfit or style
lct video extend clip.mp4 --prompt-file next.txt --seconds 6
lct video upscale clip.mp4                         # to 1080p
lct video join a.mp4 b.mp4 --out film.mp4
lct down video                                     # free the GPU
```

- `--quality`: `draft` (~480p, a quick preview), `standard` (768p, H3's native size) or `high` (upscaled to 1080p).
- H3 wants MiniMax's prompt format: `lct video guide` prints it. The [`make-video`](skills/make-video/SKILL.md)
  skill lets an agent plan, write, run and check whole videos.
- The first job starts ComfyUI. Check available VRAM first. The built-in free-memory check covers the first AMD GPU on Linux.
- Clips stay in `comfyui/data/output/video` in the cache directory. Commercial use of H3 output needs a licence
  from MiniMax.
- On AMD, give the `video` profile `--extra-args '--disable-pinned-memory --disable-smart-memory'`. Without them,
  ComfyUI crashed when it swapped models, or ran out of memory encoding frames.

## Terminal UI

`lct tui` opens **Serve** (`1`). Select a profile or stack with the arrow keys or `j` and `k`.
Press `Enter` to start or stop it. Switch to **Live** (`2`) to watch requests, speed and context use.
Press `q` to quit. Servers keep running.

Serve keeps the running server visible as you browse. From 112 columns and 32 rows, the library and
selection appear side by side. Search prefers exact names, even when a stack contains the same profile.

Serve follows the busiest model. From 112 columns and 38 rows, after four replies with speed data,
each bar shows one completed reply from that model. Violet marks tool calls. Lime marks other replies.
The gauges reflect the available engine counters. Pyroclast shows how much of the last prompt it reused
and the share of experts in VRAM. Strata shows the busiest slot’s context use and expert cache hits.

Live samples generation once a second. On wide screens it splits the last completed Pyroclast prompt
into reused and fresh tokens. Single-slot reports include prompt-read speed. Multi-slot read timing
includes queue delays, so LCT omits that rate.

Live summarizes the last 100 completions. The median and p95 use reported durations only, with the
maximum shown below 20 timed requests. A tilde marks an estimate based on Pyroclast's read time and
rounded generation rate. These are engine timings. Client latency and time to first token can differ.
Check the finish reasons for length limits and disconnects.

Both views show CPU, RAM and each supported GPU. AMD readings come from Linux sysfs. NVIDIA needs
`nvidia-smi` on the host. Both views keep your terminal’s font and background.
Serve shows server addresses. Check what is visible before sharing your screen.

| On Serve | Keys |
|---|---|
| Collapse or expand the server overview on wide screens | `Space` with the library focused |
| Switch between all entries, profiles and stacks | `s` or click a category |
| Hide missing models and stacks that need them | `a` to toggle Local only |
| Jump between running servers | `r` or click the running server |
| Reload profiles, downloads and servers started in another session | `F5` |
| Filter by name, model or backend | `/` to type, `Enter` to browse matches, `Esc` to clear |
| Edit a profile | `Tab` to settings, `Enter` to edit or save, `Esc` to cancel |
| Copy the selected profile or create one | `n` |
| Delete a profile | `d`, then `y` to confirm |
| Open a stack member without starting it | Select the stack, then `Tab`, choose a member and press `Enter` |
| Copy the displayed `lct up` or `lct down` command | `w` or click the command |
| Copy the selected server URL | `c` in terminals that support clipboard access |
| Show or hide server output | `o` (drag the divider to resize) |

Use `lct pull` for downloads, `llama-bench` for benchmarks and [`lct video`](#video) for clips.

## Agent skills

Open the matching guide in this repo, or copy its complete folder (including references) into your agent’s skills directory. The Git checkout contains the guides and benchmark scripts. The installed CLI works independently.

| Guide | Use it to |
|---|---|
| [Select](skills/select-local-model/SKILL.md) | compare candidates for your workload and hardware |
| [Run](skills/run-local-model/SKILL.md) | install, launch, verify and stop servers |
| [Tune](skills/tune-local-model/SKILL.md) | measure real requests and compare engines at fixed quality |
| [Make video](skills/make-video/SKILL.md) | plan and verify H3 clips |

## More

- **LoRA adapters:** `lct import ./adapter --name house-style --quant Q4_K_M` turns a PEFT adapter into one
  quantized GGUF and a profile. Pull the base model first (`lct pull Qwen/Qwen3-4B --all`; `--base` picks
  another). It needs a llama.cpp source build, and the first run spends several minutes on a Python env.
- **Agent logs:** `lct logs export > prompts.jsonl` prints your prompts and subagent briefs from the logs of
  Claude Code, Pi, opencode and Codex, one JSON row per message.
- **Research:** write-ups in [`docs/`](docs/), tools in [`experiments/`](experiments/README.md).
