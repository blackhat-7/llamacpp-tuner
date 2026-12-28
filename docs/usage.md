# Using lct

Start with the [first chat](../README.md#first-chat). Add `--help` to any command to see its options.

- **Get started** · [Installation](#installation) · [Models](#models) · [Paths and upgrades](#paths-and-upgrades)
- **Run servers** · [Profiles and stacks](#profiles-and-stacks) · [Engines](#engines) · [Your own server](#run-an-installed-server) · [Terminal UI](#terminal-ui)
- **More tasks** · [Video](#video) · [LoRA adapters](#lora-adapters) · [Agent logs](#agent-logs) · [Troubleshooting](#troubleshooting)

## Installation

Use Linux or macOS with Python 3.11+, Git and [uv](https://docs.astral.sh/uv/). On Windows, run lct in a Linux environment. Server management needs POSIX signals and file locks.

```bash
uv tool install git+https://github.com/blackhat-7/llamacpp-tuner
lct setup
```

**Running from a clone?** Use `uv run lct` throughout. Each installation has its own [files and servers](#paths-and-upgrades) by default.

### Choose a llama.cpp build

`lct setup` looks for `llama-server` on `PATH`, then in the lct cache. If it finds neither, it looks for a release for your system.

| System | Release |
| --- | --- |
| Linux x86-64 with `nvidia-smi` on `PATH` | CUDA |
| Other Linux systems | Vulkan |
| macOS | Metal |

Check the binary path and devices that setup prints.

- **Install a new release** with `lct setup --force`.
- **Build from source** if no release fits. Install CMake, a compiler and your GPU's development tools. For Vulkan, run `lct setup --force --cmake-arg=-DGGML_VULKAN=ON`.
- **Pick a specific build** with `--server /path/to/llama-server` on `lct serve` or `lct save`. A binary on `PATH` otherwise takes priority, even after a rebuild.

## Models

Check the model's terms, disk space and available memory before downloading. The [model selection guide](../skills/select-local-model/SKILL.md) covers hardware and workload choices.

### Download and run a GGUF

`lct pull` downloads from Hugging Face. `lct serve` looks up the files offline and runs in the foreground. Press `Ctrl+C` to stop it.

```bash
lct pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --quant Q4_K_M --no-mmproj
lct serve Qwen/Qwen2.5-0.5B-Instruct-GGUF --quant Q4_K_M --no-mmproj --host 127.0.0.1 --port 8080
```

| What you have | How to select it |
| --- | --- |
| A repository and a quantization | Use `--quant Q4_K_M` on both commands. lct requires a match and fetches every part of a split file. |
| Several files with that quantization | Replace `--quant Q4_K_M` with `--file folder/exact-name.gguf` on both commands. One shard identifies the whole set. |
| A local file | Run `lct serve /absolute/path/model.gguf --host 127.0.0.1 --port 8080`. Omit `--quant` and `--file`. Either flag makes the model name a repository ID. |
| Jeeves or a LoRA base model | Run `lct pull owner/repo --all` to download the whole repository. |

### Enable image input

A vision projector connects the image encoder to the language model. For a compatible llama.cpp model, omit `--no-mmproj` on both commands. If the repository has one projector, lct selects it automatically.

- **Choose a projector** with `--mmproj-file exact-name.gguf` on `pull`. On `serve`, pass `--mmproj /absolute/path/to/projector.gguf` using the path printed by `pull`. Use this explicit path for local GGUFs too.
- **Keep the projector on the CPU** with `--no-mmproj-offload` on `serve`.
- **Use text only** with `--no-mmproj` on both commands, even when a projector is already on disk.

## Profiles and stacks

A **profile** saves the arguments after `lct serve`. A **stack** groups profiles so you can start or stop them together. Fresh clones have no profiles.

### Save a launch

Use an absolute path so the profile works from any directory. Saving checks the options. Launching checks the files.

```bash
lct save chat "/models/my chat.gguf" --host 127.0.0.1 --port 8080
lct up --timeout 120 chat
lct ps
```

`up` starts a background server and waits until it reports an address or exits. The wait has no time limit by default. **A timeout leaves the server running.** Check `lct ps` and the [server log](#troubleshooting) before retrying.

For an OpenAI-compatible chat server, check `/v1/models` at the reported address. Use the returned model ID in a short [chat request](../README.md#first-chat). When finished, run `lct down chat`.

> **Stop by name.** Bare `lct down` stops every managed server in this data directory, including servers started in another session.

### Change a launch

| Task | Command or option |
| --- | --- |
| Try a different context size once, in the foreground | `lct serve chat --ctx 8192` after freeing the port |
| Replace the saved arguments | `lct save --force chat /models/new.gguf --host 127.0.0.1 --port 8080` |
| Pass native engine flags | `--extra-args '--embedding --pooling last'` or `-e` with the same quoted string |
| Set process variables | Repeat `--env NAME=VALUE`. The last value for each name wins. |
| Let idle AMD GPUs suspend | `--no-keep-awake` |

Put temporary overrides **after** the profile name. For a single value like `--ctx`, the last value wins.

Saved edits take effect on the next launch. If `up` reports different settings, check who is using the server before running `lct down chat` and `lct up chat`. The check compares launch arguments only. Verify external files, inherited variables and servers started with older lct versions separately.

### Start several servers

Run `lct profiles` to find the active file. Put profiles before `[stacks]`. Give each server a different port and check that they fit in memory together. List each member once per stack.

```toml
chat = '"/models/my chat.gguf" --host 127.0.0.1 --port 8080'
embed = '/models/embed.gguf --host 127.0.0.1 --port 8081 -e "--embedding --pooling last"'

[stacks]
local = ["chat", "embed"]
```

Run `lct up --timeout 120 local` to start both and `lct down local` to stop both. You can also pass separate names, as in `lct up chat embed`.

### Inspect state from a script

| Command | JSON output |
| --- | --- |
| `lct profiles --json` | File `path`, profile names and stack members |
| `lct models --json` | One row per downloaded GGUF file with `path`, `size_bytes` and `projector` |
| `lct ps --json` | One row per managed server with `name`, `pid`, `url`, `ram_bytes` and `vram_bytes` |

Run these on the server host. A `null` URL means lct has no listening address yet. Foreground runs stay outside `ps`. Per-process GPU memory can read as zero when the driver doesn't report it.

## Paths and upgrades

| Location | Installed tool | Source checkout |
| --- | --- | --- |
| Data directory (`LCT_HOME`) | `$XDG_CACHE_HOME/lct` or `~/.cache/lct` | `tmp/` at the repo root |
| Profile file (`LCT_PROFILES`) | `aliases.toml` in the data directory | Private `profiles.toml` at the repo root |

- Set `LCT_PROFILES` to keep profiles outside the cache. Files that share `LCT_HOME` also share running servers by name. Set both variables to separate locations for independent deployments.
- Use quoted absolute paths for files with spaces. Inside a profile, `${LCT_HOME}` expands to the data directory if that directory needs no shell quoting.
- Review imported profiles before launching. They can run programs. Keep secrets out of profiles and logs. CLI and terminal UI edits rewrite the TOML file and drop comments.
- **Upgrading an older clone** with a tracked `profiles.toml`? Back it up outside the repo before pulling. Restore it at the repo root as your private file.

## Engines

Choose an engine with `--backend` on `setup`, `serve` or `save`. The engine determines what to pass as `MODEL` in `lct serve MODEL`.

| Backend | MODEL | Setup |
| --- | --- | --- |
| `llama` (default) | GGUF file or downloaded repository | [Install llama.cpp](#installation) |
| `command` | An installed executable | [Run an installed server](#run-an-installed-server) |
| [`strata`](../engines/strata/README.md) | JSON run config with model paths and context size | `uv run lct setup --backend strata` |
| [`loom`](../engines/loom/README.md) | AMD model package directory | `uv run lct setup --backend loom` |
| [`pyroclast`](../engines/pyroclast/README.md) | Nano target GGUF on Linux gfx1100 | `uv run lct setup --backend pyroclast` |
| `jeeves` | Classifier weights in a directory or full repository | `lct setup --backend jeeves` |
| `comfyui` | Managed ComfyUI data directory | [Set up video](#video) |

Strata, Loom and Pyroclast setup need a clone. The [build recipes](../engines/README.md) target an RX 7900 XTX, sometimes paired with an RTX 4070. Review the [example profiles](../examples/7900-xtx.toml) and copy only the entries that match your build, files and devices.

### Run an installed server

Use `command` with an executable on `PATH` or at an absolute path. It must stay in the foreground and listen on a local TCP port. Skip `lct setup`. For vLLM, replace `MODEL` with the model you want to serve.

```bash
lct save experiment vllm --backend command --port 8000 \
  --extra-args 'serve MODEL --host {host} --port {port}'
lct up --timeout 120 experiment
lct ps --json
```

- **Address** · `--port` is required. Use a local IP or `localhost` for `--host`. The default is `127.0.0.1`.
- **Arguments** · Include the engine's own bind flags. lct splits `--extra-args` using shell quoting, substitutes `{host}` and `{port}` in each word and runs the program without a shell. The engine controls its listeners and authentication.
- **Readiness** · lct checks that the port accepts connections and that the program or a worker owns it. Check the engine's health endpoint and send a small request. Stop with `lct down experiment`.

### Run Strata or Loom

After setup, run one example from the clone root. Both assume the default data directory and use port 6868.

```bash
uv run lct serve tmp/strata/configs/strata-swift-mixb-dual.json --backend strata --host 127.0.0.1 --port 6868
```

```bash
uv run lct serve tmp/loom/kv8-r3v --backend loom --host 127.0.0.1 --port 6868 \
  --extra-args '--preset=xtx-park --device=amdgpu --pool_backing=elastic --weight_slab_bytes=32mib'
```

Loom takes its context and drafting settings from the preset. Keep `venv/bin/loom-serve` beside the package directory. lct adds Anthropic's `/v1/messages`, queues generations one at a time and disables `io_uring` for Loom so launches need no sudo.

### Run Jeeves

PostHog's classifier uses `POST /v1/systemone`. lct maps `--ctx` to Jeeves's `--max-len`. For AMD, add a compatible PyTorch index to setup, such as `--torch-index https://download.pytorch.org/whl/rocm7.2`.

```bash
lct setup --backend jeeves
lct pull PostHog/jeeves --all
lct serve PostHog/jeeves --backend jeeves --ctx 4096 --host 127.0.0.1 --port 8080
```

## Terminal UI

Run `lct tui`. Press `1` for **Serve**, `2` for **Live** and `q` to quit. Servers keep running. Use the CLI for downloads and [video](#video). The library hides ComfyUI profiles and stacks that include them.

### Serve keys

| Task | Keys |
| --- | --- |
| Select a profile or stack and start or stop it | `↑` / `↓` or `j` / `k`, then `Enter` |
| Search names, models or backends | `/` to type, `Enter` to browse, `Esc` to clear. Search selects an exact match first. |
| Cycle through all entries, profiles and stacks | `s` |
| Toggle **Local only** to hide missing models | `a` |
| Jump between running servers | `r` |
| Reload profiles, downloads and servers | `F5` |
| Edit settings | `Tab` to settings, `Enter` to edit or save, `Esc` to cancel |
| Inspect a stack member without starting it | Select a stack, press `Tab`, choose the member and press `Enter` |
| Copy a profile or create one | `n` |
| Delete a stopped profile outside any stack | `d`, then `y` |
| Copy the displayed command or server URL | `w` for the command, `c` for the URL in supported terminals |
| Show or hide output | `o`. Drag the divider to resize. |
| Collapse or expand the overview | `Space` in the library on wide screens with output hidden |

### Read the charts

- **Serve** follows the busiest server as you browse. At 112 columns and 32 rows the library and settings sit side by side. At 38 rows, after four replies with speed data, each bar shows one reply's speed in tokens per second. Violet marks tool calls and lime marks text.
- **Live** samples generation every second across servers. It summarizes the last 100 completions. Only timed requests count toward the median and 95th percentile. Below 20 timed requests it shows the maximum instead. Check finish reasons for length limits and disconnects.
- **Pyroclast** reports experts in GPU memory and how much of the last prompt it reused. On wide screens Live separates reused and fresh tokens. Multi-slot timings include queue delays, so only single-slot reports show prompt-read speed. A `~` marks estimates from read time and rounded generation speed.
- **Strata** shows the fullest slot's context use and expert cache hits.

Counters vary by engine. Measure time to first token at the client. Both views show CPU, RAM and each supported GPU. AMD readings use Linux sysfs. NVIDIA requires `nvidia-smi` on the host. Serve displays server addresses, so check the screen before sharing it.

## Video

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) on [ComfyUI](https://github.com/Comfy-Org/ComfyUI) makes 4–15 second clips with sound at 24 fps. Plan for a 24 GB GPU, about 80 GB of disk, `ffmpeg` and `ffprobe`. Review MiniMax's terms before commercial use.

### Set up once

On NVIDIA, run `lct setup --backend comfyui`. On AMD, choose the PyTorch index for your ROCm version. This example uses ROCm 7.2.

```bash
lct setup --backend comfyui --torch-index https://download.pytorch.org/whl/rocm7.2
```

Setup downloads the models and creates the `video` profile. On AMD, append `--extra-args '--disable-pinned-memory --disable-smart-memory'` to the profile's arguments to avoid crashes during model swaps and frame encoding.

### Render a draft

```bash
lct video status
lct video guide
lct video make "A fox runs through snow at dusk" --quality draft --seconds 5 --out clip.mp4
```

Check free GPU memory before rendering. The built-in check covers the first AMD GPU on Linux. The first render starts ComfyUI. Run **`lct down video`** after the last render to free the GPU.

| Task | Command |
| --- | --- |
| Use a reference photo and a vertical frame | `lct video make --prompt-file shot.txt --photo me.jpg --seconds 10 --aspect 9:16` |
| Change dialogue or style | `lct video edit clip.mp4 --prompt-file change.txt` |
| Continue the action | `lct video extend clip.mp4 --prompt-file next.txt --seconds 6` |
| Upscale to 1080p | `lct video upscale clip.mp4` |
| Join clips end to end | `lct video join a.mp4 b.mp4 --out film.mp4` |

`--quality draft` previews at about 480p. The default `standard` renders at 768p. `high` adds a 1080p upscale. Renders stay under `comfyui/data/output/video` in the data directory. Use `--out` to save a copy.

For reference photos, audio or edits, run `lct video guide --ref`. See the [video guide](../skills/make-video/SKILL.md) for worked prompts and checks.

## LoRA adapters

Use a [llama.cpp source build](#choose-a-llamacpp-build) for the conversion scripts. Download the base weights that match your PEFT adapter. Allow space for temporary 16-bit files and a few minutes for the first Python environment.

```bash
lct pull Qwen/Qwen3-4B --all
lct import ./adapter --name house-style --quant Q4_K_M
lct serve house-style
```

`import` reads the base model from `adapter_config.json`. Override it with `--base` and a local directory or downloaded repository. It merges the adapter, writes one quantized GGUF under `models/imported/` and saves the profile. Use `--force` only to replace both.

## Agent logs

Run `lct logs export > prompts.jsonl` to export human prompts and subagent briefs from local Claude Code, Pi, opencode and Codex logs. Each line contains one JSON object. Keep the file private. It can include full prompts, project paths and session details.

## Troubleshooting

For background servers, check `lct ps` and read `servers/NAME.log` in the [data directory](#paths-and-upgrades). The next launch replaces the log.

| Symptom | What to check |
| --- | --- |
| Setup finds no GPU | Check the driver and listed devices. On a compatible llama.cpp build, try CPU inference with `--extra-args '-dev none'`. |
| Model missing or ambiguous | Check `lct models --json`. Match the repository and file exactly. If shards are missing, repeat `lct pull` for the same file. |
| A profile disappeared | Check the path in `lct profiles`, your installation and both environment variables. In the terminal UI press `F5` and check **Local only**. |
| Startup timed out | Check whether the model is still loading before starting another copy. Check free memory on each GPU and the server log. |
| A custom server fails its listener check | Check for port conflicts. The program must stay in the foreground and own the port directly or through a worker. Startup fails if the OS hides ownership. |
| Video setup is incomplete | Run `lct video status`. Check the `video` profile points at the managed `comfyui/data` directory. Repeat setup to fetch missing files. |
