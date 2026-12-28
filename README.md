# lct

lct runs large open models fast on your own hardware, mainly for coding agents. It sets up the engines, downloads
exact model files and serves them, several at once. The repo also holds the engine work behind the speed: our
patches and GPU kernels, model packs and drafters, and the measurements behind each change.

**Quality rule:** a speedup must give the same tokens, or differ only by rounding. Speeds are measured at
temperature 1, the setting clients use. (Loom's 8-bit KV cache is older than this rule; see `DECISIONS.md`.)

## Highlights

- **Strata with 33 patches of ours:** faster decode kernels for RX 7900 GPUs (gfx1100), a CUDA plugin that lets an
  NVIDIA card run experts beside the AMD one, and a disk tier that restores a 200K-token chat in 3.9 s, not 70 s.
- **Strata for Qwen4:** upstream v0.2.26 with three patches of ours: the RTX 4070 as expert helper, lean drafter
  files (1 GiB more expert cache) and `high` thinking kept at `xhigh`. Lossless: a lossy gfx11 default (8-bit
  hyper-connection weights) and a token-0 bug are switched off.
- **Loom (AMD's engine), tuned:** 8-bit KV cache, a faster attention kernel, a 4,096-token drafter window and
  exact top-k sampling (+29-48% at temperature 1).
- **Several agents on one GPU:** lct parks each finished Loom chat in RAM (a 189K-token chat is back in 3.7 s,
  not 96 s) and adds Anthropic's Messages API for Claude Code.
- **Model parts:** mixed-precision expert packs, expert profiles from routing traces, and a self-distilled MTP
  drafter (published on Hugging Face).
- **Fixes and research:** a fix for a ROCm runtime crash (about 1 in 90 Strata requests), measured write-ups in
  [`docs/`](docs/), GPQA Diamond runs and agent replays.

## Sample speeds

Measured on one desktop: Radeon RX 7900 XTX 24 GB, GeForce RTX 4070 12 GB, Core i5-13600K, 96 GB DDR5-4800.
One chat, temperature 1, tokens per second:

| Model | Engine and GPUs | Code / prose | Context |
|---|---|---|---|
| Qwen4-35B-A3B UD-Q6_K_XL | Strata v0.2.26 with our patches, both GPUs | 139-170 / 107-110 | 4 chats x 256K, or 1M |
| Qwen4-35B-A3B UD-Q6_K_XL | llama.cpp b12974 Vulkan, both GPUs | 79-82 / 71 | 64K |
| Inkling-2-Mini UD-Q4_K_XL | Loom with our changes, 7900 XTX alone | 171 / 132 | 204,800 |

- Qwen4 on Strata with four chats writing at once (the older PR #7774 build, XTX alone): 44-53 / 38-46 each.
- Qwen3.8-Flash-Next 125B-A6B (Strata with our patches, both GPUs, 262K) is left out until it is measured again
  at temperature 1.

## Install

You need [uv](https://docs.astral.sh/uv/), `git` and your GPU driver. No compiler, no CUDA toolkit.

```bash
uv tool install git+https://github.com/blackhat-7/llamacpp-tuner
lct setup
```

From a clone, put `uv run` before each command (`uv run lct setup`). Data goes in `~/.cache/lct`, or in `tmp/`
in a clone; `LCT_HOME` moves it.

`lct setup` uses `llama-server` from `PATH`, or downloads the newest prebuilt llama.cpp for your GPU:

| GPU | Build | Needs |
|---|---|---|
| NVIDIA | CUDA 12, runtime included (~765 MB) | driver 570 or newer |
| AMD, Intel | Vulkan (~32 MB) | Vulkan driver: Arch `vulkan-radeon`/`vulkan-intel`, Ubuntu `mesa-vulkan-drivers` |
| Apple silicon | Metal (~12 MB) | nothing |

It lists the GPUs llama.cpp can use. `(none)` means a missing driver: install it, then run `lct setup --force`.
Run that again after you change GPU vendor.

To build from source, pass CMake flags: `lct setup --cmake-arg=-DGGML_VULKAN=ON` (with `nvcc` installed, it
builds CUDA). This needs a compiler and, for Vulkan, its headers:

```bash
sudo pacman -S git cmake base-devel vulkan-headers shaderc spirv-headers        # Arch
sudo apt install git cmake build-essential libvulkan-dev glslc spirv-headers    # Debian/Ubuntu
```

## Use

```bash
lct pull owner/model-GGUF --quant Q6_K             # exact quant name: no allowlist, no fallback
lct pull owner/model-GGUF --file model-Q6_K.gguf   # when a quant matches several files
lct serve owner/model-GGUF --quant Q6_K --ctx 32768 --extra-args "-ngl all -fa on"
lct serve /models/model.gguf --extra-args "-ngl all"
lct models                                         # list downloaded files
```

- `serve` works offline. It passes only the options you give; the rest stay at llama.cpp's defaults.
- A repository's vision projector downloads with the model (`--no-mmproj` skips it; `--mmproj PATH` sets one).
- `--env NAME=VALUE` sets a variable for the server. `--server PATH` runs another llama-server build.
- On AMD, a running server keeps the GPU awake (`--no-keep-awake` turns this off). An idle card with no display
  powers down after ~5 s, which makes a Vulkan server 10-20% slower.

### Profiles and stacks

Save `serve` arguments under a name: in `profiles.toml` in a clone, or `aliases.toml` in the cache directory.
Write paths in the cache directory as `${LCT_HOME}/...`, so the file works on any machine. A `[stacks]` table
groups profiles that run together.

```toml
qwen = "owner/model-GGUF --quant Q6_K --ctx 32768 --extra-args '-ngl all -fa on'"
embed = "Qwen/Qwen3-Embedding-0.6B-GGUF --file Qwen3-Embedding-0.6B-Q8_0.gguf --server ${LCT_HOME}/llama.cpp-b12415-vk/llama-server --port 6870"

[stacks]
local = ["qwen", "embed"]
```

```bash
lct serve qwen --ctx 65536   # options after the name replace the profile's (--extra-args as a whole)
lct up local                 # start a stack in the background; waits until all servers listen
lct ps                       # running servers: name, address, RAM
lct down qwen                # stop one; `lct down` alone stops all
```

Servers keep running after `lct up` exits. Their logs are in `servers/<name>.log` in the cache directory. The
repo's own profiles listen on `0.0.0.0` with no API key, for a private network. Elsewhere, use
`--host 127.0.0.1` or an `--api-key` in `--extra-args`.

## Engines

| Backend | Runs | Set up |
|---|---|---|
| llama.cpp (default) | any GGUF | `lct setup` |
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
- The first job starts ComfyUI. A job does not start while another server holds the GPU.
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
| Filter by name, model or backend | `/` to type, `Enter` to browse matches, `Esc` to clear |
| Edit a profile | `Tab` to settings, `Enter` to edit or save, `Esc` to cancel |
| Copy the selected profile or create one | `n` |
| Delete a profile | `d`, then `y` to confirm |
| Open a stack member without starting it | Select the stack, then `Tab`, choose a member and press `Enter` |
| Copy the displayed `lct up` or `lct down` command | `w` or click the command |
| Copy the selected server URL | `c` in terminals that support clipboard access |
| Show or hide server output | `o` (drag the divider to resize) |

Use `lct pull` for downloads, `llama-bench` for benchmarks and [`lct video`](#video) for clips.

## More

- **LoRA adapters:** `lct import ./adapter --name house-style --quant Q4_K_M` turns a PEFT adapter into one
  quantized GGUF and a profile. Pull the base model first (`lct pull Qwen/Qwen3-4B --all`; `--base` picks
  another). It needs a llama.cpp source build, and the first run spends several minutes on a Python env.
- **Agent logs:** `lct logs export > prompts.jsonl` prints your prompts and subagent briefs from the logs of
  Claude Code, Pi, opencode and Codex, one JSON row per message.
- **Skills:** [`select-local-model`](skills/select-local-model/SKILL.md) and
  [`tune-local-model`](skills/tune-local-model/SKILL.md) hold model choice and tuning advice for agents.
- **Research:** write-ups in [`docs/`](docs/), tools in [`experiments/`](experiments/README.md).
