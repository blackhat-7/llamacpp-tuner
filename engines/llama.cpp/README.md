# llama.cpp named builds

`engines/llama.cpp/build.sh NAME [--force]` recreates one build at the path its profiles use. For the patched Glimmer build use [muse-turbo/build.sh next](muse-turbo/README.md).

| NAME | Output | Pin | Why a profile needs it |
|---|---|---|---|
| `b12415-vk` | `$LCT_HOME/llama.cpp-b12415-vk/llama-server` | release b12415 Ubuntu Vulkan x64 (commit `4e5116f47`, asset sha256 checked) | `embed` (CPU only) and `ornith-vk`: a fixed Vulkan build while lct's own build is missing |
| `b12974-vk` | `$LCT_HOME/llama.cpp-b12974-vk/llama-server` | release b12974 Ubuntu Vulkan x64 (commit `72a780e6a`, asset sha256 checked) | former `qwen4-vk`: Qwen4's `qwen4exp` model code (PR #33626, from b12969); Vulkan is the one backend that sees the XTX and the 4070 together |
| `b13467-vk` | `$LCT_HOME/llama.cpp-b13467-vk/llama-server` | release b13467 Ubuntu Vulkan x64 (commit `ef5421c58`, asset sha256 checked) | Earlier Glimmer build with DFlash2 rejection sampling |
| `h2o` | `$LCT_HOME/llama.cpp-h2o/build-hip/bin/llama-server` | `pseudotensor/llama.cpp` `6245df86208e` (PR #30361's branch merged with master), web UI b11713 | `h2o-lightning`: H2O-Lightning-4B needs the PR's model code |
| `valinor/build.sh` | `$LCT_HOME/llama.cpp-valinor-67541f7/llama-server` | [chaples55/valinor-llm](https://github.com/chaples55/valinor-llm) `67541f749068469c1735872298947f6ac319a379` | `mistral-nano`: native HIP expert caching and DFlash2 on the XTX |
| `hip` | `$LCT_HOME/llama.cpp/build-hip/bin/llama-server` | `ggml-org/llama.cpp` `17197474510622` | `ornith`: HIP on the XTX |

- **`hip` pin:** the binary the profile runs was built on 2026-09-21 from `17197474` (its `build-info.cpp` and
  libraries say so). The managed checkout `$LCT_HOME/llama.cpp` was later moved to `aa94f2086`, so its HEAD is not
  the build's commit.
- **Shared checkout:** `hip` builds in lct's managed checkout (`lct setup` uses its `build/`); the script only owns
  `build-hip/`. It clones (shallow) when the checkout is missing, and moves an existing checkout to the pin only with
  `--force`.
- **Toolchain:** ROCm 7.2.4 in `/opt/rocm` (`ROCM_PATH`), cmake, a C++ compiler, `HIP_ARCH` (default `gfx1100`).
  Flags: `-DGGML_HIP=ON -DGPU_TARGETS=$HIP_ARCH`, Release, target `llama-server` only (`JOBS`, default 8).
- **Up to date:** a rerun compares the output's commit (`llama-server --version` for the release, `build-info.cpp`
  for HIP) with the pin and stops. A different output is replaced only with `--force`.
- **Check a build:** `CONFIGURE_ONLY=1 build.sh h2o` stops after cmake's configure. A full `h2o` compile of
  `llama-server` took 4 minutes with `nice -n 10`, 8 jobs.

## RDNA r563 Muse

`build.sh rdna-r563` extracts the checksum-pinned AMD gfx1100 runtime. `muse/build.sh` rebuilds the selected full-F16 Muse attention and exact proposal shims from the pinned source and ROCm 10.2 SDK. See `muse/README.md`.

## Mistral 5 Nano trial

The `mistral-nano` profile uses the unmodified Valinor build. Get `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf` from `loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF` at `64d2042e3ac9b91ec9b0db412442d1ec0706d785` (SHA-256 `c2e3f4f09b1634889b9a13babe8a820d06a8652245a43c78caf6d6341b319823`). The routed experts are native MXFP4 and the trunk is Q8_0.

Get `config.json` and `model.safetensors` from `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` at `58774b4a72a121a0ed1dfdb33de1504649b11a3f`. Use the pinned engine checkout’s `scripts/convert_dflash2_to_gguf.py --checkpoint <dir> --target-gguf <target> --outfile <draft-bf16> --outtype bf16`, then `llama-quantize --pure --tensor-type selector_predecessor.weight=q8_0 --tensor-type selector_successor.weight=q8_0 <draft-bf16> NemoChonk-Nano-DFlash2-Q4_0_Q8cb.gguf Q4_0 8`. The output SHA-256 is `df6e28e14111a1acbe65418310260419787862eead7d6f84b8b052d57553c3e4`.

For `nemochonk-en65k.bin`, take the first 65,536 IDs from `gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance` revision `58aadd75f4b2c5b00d24129f86cfce85125955dc`, `draft-vocab.txt`, and write them as little-endian int32 values. The resulting SHA-256 is `8b8b24b82baf367d64d0bdd19256e0040297575b31ca9f148fc165b9018309f0`. These IDs only limit draft proposals. Valinor verifies against the full target.
