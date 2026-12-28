# Engines

Each folder rebuilds one engine with every change we adopted. The pattern and the rules are in
`docs/architecture.md` ("Engines: the pattern"). Outputs go under `$LCT_HOME` (`tmp/` in a checkout), where
[the example profiles](../examples/7900-xtx.toml) point with `${LCT_HOME}/...`.
The examples target Linux with an RX 7900 XTX and, for some builds, an RTX 4070. Review files, disk needs, license terms and ports before use. Copy selected lines into the file shown by `lct profiles`. For Glimmer, check the CUDA library path.

| Folder | Builds | Used by profiles |
|---|---|---|
| `strata/` | Strata v0.2.9 + our patches: the HIP engine, the CUDA helper for a second GPU, run configs, model packs | `strata-swift-flash-next` (stack `local-flash`) |
| `strata/qwen4/` | Strata v0.2.26 (Qwen4-35B-A3B) with patches: the HIP engine, the CUDA helper for the 4070, the image reader, model files, run configs | `qwen4-swift-abl` (stack `local-qwen4-swift-abl`) |
| `loom/` | the Inkling-2-Mini Loom package with 8-bit KV, attention kernel v2 and a 4,096-token drafter window | `inkling` (stack `local-inkling`) |
| `llama.cpp/` | named llama.cpp builds: pinned Vulkan releases, PR and HIP builds | `embed`, `ornith-vk`, `h2o-lightning` |
| [Glimmer Turbo](llama.cpp/muse-turbo/README.md) | `build.sh next` for dual-GPU prefill and shared histories | `muse-glimmer15` |
| [Valinor](llama.cpp/valinor/) | alternative Nano engine with DFlash2 | `mistral-nano` |
| `pyroclast/` | Linux/AVX2 Pyroclast for native-MXFP4 Nano | `mistral-nano-pyroclast` |
| `rocr/` | ROCm's runtime with our fix for a copy-engine over-read | optional, for Strata and HIP builds |

`lct setup --backend strata`, `lct setup --backend loom` and `lct setup --backend pyroclast` run the matching `build.sh`. The others run directly,
for example `engines/llama.cpp/build.sh b12415-vk`. Each folder's `README.md` lists its pin, its changes and how
to check a build.
