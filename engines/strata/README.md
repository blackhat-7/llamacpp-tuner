# Strata: our engine

This folder rebuilds the Strata engine that the `strata-swift-*` profiles serve. It holds the upstream pin, our
changes as patches, the build script, the run configs as templates, and the tools that make the model packs.
`qwen4/` rebuilds a second Strata, the one the `qwen4*` profiles serve (section "Qwen4" at the end).

## Upstream and pin

- Upstream: <https://github.com/Niko1221/Strata.git>, tag `v0.2.9` = commit `c62d5e3a15b40ea51c96aae9e8d36928965f53ab`.
- llama.cpp (ggml for the engine, mtmd for the image reader): commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`.
  This is upstream's own pin (`setup.py` `LLAMA_CPP_COMMIT`, `CMakeLists.txt`).
- Our changes: the 33 patches in `patches/`, made with `git format-patch` from branch `opt13/psum` (`b62f6577`).
  Applied to `v0.2.9`, they give source tree `868a1763b3da3d2ee7fc88d2aa1ac39f18c27e30`.

## Our changes

All are for the RX 7900 XTX (gfx1100) and the RTX 4070 helper. Numbers come from the research docs:
[flash-next](../../docs/flash-next-speed-research.md) (one GPU) and [dual-gpu](../../docs/dual-gpu-research.md) (two).
"Bit-exact" means the same tokens as without the change.

Decode kernels and tools on gfx1100, mostly ported from our 0.1.43 engine (patches 1-10; together decode equals the 0.1.43 engine and
prompt reads are 2-9% faster than stock v0.2.9, which decodes 20-26% slower):

1. Hyper-connection read: pipelined staged down (`STRATA_GR_PIPE`) and one kernel (`STRATA_GR_ONE`). Read 1.16-1.40x
   faster, decode +1.5-2.5%, bit-exact.
2. Router and launch cuts: DPP top-10, router tail, GDN a/b ILP, the gfx1100 defaults table, fewer graph nodes a
   window. 4-token window 1,674 -> 1,193 nodes, bit-exact.
3. Router fix: build the warp-32 argmax kernels on wave32 HIP.
4. i-quant signs and IQ4 table lookups with `v_perm`. Expert kernels -12 to -16%, bit-exact.
5. Dense GEMVs: a row's loads first at 1-4 tokens (g11), four rows a wave at 1-6 tokens (R4). Edit +6%, bit-exact.
6. MTP drafting: cumulative draft stop, draft-head context rows, a leaner draft kernel, no residual copy, fused final
   mixer. Draft 1.92 -> 1.78 ms a round.
7. QSA decode attention: upstream PR #540's chunk kernel and the bounded merge. Attention 0.59 -> 0.37 ms a window,
   code +3.4%, bit-exact.
8. CPU expert pool: UMWAIT parking (`STRATA_UMWAIT`) and guided task sizes (`STRATA_POOL_GUIDED`).
9. QSA prompt attention v2 on gfx11 (`STRATA_PA_V2`). 603 -> 466 ms per 15K prompt, bit-exact.
10. Tools: `STRATA_BENCH_COPIES` in `native_expert_bench`, `tools/mtp_q2b.py`.

Round 11 (patches 11-22):

11. n-gram (PLE) table: `MADV_WILLNEED` prefetch of a window's rows (`--ple-io mmap`).
12. `docs/AMD_HIP.md`: which gfx1100 switches are default and which the run config sets.
13. Decode block selection: register top-k by rows (`STRATA_TOPK_ROWS`), DPP16 scorer (`STRATA_SCORES_DPP`).
14. `docs/AMD_HIP.md`: the two switches above.
15. Conversation cache disk tier (`--conversation-cache-disk-mib`, `--conversation-cache-disk-dir`). A 200K chat
    restores in 3.9 s instead of 70 s, token-identical.
16. Disk tier cleanups.
17. `STRATA_HOST_LOG`: per-window host time and faults (measurement only).
18. `arch_defaults_test` follows this branch's gfx1100 table.
19. `STRATA_QSA_NR3`: a QSA layer's three norm+ropes in one launch.
20. `STRATA_Z_CONVAB`: a GDN layer's conv/ab launch inside its z GEMV.
21. `STRATA_QSA_KV_ROLE`: a QSA layer's k and v GEMVs inside its q GEMV.
22. `STRATA_WAIT_PF`: GPU waits read the next layer's dense weights into the Infinity Cache. With 19-21: code
    160.6 -> 165.9, prose 115.0 -> 122.4, edit 138.5 -> 144.7 t/s, bit-exact.

The RTX 4070 as expert helper (rounds 12-13, patches 23-33):

23. NVIDIA helper: a CUDA plugin (`libstrata_nvhelper.so`, `STRATA_NV_HELPER`) serves `--expert-cache-device1` for
    the HIP engine. Adaptive tiers on: code +4%, prose +3%, edit +26%.
24. `STRATA_NV_PRE_DRAIN=0` switch; the arena pin check samples each layer's ends.
25. `STRATA_NV_RESERVE_MIB` (default 1536) stays free on the 4070.
26. Tail skip beside helper GPUs (`STRATA_ROUTE_TAIL_SKIP=7`); per-layer CPU expert counts. Code +3.3%, prose +2.8%.
    It changes the output, so our configs set it to 0 since 2026-11-24 (`DECISIONS.md`).
27. `STRATA_NV_EXPDEC=1` turns on EXPDEC in the plugin only.
28. Helper review fixes.
29. `STRATA_ADAPT_PROTECT` (protected core); generate mode honours `--adapt-min-gain`; causal-profiling probes. With
    `--adapt-swaps 384 --adapt-min-gain 3`: edit +24%, code and prose flat.
30. Server logs each request's n-gram row gather time.
31. `STRATA_NV_EARLY`: launch the helper at its claim (default on).
32. `STRATA_NV_EARLY` back to opt-in: the server A/B showed no gain.
33. `STRATA_NV_PSUM`: the helper returns one weighted sum per token. Server code +1.2%, edit +1.1%, rounding-level.

## Toolchain (as built here)

- ROCm 7.2.4 in `/opt/rocm` (HIP clang from `/opt/rocm/llvm`). Host C++: GCC 16.2.
- CUDA 13.4 (nvcc V13.4.92) with the system `/usr/bin/g++` 16.2.1. A Nix gcc cannot find `libcuda.so.1`.
- CMake 4.5 (system; the venv's 4.4.3 fills in), Ninja 1.13.2 from the venv (`/usr/bin/ninja` is missing here).
- Python 3.14 for the `.venv`; packages from upstream's `requirements.txt` and `requirements-build.txt`.

## Build

```bash
engines/strata/build.sh            # NVCC=~/cuda-13.4/opt/cuda/bin/nvcc when nvcc is not on PATH
```

- Source checkout: `$STRATA_SRC` (default `$LCT_HOME/strata/src`; `$LCT_HOME` defaults to `<repo>/tmp`). The script
  clones upstream if it is missing and refuses a checkout with uncommitted changes. Branch `lct` is `v0.2.9` plus
  `patches/`. The script recreates it only when the patches give a different tree, and prints the old commit.
- Outputs, in `$LCT_HOME/strata/data/engines/` (`$STRATA_DATA`), named by the first 12 hex of the source tree:
  `strata-0.2.9-gfx1100-lct-<id>` (HIP engine), `strata-vision-lct-<id>` (image reader, CPU) and
  `libstrata_nvhelper-lct-<id>.so` (only when nvcc is found). It also copies the two small seed files (below).
- Build dirs `build-lct-hip`, `build-lct-vision`, `build-lct-cuda` stay in the checkout, so a rerun builds nothing.
- Options: `HIP_ARCH` (gfx1100), `CUDA_ARCH` (89-real), `CUDAHOSTCXX` / `CUDAHOSTCC` (`/usr/bin/g++` / `gcc`),
  `ROCM_PATH`, `JOBS`, `PYTHON`. `--force` replaces outputs that differ; without it the script stops.
- Last step: `render.py` writes the configs to `$LCT_HOME/strata/configs/`, with `"cwd"` = the checkout. It keeps a
  file that differs (`--force` replaces it) and always keeps a symlink (never writing through it), and says so.
  Set `ALLOWED_HOST` (default `localhost`; this machine uses `pc`).
- The ROCr fix in `lib_dirs` is `$LCT_HOME/rocr-7.2.4-fix/lib`, made by `engines/rocr/`.
- Check a build: `strata-0.2.9-gfx1100-lct-<id> --help` prints the options without a GPU.
- First build here (8 jobs, nice 10): ~12.5 min (HIP engine and image reader ~9 min, CUDA plugin ~4 min). A rerun
  takes 0.4 s. Disk: ~1.1 GB (checkout 136 MB, venv 203 MB, llama.cpp 211 MB, build dirs 325 MB).

## Run configs

`configs/` holds the live configs with paths as `${LCT_HOME}`, `${STRATA_SRC}`, `${STRATA_DATA}`, `${ENGINE}`,
`${VISION}`, `${NVHELPER}`, `${ROCM_PATH}` and `${ALLOWED_HOST}`. All of them now point at this build. Before, the
`-iq3_xxs-dual`, `-mixd-dual` and `-mixb-base13` configs ran engine `ac085da1` (patch 28) and `-iq3_xxs-tuned` ran
`b3dcc3d4` (patch 22); the later patches are opt-in switches, except tail skip, which only the dual configs set.

| Config | Use |
|---|---|
| `strata-swift-mixb-dual.json` | default `local-flash`: mixB experts, XTX + 4070 |
| `strata-swift-mixd-dual.json` | mixD experts, XTX + 4070 |
| `strata-swift-iq3_xxs-dual.json` | the abliterated IQ3_XXS experts, XTX + 4070 |
| `strata-swift-iq3_xxs-tuned.json` | the XTX alone |
| `strata-swift-mixb-base13.json` | bench copy of mixB: frozen profile, own save file and disk dir |

## Model files

Downloads go to `$LCT_HOME/models/`. Packs, profiles and the drafter go to `$STRATA_DATA`.

1. The abliterated Swift 1.5 (Hub revision `43b4c1a8`; shard sha256 `e66b543e…`, `d2196819…`):

   ```bash
   lct pull huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF --no-mmproj \
     --file swift-IQ3_XXS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
   ```

2. Swift 1.5 IQ4_XS, the 4-bit experts of mixB, mixD and the hybrid (91 GiB, 3 shards; check each sha256 against
   the Hub's LFS oid; hf_xet stalls on files this big):

   ```bash
   HF_HUB_DISABLE_XET=1 lct pull ukisai/Swift-1.5-Qwen3.8-Flash-Next-GGUF --quant IQ4_XS --no-mmproj
   ```

3. The image projector (sha256 `cd1140f4…`, upstream's pin `99bb8f7f`):

   ```bash
   uv run hf download ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf \
     --revision 99bb8f7f95c7aa7b24a36a7786a4f657b30f5d3d --local-dir "$STRATA_DATA/models"
   ```

Packs. `tools/iq_pack.py` is upstream's (run it with the checkout's `.venv` python). `M=$LCT_HOME/models`,
`P=$STRATA_DATA/packs`, `ABL=$M/huihui-ai%2FHuihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF/swift-IQ3_XXS`,
`IQ4=$M/ukisai%2FSwift-1.5-Qwen3.8-Flash-Next-GGUF/IQ4_XS`, `L=1,3,5-27,33,36,40,41,45` (the 30 layers whose `down`
is Q2_0).

| Artifact | How it is made |
|---|---|
| `packs/swift-abl-iq3_xxs` | `iq_pack.py --gguf $ABL/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --out $P/swift-abl-iq3_xxs` (made 2026-10-19 with Strata 0.1.43's tool; not rerun with v0.2.9) |
| IQ4_XS pack (scratch) | `iq_pack.py --gguf $IQ4/Swift-1.5-Qwen3.8-Flash-Next-IQ4_XS-00001-of-00003.gguf --compat-bf16 --out $P/swift-iq4_xs-ukisai` |
| `packs/swift-abl-hybrid-iq4_xs` + `models/hybrid-swift-abl-iq4_xs/` | `tools/make_hybrid.py $P/swift-abl-iq3_xxs $P/swift-iq4_xs-ukisai $IQ4/Swift-1.5-Qwen3.8-Flash-Next-IQ4_XS-00001-of-00003.gguf $ABL/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf $P/swift-abl-hybrid-iq4_xs $M/hybrid-swift-abl-iq4_xs` |
| `packs/swift-abl-mixD` | `tools/mix_down.py $P/swift-abl-iq3_xxs $P/swift-abl-hybrid-iq4_xs $P/swift-abl-mixD $L` |
| `packs/swift-abl-mixB` | `tools/mix_down.py $P/swift-abl-iq3_xxs $P/swift-abl-hybrid-iq4_xs $P/swift-abl-mixB "" $L` |

The last three were checked: they rebuild the live `native_experts.txt` byte for byte.

Profiles and vocabulary:

- `profiles/swift-1.5-iq3_xxs.bin` (Swift expert profile) and `draft_vocab_agent.bin` (agent draft vocabulary): in
  git under `bench/strata-compare/share/`; `build.sh` copies them. Made with upstream's `tools/make_profile_mix.py`
  and `tools/draft_vocab.py` from routing traces and transcripts that were never kept.
- `profiles/swift-1.5-{iq3_xxs,mixb,mixd}-learned.bin`: the engine writes them (`expert_profile_save`). Start each
  as a copy of `swift-1.5-iq3_xxs.bin`.
- `profiles/swift-1.5-mixb-learned-frozen13.bin`: a 2026-11-17 snapshot of the mixB learned profile, for the bench
  config: in git under `bench/strata-compare/share/`; `build.sh` copies it.
- `mtp/rt-sd2-swift` (787 MB drafter): Basalt's MTP drafter with its dense part refit to Swift by self-distillation
  (round 9, `docs/flash-next-speed-research.md`; the fit scripts are in `experiments/flash-next/mtpfit/`).
  <!-- drafter-source -->Download: `uv run hf download illusion7/strata-flash-next-mtp-sd2 dense.bin dense.txt draft_vocab.bin experts.bin --revision 285266844f78118e26ba1dd489639ad323510d05 --local-dir "$LCT_HOME/strata/data/mtp/rt-sd2-swift"`.<!-- /drafter-source -->

## Make a new change

1. Build once, so `$STRATA_SRC` exists.
2. In the checkout: `git switch -c my-change lct`, edit, commit. Build and test in your own build dir with the
   flags from `build.sh`.
3. Measure. Record the numbers in a `docs/` research file.
4. Adopt: `engines/strata/export.sh my-change` rewrites `patches/`. Run `build.sh`: it rebuilds `lct` from the new
   patches and installs the new tree's binaries beside the old ones. Point the profile's config at them.

## Qwen4

`qwen4/build.sh` rebuilds the engine and run configs for the preferred `qwen4-swift-abl` profile. Numbers and why:
`docs/qwen4-research.md`.

- **Source:** upstream tag v0.2.26, `119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`: PR #7774 (Qwen4-35B-A3B support)
  merged, and the gfx11 fast decode fixed (its `rdna_gr` kernel had Flash-Next's sizes built in, so no Qwen4 draft
  was accepted). It fetches that one commit into `$QWEN4_SRC` (default `$LCT_HOME/strata/src-qwen4`) and applies
  `qwen4/patches/` on branch `lct`, as `build.sh` does for v0.2.9.
- **Patch** `0001` (server only): v0.2.26 maps a client's thinking level onto Qwen4's `xhigh`, `high`, `low` and `off`
  (`terminal/serve/qwen4_dialect.py`; `medium` becomes `high`), but sends `high` as `high`, where Strata's earlier
  table sent `xhigh`. The patch keeps `high` as `xhigh`, so a client never gets less thinking than before. Test:
  `terminal/serve/test_qwen4_dialect.py`.
- **Patch** `0002` (model-file tool only): `mtp_qwen4_rt.py` leaves out the drafter's copies of the token table and
  the output head. The engine reads both from the main model, but uploaded the copies to VRAM: 1,031 MiB that now
  hold ~420 more expert cache slots.
- **Patch** `0003`: the RTX 4070 as expert helper, ported from v0.2.9's patches 23-33 (above). A CUDA plugin
  (`libstrata_nvhelper.so`, `STRATA_NV_HELPER`) serves `--expert-cache-device1`: ~3,920 experts (9.4 GiB) the XTX
  has no room for, which the CPU would run otherwise. Code +10%, prose +8%. Not ported: tail skip, `EXPDEC` (no
  Q6_K kernel at Qwen4's sizes), `gu_swiglu`. `STRATA_NV_EARLY` is ported but off (server edits -16%).
- **Patches** `0004`-`0009` (2026-12-05, all exact unless noted; `DECISIONS.md` has the numbers): `0004` the drafter on
  its own hardware queue (`STRATA_MTP_OWNQ=1`) and cache hits in the device graph for `--batch` servers with the 4070
  (`STRATA_DEVHITS_HELPER=1`, needs `--pcie-frac 0`); `0005` fewer launches in a layer's expert half
  (`STRATA_FFN_FUSE=3`, `STRATA_VERIFY_QDEDUP=1`); `0006` one kernel for both hyper-connection reads
  (`STRATA_GR_FUSED=1`); `0007` the 4070 copies its input in one pass and keeps its own expert layout
  (`STRATA_NV_EXP_MODE=8`, `STRATA_NV_EXP_GU_SMALL=3`); `0008` the router publishes the weights that
  `STRATA_NV_PSUM=1` needs (the 4070 returns one weighted sum a token: summation order only); `0009` at start, the
  engine moves the draft queue if it shares a command-processor pipe with the verifier's (in ~1 start of 3 it did:
  each small kernel then took ~6x longer).
- **Patches** `0010`-`0011` (2026-12-09, exact): fewer launches in the attention half of a layer
  (`STRATA_ATTN_FUSE=63`, HIP only): QSA layers 24+T -> 11 launches, GDN layers 6-7 -> 5. Replayed prose +4.9%.
- **Patches** `0012`-`0017` (2026-12-10): `0012`, `0015` the 4070 takes a verify window's layers without the host
  (`STRATA_NV_DIRECT=1`, needs `STRATA_NV_PSUM=1`): one CUDA graph per window shape waits for the XTX's doorbell in
  host memory, plans, runs the experts and rings back; `0016` the router tail stores the step's ring without reading
  it over PCIe; `0017` the XTX's expert half in fewer, earlier launches (`STRATA_FFNX=7`). All exact. `0013`-`0014`:
  with `STRATA_HC_Q8=1`, `STRATA_HC_Q8_FUSED=1` reads the hyper-connection weights as the GGUF's own Q8_0 blocks in
  one launch (fp32 activations and sums: only the summation order changes).
- **Patches** `0018`-`0019` (2026-12-10, prompt path, rounding-level): Q6_K experts on the gfx11 FP16 matrix-core
  expert kernel; fp16-KV prompt attention on matrix cores (`STRATA_PA_F16KV=1`). With the hipBLASLt table
  `qwen4/gfx1100-hipblaslt-100202.txt` (`STRATA_HIPBLASLT_TUNING`): prompt reads ~2.5x (4K 1,766 -> 4,400 tok/s).
- **Patches** `0020`-`0021` (2026-12-10, exact): a 256-expert router top-k (`STRATA_ROUTER_E256=1`); argmax rows on
  gfx11 and early sampling (`STRATA_ARGMAX_ROWS=1`, `STRATA_EARLY_SAMPLE=1`). Window hashes bitwise equal.
- **Launch path** (`qwen4/kmirror.cpp`, `qwen4/selfacq.cpp`): without large BAR, HIP keeps kernel arguments in host
  RAM. `libkmirror-qwen4-<id>.so`, loaded by ROCr as `HSA_TOOLS_LIB` (`KMIRROR=1`), copies them to VRAM once.
  `selfacq.cpp` is an LLVM pass (`-fpass-plugin`) that starts every engine kernel with its own cache invalidation and
  marks the module; with `KMIRROR_NOACQ=1` the hook drops the command processor's cache flush before marked kernels.
  Together: replayed prose 129 -> 148 t/s, window hashes unchanged. With a large BAR, HIP 7.2.4 puts graph kernel
  arguments in VRAM itself: the hook leaves those in place (reading them through the BAR halved decode) and keeps
  each address's first acquire (every VRAM packet's under `HIP_FORCE_DEV_KERNARG=1`, whose slots HIP rewrites).
- **Build:** the HIP engine with `-DSTRATA_GEOMETRY=q4_lite` (needs no llama.cpp), the CPU image reader
  (`terminal/tools/vision`, its own vision tower), the CUDA plugin (same geometry, `STRATA_WINDOW_MAX_T=16`,
  `STRATA_Q6K_EXPERTS=ON`; the engine refuses a plugin built for other sizes) and the `.venv` for the server in
  `terminal/`. It needs `nvcc` (`NVCC=~/cuda-13.4/opt/cuda/bin/nvcc` here) and the system `/usr/bin/g++`.
  Outputs in `$STRATA_DATA/engines/`, named by an id of the patched tree and the two hook sources, so older builds
  stay as rollback: `strata-qwen4-gfx1100-<id>`, `strata-vision-qwen4-<id>`, `libstrata_nvhelper-qwen4-<id>.so`,
  `libkmirror-qwen4-<id>.so` (now `37338da048cd`; `40c5b4700d3d`, `27ea011c5477`; `bd3cae5c19f6` before 2026-12-10, `12cf0c83525e` before
  2026-12-09; before 2026-12-05 the id was the tree's, `3ab8db26dd8f`).
- **Model:** `lct pull unsloth/Qwen4-35B-A3B-GGUF --file UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`
  (Hub revision `85a51187`; it also fetches shard 2 and `mmproj-F16.gguf`). sha256: shard 1 `078773c0…`, shard 2
  `537fac73…`, projector `3805de49…` (all match the Hub's LFS oids).
- **Draft layer:** `lct pull unsloth/Qwen4-35B-A3B-GGUF --file MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB, sha256
  `09ee7bbe…`, last changed in Hub commit `00b08184`). Qwen's 2026-12-07 retrain of the draft layer; the main
  weights did not change. It drafts longer runs that match: code +14% on the server.
- **Swift-abl model** (`qwen4-swift-abl`, served since 2026-12-13): `lct pull ukisai/Swift-Qwen4-35B-A3B-GGUF --file
  Q6_K_XL/Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf` (Hub revision `660ec6cb`, sha256 `f9b59c41…`; its shard 2
  is Unsloth's `537fac73…`). `qwen4/swift_abl_graft.py` copies it and writes LiberShift's 120 edited tensors (Hub
  `akumaburn/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-GGUF@da8a5dc6`: Q8_0 ones from its Q8_0 file, `ffn_down_exps` from
  its MACaQ-R Q6_K) at the same types; `build.sh` checks the result's sha256 `6055574a…`.
- **Model files,** made once into `$STRATA_DATA/qwen4/` by upstream's tools (skipped when present):
  `qwen4-35b-a3b-q6kxl-trunk40.gguf` (29.5 GB, `qwen4_split_gguf.py`: the 40-layer trunk with the merged tensors
  split; byte slices, no requantizing), `pack-q6kxl/` (`iq_pack.py --compat-bf16`; 302 small tensors rounded to
  BF16, max error 0.0078), `mtp-lean/` (0.92 GB, `mtp_qwen4_rt.py` with patch 0002: the old drafter from `blk.40`,
  kept for rollback), `mtp-lean-dec7/` (0.92 GB, the same tool on the draft layer above; the configs use it).
- **Expert profile** `qwen4/expert-profile-q6kxl.bin` (in git): which experts the cache prefers. Made from the
  routing of two 500-token generations at temperature 1 (a code and a prose prompt, `--dump-routing`) with
  `terminal/tools/make_profile.py --no-base --n-expert 256 --n-layer 40`.
- **Configs** (`qwen4/*.json`, rendered to `$LCT_HOME/strata/configs/`): `strata-qwen4.json` (4 slots x 262,144,
  `--batch 4 --batch-mtp`, `STRATA_BATCH_DECODE_SHARE=1.0`: slots write beside a long read), `strata-qwen4-1m.json`
  (1 slot x 1,048,576) and `strata-qwen4-xtx.json` (the 4-slot config without the 4070, for when a game needs it;
  stop `qwen4` first). The first two use the 4070: `--expert-cache-device1 auto`, `STRATA_NV_HELPER`,
  `STRATA_DISJOINT_ADAPT=1` (the XTX never also caches an expert the 4070 holds). All three: fp16 K/V in pinned RAM with 20,480
  tokens a layer in VRAM, `--spec 4 --spec-min-p 0.6`, the draft head over the 40,525 tokens of
  `terminal/data/draft_vocab_en.bin` (`--mtp-draft-vocab`; only acceptance changes), images on the CPU. All turn
  off the gfx11 default `STRATA_PF_GEMM` (long prompts give token 0 only). `strata-qwen4.json` reads the
  hyper-connection weights as the file's Q8_0 (`STRATA_HC_Q8=1 STRATA_HC_Q8_FUSED=1`; the pack's BF16 copy is their
  rounding) and runs `STRATA_NV_DIRECT=1 STRATA_FFNX=7`; the other two keep `STRATA_HC_Q8=0`. It also reads the
  20.3 GiB n-gram table into RAM at start (`--ple-io ram`: ~38 s when the page cache is cold, not locked, so the
  kernel can still reclaim it); the other two keep `--ple-io mmap`.
- **Images:** up to 1,024 tokens a picture (`"max_tokens"` in the `vision` section; the reader's CPU default of 300
  shrinks an 832x480 photo). 5 s for a new picture on the CPU, ~1 s when the server has it cached.
- **First build here** (8 jobs, nice 10): ~2 min from an empty folder (fetch, venv, 156 objects). The CUDA
  plugin adds ~2.5 min (20 jobs). Disk: 0.5 GB for the checkout and its build dirs, 31 GiB of model files beside the Hub's 50 GiB.
- **Gotcha:** the `.venv` made by a Nix `python3` cannot load numpy (`libstdc++.so.6` not found), so the model-file
  step fails. Run `build.sh` with `LD_LIBRARY_PATH=/usr/lib`.
