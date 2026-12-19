# Muse Glimmer 1.5 on RDNA r563

`build.sh` builds the F16 global attention and DFlash2 proposal shims for the
pinned `stew675/llama-cpp-rdna-boosts` revision `41ee005490c786589970d3332a9ab03a30db5aa7`.
The parent `../build.sh rdna-r563` extracts the published container application
layers after their SHA-256 checks. The build uses ROCm SDK 10.2.0 for gfx1100.
The derived kernel and graph code retains the upstream MIT license in
`LICENSE.llama.cpp`. Run with the GPU idle. The shim build has no full backend compilation.

```bash
engines/llama.cpp/muse/build.sh
```

The target stays Meta's official trained INT4 Q4_K GGUF, revision
`916bf4e6737f6e99751310a7d4c569f21da516aa`, with F16 K/V and 262,144 context.
The higher-precision drafter is `ggml-org/Muse-Glimmer-1.5-30B-GGUF` revision
`4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa`, file
`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, SHA-256
`b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235`.

The attention shim uses the 8-query by 16-head global F16 MMA tile with LDS
query staging. All local attention and draft attention use the stock backend.
The draft backbone uses its trained 16 positions, with a head/selector prefix
and target verification capped to five proposals. The exact rejection sampler
receives the actual proposal probabilities. Deferred injection applies only to
matching one-slot text DFlash2 verification batches and injects the accepted
prefix into the draft cache. The optional proposal correction gain is fixed at
1 for serving. All original target sampling settings are retained.

Measurements and other experiments are in `docs/muse-glimmer15-research.md`.
