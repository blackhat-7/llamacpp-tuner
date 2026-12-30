# Nano dense INT8 activations on gfx1100

Can INT8 make prompt processing or sampled generation faster with the installed Nano MXFP4_MOE file? See [results](../../docs/nano-int8-research.md). This experiment keeps the installed engine and profiles intact.

## Build

Run from the repo root after setting up Pyroclast with the long-chat fix and the model files for `mistral-nano-pyroclast`. The build uses the local upstream checkout, the same two production patches, ROCm 10.2 and Rust 1.99.1. It writes a separate binary under `$LCT_HOME/experiments/nano-int8` (default `tmp/experiments/nano-int8`).

```bash
bash experiments/nano-int8/build.sh
```

## Compare

The tests need the XTX to themselves. Check `/stats` for active and queued jobs before stopping the live service. From the repo root, start one server at a time. Leave its terminal open.

```bash
uv run lct down mistral-nano-pyroclast
experiments/nano-int8/run.sh off serve --port 6878
```

In another terminal, save the baseline, then stop the test server with Ctrl+C. Wait for VRAM to return to idle. Repeat with a fresh server for each setting, changing `off` to `prefill`, `decode` or `both` in the first terminal and matching the output name in the second.

```bash
out=tmp/experiments/nano-int8
python experiments/benchmarks/agent.py --url http://127.0.0.1:6878 --long --output "$out/off.json"
# After starting the decode trial
python experiments/benchmarks/agent.py --url http://127.0.0.1:6878 --long --baseline "$out/off.json" --output "$out/decode.json"
```

Omit `--long` on both runs for the quick check. The [benchmark guide](../benchmarks/README.md) explains the metrics. For quality, stop the test server and run the following. It loads four engines sequentially, takes about three minutes here and writes about 4.1 GiB of raw logits. Restore the live server when done.

```bash
uv run --no-project --with numpy bash experiments/nano-int8/quality.sh
uv run lct up mistral-nano-pyroclast
```

## What changes

`off` uses the installed engine. The experimental binary reads `LCT_INT8` at load. The launcher sets it from the mode. The native Q8_0 dense path packs 32 activations at a time with a symmetric scale of max absolute value divided by 127. Zeros stay zero. Each activation block keeps an FP32 scale. Products accumulate as signed integers inside a block and FP32 across blocks. Packing and scales cost time and scratch space.

- `prefill` uses signed INT8 WMMA on 64 × 64 tiles in the dense prompt products. The largest shared expert input needs 16,384 × 4,096 values plus scales, or 72 MiB.
- `decode` uses signed four-byte dot products in the standalone Q8 matrix-vector path, including the full vocabulary projection. A wave shares each row of weights across up to eight tokens.
- `both` enables both paths. Draft calculations that use the same functions also change. The verification rule, all model weights, FP16 KV, sparse attention, routed MXFP4 expert kernels, fused decode kernels and CPU expert code stay unchanged.

The quality check feeds the same ungenerated sequence of task text and expected answers to every mode. It compares the full next-token distributions against the corresponding baseline path. The prompt path also uses the decode projection for its final scores. The token-by-token path here consumes fixed input without a preceding prompt pass. Changing only prefill can still alter rounding because the scratch space changes how many experts fit on the card.
