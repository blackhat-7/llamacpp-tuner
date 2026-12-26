# Nano INT8 activation trials, 2026-12-27

Keep the current Nano profile on the RX 7900 XTX. Changing the standalone Q8_0 dense products to use INT8 inputs slowed both paths. The [experiment](../experiments/nano-int8/README.md) is isolated from `lct setup`. There is no change to the deployed model or its settings.

## Throughput and answer checks

One stream, temperature 1, high effort, seed 42, top-p 1, min-p 0.005, no output or thinking cap. Each mode started fresh with 262,144 context, the same native MXFP4 experts, Q8_0 dense weights and draft, and FP16 KV. The baseline is Pyroclast 0.6.1 at lct commit `b827590`. All variants score the entire vocabulary and use the original verification rule.

Run [agent.py](../experiments/benchmarks/README.md) with `--long`. The seven requests exercise code tracing, an exact repair, critical-path reasoning, tool selection, a tool result, a cold read of 208,566 tokens and a follow-up on the same source. The follow-up reuses 208,565 tokens. Times exclude model loading. The output count includes reasoning. The last column estimates how much faster or slower the same mix would decode if each task had the baseline output length.

| INT8 enabled | Passed | Wall seconds | Generated | Cold read, tokens/s | Decode, tokens/s | Fixed mix change |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 7/7 | 80.20 | 6,057 | 4,498 | 186.3 | — |
| Decode | 7/7 | 79.58 | 5,682 | 4,485 | 178.6 | −4.1% |
| Prefill | 7/7 | 94.90 | 6,708 | 3,631 | 185.3 | −0.3% |
| Both | 7/7 | 89.26 | 5,358 | 3,621 | 176.3 | −5.5% |

Decode alone finished 0.62 s earlier while producing 375 fewer tokens. Its measured decode rate fell by 4.1%. Prefill alone added 11.07 s to the wait for the first token on the long request. On the cached follow-up, first token took 0.18–0.19 s across all modes. Full-suite draft acceptance ranged from 68.1% to 70.5%. The longest observed gap between stream events was 82 ms.

Once-per-second board samples during requests showed about 22.52 GiB peak card memory, 48.8–48.9 GiB peak process RSS and 286–289 W mean board power. The prefill scratch allocation cost 22 resident expert slots. The board stayed at or below 85°C junction and 88°C memory in the four completed runs.

## Quick run

On the restored server the default 13,125-token retrieval workload with seed 43 took 37.9 seconds for all seven checks and passed all seven. The sampled card averaged 285 W and used about 3.0 Wh. A separate low-effort run with seed 42 missed the null entries in the eviction trace and scored 6/7. Its first request waited for model loading, so its wall time is unsuitable for comparison. Wait for the server log to show the listener before running. Use the default high effort for comparisons.

## Numerical check

`experiments/nano-int8/quality.sh` fed each mode the same 526 tokens of code, questions and expected answers. Each row below compares 525 next-token distributions with the original engine on the same path. A perplexity ratio above one means the sample got less likely. Top choice agreement measures distribution drift. These scores do not involve generating a reply.

| Setting and scoring path | Mean KL, nats | 95th percentile KL | Top choice agreement | Perplexity ratio |
|---|---:|---:|---:|---:|
| Decode, token by token | 0.00349 | 0.01428 | 97.52% | 0.9991 |
| Prefill, prompt batch | 0.00401 | 0.01337 | 97.33% | 0.9932 |
| Both, token by token | 0.00314 | 0.01428 | 97.33% | 0.9966 |
| Both, prompt batch | 0.00410 | 0.01347 | 96.95% | 0.9906 |

The input is short. These small changes cannot establish a quality improvement or rule out rare failures at 200K. The functional tests use one seed. They can catch a broken build quickly. Use several paired seeds and a real agent replay before adopting a precision change.

## What was tested

The dense INT8 kernels keep the original quantized weights. They pack each input vector and apply FP32 scales to each 32-element dot product. Quantization adds work while most of the weight traffic stays the same. The kernels do not change the routed MXFP4 experts. The results apply to this implementation on gfx1100.

A CPU reference checked all eight decode window widths plus three prompt shapes with partial tiles and activation. Relative error versus FP64 products of the packed values stayed below 0.000001 for decode and 0.00022 for prefill. A first long prefill trial stopped at a bounds check. The largest shared expert input is 16,384 × 4,096, larger than the 3,072-wide model input. The corrected allocation passed the long run in both modes. Only completed runs enter the table.

Local results are in `tmp/experiments/nano-int8/`. See `{off,decode,prefill,both}.json`, the corresponding `.usage` and `.server` files, and `quality.log`. Use Python 3.13 for the same standard-library context. Compare new work with fresh baselines.
