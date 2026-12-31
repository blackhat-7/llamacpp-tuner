# Agent checks and public benchmarks

## Fast agent check

Run on an idle streaming Chat Completions server after the model finishes loading. The seven checks took 38 seconds here, or 80 seconds with `--long` on Nano. Use the same Python version for both runs. The long prompt contains Python standard library source. The benchmark sends no files from your project. It never executes generated code or calls real tools.

```bash
out=tmp/experiments/benchmarks
python experiments/benchmarks/agent.py --output "$out/base.json"
# Start the candidate with the same model ID, sampling and empty cache.
python experiments/benchmarks/agent.py --baseline "$out/base.json" --output "$out/trial.json"
```

- Default is 127.0.0.1:6868, high effort, temperature 1, top-p 1, min-p 0.005, seed 42. No token or thinking cap. Use `--url http://127.0.0.1:6878` for a separate engine. Select `--model ID` if the server lists more than one. The endpoint must return streaming usage and support the sampling settings.
- Use `--effort low` for a quick smoke test. Use `--long` on both runs to replace the 13K case with about 208K tokens. Adjust `--chars` for another tokenizer. The long test requires 200K to 260K prompt tokens. Change `--seed` across pairs to vary both the draw and hidden records.
- On a local Radeon, add `--amd-device /sys/class/drm/card2/device` to sample total card VRAM and estimate board energy and mean power every half second. Select the actual device on your host.
- A pair must share the model ID, prompt data and sampling. Keep separate output files. The JSON includes expected answers, visible responses, tool calls, finish reason, timing and server counters. It excludes private reasoning text.
- A failed grade exits nonzero after saving all seven results. Wall-time changes require matching prompt lengths and known, identical cache counts on every case. Retain both runs when a cache change is the intended outcome.
- On one-slot Pyroclast Nano, add `--nano-experts 4922` to either agent or branch checks. Use the intended resident expert count for that build. The check requires a ready 262,144-token server, the `mistral-nano` alias and no active or queued work. This checks a moment in time. Use an [isolated listener](../../skills/tune-local-model/references/measure.md#isolated-nano-trials-on-the-reference-pc) to keep later traffic out.

The seven checks cover cache eviction, a binary search repair, dependency scheduling, tool choice and arguments, interpretation of a tool result, scattered current IDs and a follow-up calculation on retired IDs. Factual answers are scored by their final JSON. The repair score checks the syntax tree of the returned function and its two replacement lines. It does not grade the explanation or run the proposed tests. Follow-ups use the same correct history for both builds, even if the preceding answer was wrong.

Compare failures first. Then check total wall time, first generated and first visible delays, the longest gap between stream events, new and cached prompt tokens, prefill speed and draft acceptance where reported. Only a zero-cache retrieval counts for cold prefill. Check the follow-up cache count before comparing wall times. Client decode speed counts generated tokens after the first through stream completion, including reasoning. A single buffered event has no rate. `fixed_mix_decode_change_pct` applies each run's rates to the baseline token counts so a longer answer cannot change the task weights.

This is a regression screen. Repeat with several paired seeds and real project work before choosing a new engine. For a numerical comparison, `compare_logits.py` reads two little-endian FP32 matrices from the same token sequence. It needs NumPy. See [Nano INT8](../nano-int8/README.md) for an example.

## Public benchmarks

See `docs/gpqa-diamond-2026-11-26.md` for published comparisons.

- `gpqa.py DATA.parquet OUT.jsonl --model ID [--sampling JSON] [--limit N] [--stop-at UNIX] [--cool-below °C]`:
  GPQA Diamond against an OpenAI-compatible server on :6868, one question at a time, seeded order, resumable.
  Data: `fingertap/GPQA-Diamond` (ungated mirror). Needs `uv run --no-project --with pandas --with pyarrow`.
- `score.py A.jsonl B.jsonl`: scores on the shared questions, 95% intervals, paired McNemar test.
- Quick-eval research (`docs/quick-eval-research.md`), no GPU: `gpqa_cost.py A.jsonl B.jsonl` (where
  tokens go, what a 15-minute run says); `matharena_fetch.py NAME OUT.csv` (`--with duckdb`; per-answer
  public results, e.g. `smallmath_outputs`); `cat_sim.py CSV [LO HI]` (how many questions recover a
  model's score); `ab_power.py CSV` (questions an A/B needs). The last two need `--with numpy`.
- Outputs: `$LCT_HOME/experiments/benchmarks/`.

## Nano document branches

Run `python experiments/benchmarks/branch.py --url http://127.0.0.1:6868`
on a fresh one-slot Nano server. Add `--long` to include the 208K input.
For each document, compare the first read with two different endings.
Check `pass`, `cached`, `read`, `ttft_s` and `wall_s`. This measures reuse
when the question changes inside the same message. The agent test above
covers a follow-up that appends a new message.

For a build with the near-end checkpoint, add `--require-checkpoint`. The test stops at the first changed question that fails to reuse tokens or reads more than 2,112 new tokens (one 2,048-token interval plus the 64-token tail). Omit this flag for a control without the patch. A first read can share a prefix with an earlier document. All answers must pass. With `--long`, each long request must report 200K to under 260K prompt tokens.

## Staggered coding requests

With approval for long runs, use an isolated server and the same initial state for each build.

```bash
python -m bench.board_load --url http://127.0.0.1:6879 --model mistral-nano --long
```

The second request starts when the first starts streaming. Both answers run uncapped at temperature 1. The long check requires two correct answers, overlapping requests, at least 200K tokens per prompt, at least 200K fresh tokens on the second request and at least 60 measured tokens/s per reply including reasoning. Adjust `--chars` for another tokenizer. A queued second reply can pass. Check `overlapped_streams` before claiming simultaneous generation.

`correct_per_hour` divides successful tasks by elapsed time across both requests. Repeat with paired seeds before drawing conclusions. First-token delay includes queueing and prompt processing.
