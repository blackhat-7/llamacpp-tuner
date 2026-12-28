# Test a setup and share a report

Run from a checkout. These commands target an already loaded, idle model on your machine. Keep the raw benchmark JSON private. It contains responses and tool calls.

## 1. Check the exact build

```bash
uv run lct board --search mistral-nano-pyroclast --json
```

This example uses Nano on an RX 7900 XTX. Check the engine build, files, hashes, draft and cache settings against the installation. Different engines can share one model alias. If the catalog lacks the exact setup, keep the measurement local.

## 2. Measure locally

```bash
out=tmp/board-check
uv run python experiments/benchmarks/agent.py \
  --url http://127.0.0.1:6868 --output "$out/raw.json"
uv run python -m bench.board_report "$out/raw.json" \
  --recipe mistral-nano-pyroclast --hardware 'RX 7900 XTX' \
  --output "$out/report.json"
```

Only the first command contacts the model. The exporter writes a new file and prints the success count, elapsed seconds, slowest timed case and cache counts. Omit `--hardware` to send the label `unknown`. For a mixed setup use device models alone, such as `RX 7900 XTX + RTX 4070`. Use a fresh output path for each export.

To compare a second run, keep the same model alias, Python version, seed, effort, prompts and initial cache state. Run the first command again with a different output file. Pass `--baseline "$out/raw.json"` to the exporter with that new input. A negative `wall_delta_s` means less elapsed time. Check regressions first. Unknown or changed cache counts and different prompt lengths suppress the time comparison.

The [agent check](../experiments/benchmarks/README.md) runs seven sequential cases. The standard request uses temperature 1. Actual sampling and device use need independent checks. Add `--long` to the benchmark command for deep recall and a cached follow-up. The coding cases still use short prompts. A single stream cannot verify concurrent performance.

## 3. Review before opting in

```bash
cat "$out/report.json"
```

The report contains the declared recipe and hardware, a hash of the protocol inputs, task, requested temperature and stream count. Each case includes the outcome, occupied context, cached and generated token counts, elapsed time, first visible output delay and client decode rate. A buffered tool call can have no measurable decode rate. The exporter excludes prompts, answers, machine names, paths and server logs.

## 4. Optional upload to a local board

The API accepts reports only when the operator sets `LCT_BOARD_UPLOAD_TOKEN` before starting `uv run --extra boards lct board web`. Use the same token in the submitting shell. Keep the API on loopback for this example. Send the header through standard input to keep the secret out of curl's argument list.

```bash
printf 'Authorization: Bearer %s\n' "${LCT_BOARD_UPLOAD_TOKEN:?Set the upload token first}" |
  curl --fail-with-body --header @- --json @"$out/report.json" \
    http://127.0.0.1:7878/v1/runs
```

An accepted report returns HTTP 202 with an ID and `pending` status. Identical submissions share an ID. Operators can inspect `pending_runs` in the [board database](board-sources.md). Reports remain private and outside rankings. Before publishing a result, confirm the exact recipe, effective target sampler, actual placement, workload and quality, then reproduce it independently.
