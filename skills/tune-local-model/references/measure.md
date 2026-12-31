# Measurement and diagnosis

## Benchmark commands

For llama.cpp, verify flags with the installed `llama-bench --help`. Replace the uppercase values. Measure prompt processing separately from generation at depth.

```bash
llama-bench -m MODEL -p PROMPT_TOKENS -n 0 -r 3 -o jsonl
llama-bench -m MODEL -p 0 -n 128 -d DEPTH -r 3 -o jsonl
```

For the seven agent checks, use an idle streaming Chat Completions endpoint with tools, sampling controls and usage counters. From an lct clone, set `URL` and `ID` and choose unused output paths.

```bash
python3 experiments/benchmarks/agent.py --url "$URL" --model "$ID" --output base.json
# Start the candidate with the same model ID and a fresh cache.
python3 experiments/benchmarks/agent.py --url "$URL" --model "$ID" --baseline base.json --output trial.json
```

Match Python version, seed, effort and prompts. Nano used about 13K tokens by default. Add `--long` to both runs only with approval and enough context for about 208K. See `experiments/benchmarks/README.md` for tokenizer adjustments.

Compare wall time with `fixed_mix_decode_change_pct`, which holds output lengths fixed. Track first generated and first visible tokens separately. Measure each stream from first to last token and record the longest gap.

## Isolated Nano trials on the reference PC

Check host `lct ps --json`, port 6879 and both GPUs. Wait for the previous process to release memory. Leave active services alone. Run one foreground server in an approved idle window. In Bash from the checkout, use the same lock for any competing build.

```bash
(
  set -eu
  flock -n 9
  test ! -e /tmp/xtx-gpu.hold
  export LCT_PROFILES=examples/7900-xtx.toml
  exec uv run lct serve mistral-nano-pyroclast --host 127.0.0.1 --port 6879
) 9>/tmp/xtx-gpu.lock
```

The lock coordinates cooperating jobs only. Wait for this process to report its listener. In another terminal use `--url http://127.0.0.1:6879 --nano-experts 4922` with `agent.py` or `branch.py` for the pinned build. Confirm 16,384-token chunks in the launch log. For a checkpoint change start with `branch.py --require-checkpoint` on the candidate. See the [benchmark guide](../../../experiments/benchmarks/README.md) for controls and the staggered 200K test.

For final Forseti comparisons use `--fresh` and save the engine revision, model hashes and options with each run ID. The same model alias can refer to different builds. Keep failures and verify the paired task schedule.

## Diagnose the symptom

- **Slow first reply.** Compare cold prefill at depth. Vary batch and microbatch separately. For llama.cpp keep `-ub` ≤ `-b`. Watch memory and watchdog limits. Compare CPU and GPU placement by stage.
- **Slow follow-up.** Test a shared prefix, an append and alternating chats. Check dates, tools, system prompts and hybrid checkpoints. Count saved-chat RAM and disk traffic. Pyroclast's completed summary reports fresh reads. Live counters include reused tokens.
- **Slow generation.** Check spill, bandwidth, expert placement and GPU idle gaps. On AMD Linux inspect `drm-memory-gtt` in `/proc/PID/fdinfo/*`. Large spills at depth can reset the GPU. Compare draft acceptance and verification time on code, edits and prose separately.
- **Concurrency.** Add a cold long prompt during another reply. Try fewer slots with queuing and parked histories. Pyroclast multi-slot read timers can include waiting.
- **Client errors.** Check model ID, per-slot context, compaction reserve, output limits, effort mapping and image support. Test a tool call through its result. Include background requests.
