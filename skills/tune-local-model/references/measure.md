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

## Diagnose the symptom

- **Slow first reply.** Compare cold prefill at depth. Vary batch and microbatch separately. For llama.cpp keep `-ub` ≤ `-b`. Watch memory and watchdog limits. Compare CPU and GPU placement by stage.
- **Slow follow-up.** Test a shared prefix, an append and alternating chats. Check dates, tools, system prompts and hybrid checkpoints. Count saved-chat RAM and disk traffic. Pyroclast's completed summary reports fresh reads. Live counters include reused tokens.
- **Slow generation.** Check spill, bandwidth, expert placement and GPU idle gaps. On AMD Linux inspect `drm-memory-gtt` in `/proc/PID/fdinfo/*`. Large spills at depth can reset the GPU. Compare draft acceptance and verification time on code, edits and prose separately.
- **Concurrency.** Add a cold long prompt during another reply. Try fewer slots with queuing and parked histories. Pyroclast multi-slot read timers can include waiting.
- **Client errors.** Check model ID, per-slot context, compaction reserve, output limits, effort mapping and image support. Test a tool call through its result. Include background requests.
