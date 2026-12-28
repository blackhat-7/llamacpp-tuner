---
name: tune-local-model
description: Tune a chosen local language or vision model. Use to choose an exact quant, compare engines, size context and caches, test offload or speculative decoding, measure agent workloads, or diagnose slow starts, stalls and memory failures.
---

# Tune a local model

Keep the user's quality and resource limits fixed. Measure successful tasks, queue delay and the slowest active reply at the requested depth. For results on a 7900 XTX and optional 4070, see [hardware trials](references/host-7900xtx.md). Treat these as examples for comparable setups.

## Before loading

- Record the exact file and revision, engine and build, driver, device placement, flags, client template, sampling and reasoning effort. Verify options against the binary's help. Inspect the repository files for all shards, projector and supported draft. Never substitute another quant silently.
- Check `lct ps --json`, port use, disk, RAM and each GPU. Leave room for the desktop and competing work. Never evict another session to fit a test. Start small. Get permission for long GPU runs and stop on memory pressure, overheating or driver resets.
- Budget weights, cache, recurrent state, compute buffers, draft, first-image projector and saved conversations. For standard attention with equal key and value widths, cache bytes per token are about 2 × attention layers × KV heads × head width × bytes per value. Check sliding windows, hybrid state and whether the engine divides context across slots.
- Confirm the estimate under load. Check engine allocations and resident memory after the first request. On Linux AMD, watch `drm-memory-gtt` in the server's `/proc/PID/fdinfo/*` for spill into system RAM. Large spills at depth have caused GPU resets.

## Establish a baseline

Start from the working configuration or one slot with the chosen artifact and full cache precision. Pin settings that can move with free memory. Hold weights, activation and cache precision, attention, target scoring, sampling and draft verification fixed. Do not skip experts, relax acceptance or cap thinking to gain speed. A lossy change needs explicit agreement and a separate quality comparison.

Use temperature 1 for reported speed. Use greedy runs only to check exactness. Compare seeded tokens and, where possible, logits on both short and long inputs. Investigate differences beyond rounding. Passing a handful of tasks cannot establish equal quality.

Wait for readiness. Some engines expose metrics while loading. Separate startup, first-use disk reads, fresh prompt processing and cached follow-ups. Use the native benchmark for individual kernels or stages. For example, with llama.cpp, replace the uppercase values and confirm support for depth on that build.

```bash
llama-bench -m MODEL -p PROMPT_TOKENS -n 0 -r 3 -o jsonl
llama-bench -m MODEL -p 0 -n 128 -d DEPTH -r 3 -o jsonl
```

## Compare real requests

Use the actual client when possible. From a repo checkout, `experiments/benchmarks/agent.py` checks seven tasks against an idle streaming Chat Completions endpoint. It needs usage counters and support for the requested sampling and tools. Confirm the endpoint and model ID first. Choose unused output paths.

```bash
python3 experiments/benchmarks/agent.py --url "$URL" --model "$ID" --output base.json
# Start the candidate with the same model ID and a fresh cache.
python3 experiments/benchmarks/agent.py --url "$URL" --model "$ID" --baseline base.json --output trial.json
```

The default retrieval case used about 13K tokens on Nano. Add `--long` to **both** commands for about 208K, only when the context and approved run budget allow it. Keep the same Python version, seed, effort and prompts per pair. Repeat across paired seeds and alternate run order. See `experiments/benchmarks/README.md` for tokenizer adjustments.

Check failures and finish reasons first. Compare wall time and `fixed_mix_decode_change_pct` so shorter answers cannot masquerade as faster generation. Record first generated and first visible delays, prompt tokens actually read, cached tokens and longest stream gap. Include reasoning in generated token counts. Measure each stream from first through last token. Report queue time separately where available.

## Change one thing

- **Slow first reply** — compare cold prompt throughput at depth. Sweep batch and microbatch separately. In llama.cpp `-ub` cannot exceed `-b`. A bigger batch consumes memory and can hit watchdog limits. Compare engine builds and CPU/GPU placement for prompt processing separately from generation.
- **Slow follow-up** — test a shared prefix, an append, then alternating chats. Check for changing dates, tool lists and system messages. Hybrid models may need a matching checkpoint. Count saved-chat RAM and disk traffic. In Pyroclast use the completed summary for fresh reads. In-flight counters include reused tokens.
- **Slow generation** — check spill, CPU memory bandwidth, expert placement and GPU idle gaps. Compare exact drafting on code, edits and prose. Track acceptance and time per verification pass. Copy-heavy edits can overstate typical gains.
- **Slow concurrent work** — add a cold long prompt halfway through another reply. Measure each stream, then try fewer active slots with queued requests and parked histories. Pyroclast multi-slot read timers can include waiting.
- **Client errors** — check actual model ID, per-slot context, compaction reserve, output limits, effort mapping and image support. Exercise the client's real tool call and result. Confirm that helper requests leave enough room for the main chat.

Report the exact launch or profile, measured depths, peak memory, repetitions and spread, what improved and what regressed. Keep the prior configuration available for rollback. Label estimates and untested conditions.
