---
name: tune-local-model
description: Compare engines, tune context, offload or drafting, and diagnose slow inference or memory failures.
---

# Tune a chosen model

## Protect the baseline

- Record exact artifacts, build, driver, devices, flags, template, sampling and reasoning effort. Verify support with the binary. Keep the working profile for rollback.
- Check `lct ps --json`, ports, disk and free memory per device. Preserve active sessions. Start small. Get approval for long GPU runs. Stop on memory pressure, overheating or driver resets.
- Budget weights, buffers, recurrent state, draft, projector and parked chats. For standard attention, KV bytes per token ≈ 2 × layers × KV heads × head width × bytes per value. Account for sliding windows, hybrid state and slots. Verify allocations after a real request.
- Keep all experts, target logits, full draft verification and weight, activation and KV precision. Never cap thinking for speed. Lossy trials require approval and separate quality checks.

## Compare one change

Keep builds and unrelated requests out of timed runs. Check the final allocation and confirm the changed path runs before expanding the test. Group warm probes on the same loaded build only when their histories match. Start fresh for cold comparisons.

Wait for an actual response. Separate startup, cold reads and cached follow-ups. Check seeded tokens and logits at short and long depths. Investigate differences beyond rounding. Use greedy runs only for exactness and temperature 1 for speed.

Alternate baseline and candidate across paired seeds on the same client tasks. Compare failures and finish reasons first. Report successful tasks per hour, queue delay, first visible text, fresh and cached tokens, peak memory and slowest active stream. Include reasoning in generation counts. Give the exact launch, depths, repetitions, spread and regressions.

Save full logs locally. Read changes and failures instead of repeating whole logs. For independent work, pass the paths, settings, constraints and decision to check. Keep the original evidence available for review.

## Read only when applicable

- [Benchmarks and diagnosis](references/measure.md) for commands and symptom-specific checks.
- [RX 7900 XTX trials](references/host-7900xtx.md) for comparable hardware and workloads.
