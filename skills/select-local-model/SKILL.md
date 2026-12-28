---
name: select-local-model
description: Choose a local language or vision model for a workload, machine and client.
---

# Choose a model

Start with one slow or failed task. Check client compaction limits and prefix cache misses before recommending a replacement. Preserve other sessions. Ask only about constraints that change the decision.

1. **Workload.** Include languages, tools, images, privacy, licensing and download limits. Count system prompts, history and tool schemas at typical and maximum depth. Reserve output space. Set concurrency, queue delay and minimum speed per reply.
2. **Compatibility.** Verify official model cards, exact release files, engine support and device requirements. Distinguish the base, fine-tune, quantization, projector, template and drafter. Date offline evidence.
3. **Fit.** Budget weights, cache, recurrent state, compute buffers, draft and projector per device. Include competing workloads. All experts require storage even when few run per token. Check RAM, disk and offload bandwidth. Verify memory at depth with real inputs.
4. **Quality.** Compare a fresh prompt, follow-up and long chat under matched sampling, effort and client limits. Use each model's template. Include relevant images, real tool results and background requests that could evict the main chat. Check loops, malformed calls and truncated reasoning.
5. **Speed.** Compare successful tasks per hour, first visible text, total tokens including reasoning, peak memory and slowest concurrent reply. Prefer paired task results. Label estimates and vendor claims.

Recommend one model, including the current one if it wins. Give exact artifacts, engine, sources and key uncertainty. For a close call, name the smallest test that separates the candidates.
