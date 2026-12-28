---
name: select-local-model
description: Compare local language and vision models for a workload, machine and client. Use for model recommendations before the model is chosen, including local coding agents, chat, documents, tools and images.
---

# Select a local model

Start from a real task that the current model fails or runs too slowly. Repeated compaction can come from the client's context budget. Slow first replies can come from a lost prefix cache. Fix those first when they explain the problem.

## Set requirements

Inspect available hardware, installed engines and the client's configuration. Ask only for missing constraints that affect the choice.

- Which tasks matter most? Include languages, tool calls, images, privacy, licensing and any restrictions on downloads.
- How long are typical and worst-case inputs **after** adding the system prompt, history, images and tool schemas? How much room must remain for output?
- How many users generate at once? Record acceptable queue delay, time to first visible text and the slowest acceptable rate per active reply.
- Record OS, processor, RAM, free space and available memory on each accelerator. Include other workloads and whether CPU offload is acceptable.

## Verify candidates

Check current official model cards, exact release files, engine support for the architecture and target device, and any license or access limits. When offline, date the available evidence and state what still needs checking. Distinguish the base model, fine-tune, quantization, projector, chat template and drafter. Similar names can hide different base models.

Estimate each device's share of weights, attention cache at the requested depth, recurrent state, compute buffers, draft and projector. Expert models still store all experts. Active experts affect work per token. Offload speed depends on actual bytes crossing the memory buses. Verify fit after a real request, including an image for vision. An advertised context limit only sets an upper bound.

For a comparable RX 7900 XTX system, the repo's `skills/tune-local-model/references/host-7900xtx.md` records Nano, Glimmer, Qwen4 and older trials. Use the hardware, task and sampling details when deciding which results transfer. Other machines need their own measurements.

## Compare outcomes

1. Prefer paired results on the user's tasks. Check a fresh prompt, an append-only follow-up and a realistic long chat. Include an actual tool result or image where relevant. Watch for loops, malformed calls and replies cut off during reasoning.
2. Compare successful tasks per elapsed hour, time to first visible text, output tokens including reasoning, peak memory and per-user speed. Hold client limits, effort and sampling constant when supported. Respect each model's required template. Record any differences.
3. Use relevant independent evaluations and issue reports to fill gaps. Label vendor results and estimates. Check the specific quant and fine-tune for quality regressions. A short benchmark or a different family size gives weak evidence for hard agent work.
4. Test the real workload mix. A background title or classifier request can evict a chat. A CPU helper may handle titles quickly yet take minutes to read a long prompt.

Recommend one choice, including the current model if it wins. Add an alternative only when it offers a material tradeoff. Give exact artifacts, compatible engine, evidence links, fit, measured or estimated speed and the main uncertainty. If two choices remain close, name the smallest paired test that would distinguish them. For a chosen model, proceed to tuning if requested.
