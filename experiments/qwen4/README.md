# Qwen4-35B-A3B

Question: the best quality Qwen4-35B-A3B file this PC runs fast, with several slots and the longest context.
Numbers and the method: `docs/qwen4-research.md`.

- `speed.py build --server URL --src LLAMA_CPP_TREE --tokens N --out FILE`: a code-dump prompt of N tokens with three
  "deploy key" facts at 10/50/90% depth (the server's own tokenizer counts the tokens).
- `speed.py run --server URL --label NAME [--prompt FILE] [--kinds code,prose,recall] [--parallel N]`: code, prose
  and recall requests at the sampling clients get (temperature 1, top-p 0.95, top-k 20, thinking off); prints the
  server's own decode and prompt-read speeds and MTP acceptance. `--parallel N` sends N copies at once (each with a
  unique first line, so they share no cache) and adds their decode speeds.

Results append to `$LCT_HOME/experiments/qwen4/results.jsonl` (`LCT_HOME` defaults to the repo's `tmp/`).
Prompt files from the 2026-11-15 model hunt sit in `$LCT_HOME/model-hunt/prompt_*.txt` (same 248K vocabulary).
`build` needs a llama.cpp server (`qwen4-vk`): Strata's server has no `/tokenize`. The 418K prompt in the research
was cut by characters (3.9 a token) with the same needles and counted with `llama-tokenize`.
