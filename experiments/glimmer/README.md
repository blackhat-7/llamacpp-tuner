# Glimmer shared chats

Does a single slot reread each chat after switching to another chat with the same files?
Use the same 32K-token C++ dump for both runs. The original is
`tmp/scratch/muse-glimmer15/prompt-32k.txt` (136,423 characters). A similar file works
for a new comparison. The exact checkpoint boundaries depend on the source.

Build with `engines/llama.cpp/muse-turbo/build.sh next`. Start a fresh
`muse-glimmer15` server for each run. Set the profile's `GLIMMER_CHAT_CACHE`
to 0 for the control and 1 for the shared cache. Keep the 24 GiB RAM cache.

```bash
python experiments/glimmer/chats.py tmp/scratch/muse-glimmer15/prompt-32k.txt --url http://127.0.0.1:6868
```

The script alternates three fixed histories over three turns. It renders each prompt
with `/apply-template` and continues the visible answer through `/completion`.
Each row gives the turn, workspace, cached tokens, newly processed tokens and answer.
See `docs/muse-glimmer15-research.md` for results and limits.

Add `--chat` for the streaming chat API with high reasoning and the server’s output
budget per request. A reply that uses the whole budget on reasoning counts as
missing. Each turn still supplies the same prior history to both builds.

## Cold prefill

Run the same source and lengths on each build. Use a source longer than the largest
requested length. The benchmark tokenizes it once, sends exact prefixes to the
native completion API at temperature 1 and requests one output token. Each cold
request disables reuse. Its follow-up adds one source token with reuse enabled.

```bash
python experiments/glimmer/prefill.py tmp/scratch/muse-glimmer15/rendered-200k-visible.txt 16384 32768 65536 98304 204750 --url http://127.0.0.1:6878
```

Compare `rate` on the lines with `cached` equal to zero. It includes replica
setup, handoff and the final single-GPU read. `wall_s` also includes the HTTP
request and first generated token. The follow-up should process only the new
token or replay up to four tokens from the last checkpoint.

To test a long extension, use `--append` with increasing lengths. This keeps
the one-token follow-up between reads. The second large request should reuse
32,769 tokens and read 32,767. Check the server log for a second dual GPU
prefill and check that both one-token follow-ups stay on the serving card.

```bash
python experiments/glimmer/prefill.py tmp/scratch/muse-glimmer15/rendered-200k-visible.txt 32768 65536 --append
```

To check short prefix reuse, send a short user question followed by a fresh
64K user message with the same chat template and caching enabled. The shared
header should fit in one microbatch. Check for `dual GPU prefill` in the log
and `cache_n: 0` in the second response timings. Change only the last question
on the long message. That turn should keep the shared body and read only the
changed suffix, with no new dual-GPU read.
