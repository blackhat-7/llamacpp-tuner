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
