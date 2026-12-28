# lct

Run local models from your terminal or a coding agent. Save a launch command once, start it by name and watch requests as they run.

[Leaderboards](docs/boards.md) · [First chat](#first-chat) · [Other engines](#run-another-engine) · [For AI agents](#for-ai-agents) · [User guide](docs/usage.md) · [Architecture](docs/architecture.md)

![lct tui switches between the model library and live charts of generation speed, tool calls and memory use](docs/assets/dashboard.gif)

*Run `lct tui`. Press `1` to manage servers, `2` to watch requests and `3` to compare models. This demo uses sample activity.*

## Find a model for your machine

Compare exact model files, engines and memory needs with the [leaderboards](docs/boards.md). Choose a workload, adjust the context per agent and inspect the evidence behind each suggestion.

```bash
uv run lct board --mine --task coding --context 32768 --limit 5
uv run --extra boards lct board web
```

Open [the dashboard](http://127.0.0.1:7878). The terminal works offline. A candidate marked **Try** still needs a local test.

## First chat

You'll need Linux or macOS, Python 3.11+, Git and [uv](https://docs.astral.sh/uv/). From a clone, skip the install command and use `uv run lct` in place of `lct`.

**1. Install lct and set up llama.cpp.**

```bash
uv tool install git+https://github.com/blackhat-7/llamacpp-tuner
lct setup
```

**2. Download a small text model and save it as `chat`.** If you already have a GGUF, [use the local file](docs/usage.md#save-a-launch) instead.

```bash
model=Qwen/Qwen2.5-0.5B-Instruct-GGUF
lct pull "$model" --quant Q4_K_M --no-mmproj
lct save chat "$model" --quant Q4_K_M --no-mmproj --host 127.0.0.1 --port 8080
lct up --timeout 120 chat
```

**3. Send a request.** Look for the reply in `choices[0].message.content`.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name a moon of Mars in one word."}],"max_tokens":64}'
```

Run `lct down chat` when you're done. Next time, just run `lct up chat`. If startup times out, check `lct ps` before retrying. [Troubleshooting](docs/usage.md#troubleshooting)

## Run several servers together

A **profile** saves one server's settings. A **stack** gives several profiles a single name. Here, `local` starts a chat model on port 8080 and an embedding model on port 8081.

![Terminal running lct up, ps and down for a stack with chat and embedding servers](docs/assets/stack.gif)

[Create a stack](docs/usage.md#start-several-servers) · [Find your settings](docs/usage.md#paths-and-upgrades) · [Terminal shortcuts](docs/usage.md#serve-keys)

## Run another engine

Use [a built-in backend](docs/usage.md#engines) or run an installed server with `--backend command`. For example, with vLLM installed, replace `MODEL` with the model you want to serve.

```bash
lct save experiment vllm --backend command --port 8000 \
  --extra-args 'serve MODEL --host {host} --port {port}'
lct up --timeout 120 experiment
```

lct checks that the process owns the listening port. Send a request to verify the model. Stop it with `lct down experiment`.

## For AI agents

In a clone, try this prompt with the [run guide](skills/run-local-model/SKILL.md).

> Use `skills/run-local-model/SKILL.md` to start a small chat model on a free local port. Verify one reply and give me the URL, model ID and stop command.

For other projects, copy the [skill folder](skills/run-local-model/) into your agent's skills directory. Scripts can use [JSON output](docs/usage.md#inspect-state-from-a-script).

## Guides

| I want to… | Start here |
| --- | --- |
| Choose a model that fits my hardware | [Model selection](skills/select-local-model/SKILL.md) |
| Use images or a fine-tuned adapter | [Vision](docs/usage.md#enable-image-input) · [LoRA](docs/usage.md#lora-adapters) |
| Generate or edit video | [ComfyUI setup](docs/usage.md#video) · [Video skill](skills/make-video/SKILL.md) |
| Compare engines on my workload | [Tuning](skills/tune-local-model/SKILL.md) · [Build recipes](engines/README.md) |
| Add a backend or understand a design choice | [Architecture](docs/architecture.md) · [Decision history](DECISIONS.md) |
