---
name: run-local-model
description: Install lct, pull models, manage local servers and check readiness.
---

# Run a model

Use `uv run lct` in a clone. Otherwise use `lct`. If missing, install with `uv tool install git+https://github.com/blackhat-7/llamacpp-tuner` (Linux/macOS, Python 3.11+, Git, uv).

## On the host

- `lct ps --json` lists managed servers. Reuse a verified match. Preserve existing sessions, including your own agent's server.
- `lct profiles --json` lists profiles, stacks and the active file. `LCT_PROFILES` selects the file. `LCT_HOME` sets the shared data directory. Review unfamiliar profiles because they can execute programs.
- Check ports, disk and free memory per device. Keep loopback unless asked otherwise. Filter `lct models --json` locally if locating a GGUF.

## Launch

Existing profile or stack? Run `lct up --timeout 120 NAME`. For a new llama.cpp profile, run `lct setup` if needed. Substitute the verified repository and filename.

```bash
lct pull owner/repo --file exact.gguf --no-mmproj
lct save chat owner/repo --file exact.gguf --no-mmproj --host 127.0.0.1 --port 8080
lct up --timeout 120 chat
```

- An unambiguous `--quant NAME` can replace `--file` on both commands. Never substitute quants. For local files, skip pull and use an absolute path without either selector.
- For vision, replace `--no-mmproj` with `--mmproj-file NAME` on pull and `--mmproj PATH` on save.
- For foreground use, replace `save chat` with `serve` and skip `up`. See `lct serve --help` for installed TCP servers (`--backend command`).
- Keep secrets out of profiles. Saving drops TOML comments. Use `--force` only for intended replacements.

## Verify

A timeout leaves servers running. A null URL means no reported listener. Check status and the tail of `servers/NAME.log` before retrying.

Test the API. For OpenAI chat, get the ID from `/v1/models` and send a short request to `/v1/chat/completions`. Report URL, ID, result and stop command (`lct down NAME`). Bare `lct down` stops all managed servers.
