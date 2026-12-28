---
name: run-local-model
description: Set up lct, download exact GGUF files, run an inference server or an existing engine command, and manage local profiles, stacks and server health. Use when a model or engine has been chosen.
---

# Run a local model with lct

Use `lct` from the installed tool or `uv run lct` from a checkout. Keep the same invocation and environment throughout. Check `lct --help` and the relevant subcommand before assuming an older version supports a flag.

For a fresh install on Linux or macOS, use Python 3.11+, Git and uv. Run `uv tool install git+https://github.com/blackhat-7/llamacpp-tuner` if lct is missing and you are working outside a clone. Run the checks below on the machine that will host the server.

## Inspect first

```bash
lct profiles --json
lct models --json
lct ps --json
```

- `profiles` gives the active file path, profile names and stack members. `LCT_PROFILES` selects another file. `LCT_HOME` sets the data directory.
- `models` lists local GGUF paths and sizes. Check free disk space before pulling, including all shards, the projector and any separate draft.
- `ps` shows managed servers. Check other processes, the intended port and free memory on **each** target device. Reuse a matching server. Do not interrupt another session or stop the model serving your own agent.

## Run in the foreground

For llama.cpp, use `lct setup` if needed. For a text-only model, replace the repository and file below with the user's exact selection. Check the repository file list first. For an unambiguous quantization, `--quant NAME` can replace `--file exact.gguf` in both commands. Never silently substitute another quantization.

```bash
lct pull owner/repo --file exact.gguf --no-mmproj
lct serve owner/repo --file exact.gguf --no-mmproj --host 127.0.0.1 --port 8080
```

- Use `lct serve /absolute/model.gguf` for a local file. Omit `--file` and `--quant` because either makes MODEL a repository ID. Use absolute paths for local binaries, models and configs in saved profiles. For vision, replace `--no-mmproj` on pull with `--mmproj-file exact-projector.gguf` and on serve with `--mmproj /absolute/projector.gguf`.
- `--server /path/to/llama-server` selects a different llama.cpp build. Use `--env KEY=VALUE` for process settings and `--extra-args '...'` for the engine's flags. Check that build's help. Keep the user's sampling, context and precision requirements.
- Check `lct serve --help` for other engines. Strata takes a run configuration, Loom takes a package directory and Pyroclast takes a target GGUF. Check the matching `engines/` recipe in a checkout for hardware, license and build requirements.
- For an already installed executable, inspect its help and use `--backend command`. For example, replace MODEL with the chosen model in `lct serve vllm --backend command --port 8000 -e 'serve MODEL --host {host} --port {port}'`. The executable receives arguments directly. Keep loopback unless the user requests remote access.

## Save and verify

Use the tested arguments after the profile name. Saving does not start the server. If a foreground test is still running, end that test before using its port again.

```bash
lct save chat owner/repo --file exact.gguf --no-mmproj --host 127.0.0.1 --port 8080
lct up --timeout 60 chat
lct ps --json
```

- Review imported profiles before running them. They can execute programs. Keep secrets out of the file. Use `lct save --force chat ...` only for an intended replacement. Saving rewrites the file and drops comments.
- Group existing profiles on distinct ports under `[stacks]` in the file from `lct profiles --json`. List each member once. For example, `work = ["chat", "embed"]` requires both names. Press F5 in the TUI to reload CLI changes.
- If `up` reports different settings, the existing server still uses the earlier arguments. Confirm it is safe to restart before stopping it. Changes to external files or the inherited environment require separate checks.
- The command backend checks that the executable or its worker owns the listening socket. Use a foreground server. A port owned by a separate daemon or an OS restriction on reading sockets can fail the check.
- The timeout bounds the wait in seconds. Servers keep running. A null URL means the server has not reported a listener yet. Check status and logs before retrying.
- For an OpenAI-compatible chat server, check `/v1/models` at the reported URL, then send a short `/v1/chat/completions` request with the returned model ID. A listening port alone cannot prove that generation works. Check tools, images or streaming if the client depends on them.

On failure, inspect the profile log under the data directory's `servers/` folder. Report the failing step without exposing secrets. Stop only the intended managed server with `lct down chat`. Bare `lct down` stops all managed servers. Report the endpoint, model ID and what passed.
