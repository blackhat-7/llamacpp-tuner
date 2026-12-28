# Run the Reddit collector

Reddit reports help find promising model files, engines and settings. The collector writes a separate live feed. A post cannot create a verified benchmark, change the estimator or start a model.

## Setup

Use the server’s existing OAuth app. Confirm that its [approved scope](https://support.reddithelp.com/hc/en-us/articles/42728983564564-Responsible-Builder-Policy) and [terms](https://redditinc.com/policies/data-api-terms) cover automated access, processing and any public display. Keep the secret on the worker host. Configure these environment variables in its private service environment.

| Variable | Purpose |
|---|---|
| `REDDIT_CLIENT_ID` | Existing app ID |
| `REDDIT_CLIENT_SECRET` | Existing app secret |
| `REDDIT_USER_AGENT` | Identify the deployment and operator to Reddit |
| `LCT_BOARD_DATABASE` | SQLite path or PostgreSQL connection URI shared with the API. Defaults to `$LCT_HOME/board.sqlite3` |

Run one pass from a checkout. Run the website in a separate terminal using the same database.

```sh
uv run --extra boards lct board watch --once
uv run --extra boards lct board web
```

Inspect the feed at [localhost](http://127.0.0.1:7878/v1/community). It may be empty even after a successful pass. To poll continuously, run the worker in the foreground or under a service manager with automatic restart.

```sh
uv run --extra boards lct board watch --interval 180
```

The defaults are r/LocalLLaMA, r/LocalLLM and r/ROCm. Repeat `--subreddit LocalLLM --subreddit ROCm` to replace the list. One [read-only PRAW client](https://praw.readthedocs.io/en/stable/getting_started/quick_start.html) polls posts and comments. No user login is needed. When a fetch fails, the continuous worker backs off and retries. A one-shot run exits with an error.

Check worker progress without printing credentials or comments.

```sh
uv run --extra boards python -c 'from llamacpp_tuner.cache import board_database; from llamacpp_tuner.boards.community import worker_status; print(worker_status(board_database()))'
```

`last_poll` is the Unix time of the last successful listing pass. `pending` counts queued and in-progress threads. `reports` counts distinct visible reports.

## What gets through

- **Reported** means the source line names hardware, model, quant, engine, temperature, prompt depth and a speed with a known phase. The worker cannot verify effective target sampling or actual hardware.
- **Incomplete** means evidence is missing, ambiguous or disputed. A 256K allocation does not establish that 256K tokens were read. A top-k flag alone does not establish which sampler ran.
- **Excluded** means the report tripped a screening rule. Examples include synthetic timing, incompatible sampling, promotional text, aggregate throughput and speeds inconsistent with engine counters. Inspect the evidence before judging a result.

The parser reads a single line or a labelled table row at a time. It separates prompt reading from generation. Exact duplicates after normalization count once. Each item links to the source and includes the excerpt, revision digest, fields and any warnings. Ranges and uncertainty stay in the excerpt. GPU counts and laptop qualifiers stay with the device name. For search, `hints` holds unconfirmed names from up to four lines before and two after in the same source. Hints never fill missing fields or change the status. `source_id` identifies the post or comment. `line` starts at one and counts the post title first. Other replies can flag corrections. They cannot supply missing numbers. Treat every field as untrusted text.

## Optional local review

```sh
uv run --extra boards lct board watch --model-url http://127.0.0.1:8080/v1/chat/completions
```

Use a dedicated local OpenAI-compatible endpoint that accepts model ID `local`, JSON responses and no tools. Keep prompts out of logs and external services. The reviewer sees bounded excerpts of a claim, its parent and nearby replies. It checks up to eight non-excluded claims per thread, with priority for complete reports. Only warnings with matching source text are accepted. The model cannot supply numbers, upgrade a report or run a command. If it is unavailable, rule-based screening still works.

## Coverage and removal

The worker starts with 100 items per listing and revisits up to 500 with a one-minute overlap. It processes up to eight threads per pass, fetches up to three [additional reply batches](https://praw.readthedocs.io/en/stable/code_overview/other/commentforest.html) per thread and marks partial threads. It keeps at most 240 threads with 24 reports each. It can miss late replies or older traffic after a long outage. Use it for discovery, never as a census.

Each watched thread is due for a fresh read after six hours, including quiet threads. Refresh clears old claims before extraction. A superseded job cannot republish them. Missing and deleted content drops out on refresh. The API hides observations after 24 hours without a fresh read, even if the worker stopped. A running worker purges expired payloads. Keep this feed out of static catalogs, caches and backups. Monitor the worker and honor [Reddit’s removal requirements](https://support.reddithelp.com/hc/en-us/articles/16160319875092-Reddit-Data-API-Wiki). If retiring the worker, stop serving the feed and purge its `reddit_threads` and `reddit_checkpoints` tables. The same database may also hold unrelated benchmark submissions.
