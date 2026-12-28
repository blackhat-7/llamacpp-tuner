# Choose a local model

Start with the job, occupied input and reply space per agent. The board compares a specific model revision, quantized files, engine and device plan. A **trial** means the configuration is worth testing. Only a measured, paired win can support a **switch**. No setup in the initial catalog has that level of independent evidence.

## Start here

From a checkout, run these commands separately.

```sh
uv run lct board --mine --task coding --context 32768 --limit 8
uv run lct tui
uv run --extra boards lct board web
```

Open [the board](http://127.0.0.1:7878). Choose **My setup** and edit the hardware preset, available memory, occupied context, agent count and minimum generation rate. Leave the device list empty for a CPU. For Apple Silicon use one Apple device and the same shared capacity in the RAM field. The web server receives these selections. The CLI detects local hardware without sending it.

**Input** counts tokens already in the prompt and history. **Reply** reserves space for reasoning and the answer. The default is 4,096 tokens. For a 256K window use 252K input plus 4K reply. A full 256K input needs a larger window to generate anything. The board never shortens an input automatically.

**Fit** checks memory, workload capabilities and engine compatibility. **Target** checks the requested speed per active agent and maximum queue delay. A likely fit can still have an unknown target. When evidence is missing, compare the trial builds. Only independently repeated measurements can produce a pick.

- **Releases** lists reviewed models by the original Hub repository’s creation date. This can predate public release. The server also shows unreviewed repositories and file changes separately. Use **Newest model** to sort the table without changing the recommendation.
- **Quality evidence** lists studies for this task. Select a test to compare scores, exclusions and source conditions. A blank or missing test means unknown quality. Pin two builds to see their results side by side. Tool-only diagnostics require the `tools` capability.
- **Explore** one row per model or all builds. Expand alternatives to compare files with the same nominal quantization. Search by model, publisher, quant, method, engine, filename or SHA-256.
- **Pin** up to three builds with the plus button. Inspect an individual row for memory at other depths, evidence, repository revision and installation preview. Set the installed build as the baseline to see whether switching is justified.
- **Measurements** separates capped timing samples, fidelity diagnostics and graded tests. Use the prompt controls to see how depth and cache reuse affect the relative order of engines. [What we measured locally](../llamacpp_tuner/boards/site/board-validation.txt).
- **Reddit** displays live leads on a server with the [collector](board-sources.md). Missing settings stay missing. Nearby mentions are search hints. A report can suggest a configuration without qualifying for a ranking.

In the terminal press **3** for Boards. Use **m** for all hardware or your machine, **t** for task, **x** for input, **b** for reply space, **u** to apply a suggested shorter input, **g** for agents, **v** for minimum rate, **f** for capability and **/** to search. Move with the arrow keys. Press **p** to set the highlighted recipe as your baseline, **Enter** to inspect it and **Esc** to return.

## Compare a specific configuration

```sh
uv run lct board --gpu 'RX 7900 XTX:24' --gpu 'RTX 4070:12' --ram 96 \
  --task coding --context 200000 --reply-tokens 4096 --agents 2 --min-tps 60 \
  --max-queue-s 15 --current muse-glimmer15 --json
uv run lct board --mine --task chat --link http://127.0.0.1:7878
uv run lct board --search 'Qwen3.8 27B IQ3_S'
```

The link includes the selected hardware and constraints. Open it on a board you trust. A search filters the rows after ranking. It cannot promote an inferior result. Add required capabilities with repeated `--tag` options.

### Download the exact files

```sh
uv run lct board install qwen3-0-6b-unsloth-q4-k-m --save trial --context 8192
```

Check the preview before accepting. The installer uses the bundled catalog, pins the Hub revision, checks every shard and side file against its SHA-256 and refuses to overwrite a profile. A web preview includes `--snapshot` to catch a different local catalog. For a portable llama.cpp text recipe, `--save` creates a loopback profile on port 8080. Install the engine with `lct setup` if needed, then use `lct up trial` when the port is free. The installer takes the total window per slot. The website adds input and reply space when generating that command. A custom engine needs a separate setup. Check its license and build notes. The installer cannot run commands from a website, post or downloaded catalog.

## How the decision works

1. Estimate memory from actual file sizes, known runtime requirements, draft model, occupied key/value cache and active slots. Check devices separately. For unknown buffers the trial heuristic reserves 10% headroom. Recurrent state, cache compression, kernel support and offload can change actual fit. Validate at depth before relying on it.
2. For trials, compare models that fit and appear together in a study of the chosen task. A model leads a peer when at least one shared test favors it and none favors the other. Ties and disagreements count as mixed. Each peer counts once. The board uses leads minus losses to order trials, with coverage, task specialization and model date as additional signals. Different opponent pools make this a test priority, never an accuracy estimate. The last trial can surface a newer direct challenger or a recent untested release. Reordering studies or repeating a comparison cannot add votes.
3. Compare at matched task, protocol, placement, hardware, context and load. Verification requires independently repeated, complete sampled sessions with timing, peak memory, task outcomes and failures. The target must sample at temperature 1 with full computation, exact verification and uncapped reasoning. A greedy proposer alone does not disqualify an exact sampled target.
4. Score coding by correct work per wall hour including failures and waiting. One matching trusted failure can veto a setup before replication. Positive results need the same task and seed set on at least two independent machines. A switch requires paired evidence with no lost successes and a consistent improvement across independent machines. Historical and partial measurements remain visible. Chat uses time to first visible output. Documents and writing need graded task outcomes. There is no universal quality score.

A **model test** provides context when comparing trials. Compare only within a shared study. The catalog links to the original tables for [coding agents](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md), [conversation and document reasoning](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md), [retrieval](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/README.md) and [fiction consistency](https://github.com/Picrew/ConStory-Bench/blob/3f4195adda94d977ad9bd56f58ec51eaf1a1cd93/README.md). These results do not establish accuracy for a particular quant, or performance at your input depth.

**Quant references.** The board also matches repository, quant label and llama.cpp engine to [OpenEvals Terminal-Bench 2.1](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) with the Pi harness. It uses only rows with all 88 tasks graded and shows the reported interval and effort. A provisional row used less than the highest supported effort. The exact file revision and settings are not established. Within a model, prefer tested variants and flag a quant if its interval falls fully below another fitting variant at the same effort. The board also uses published fidelity diagnostics as a tie-breaker. Neither type of evidence awards a verified win. Q4 remains a starting point when several builds fit. Inspect low-bit variants carefully before replacing current weights.

**Memory placement.** For certain portable GGUFs, llama.cpp maps the large lookup table from disk. On discrete GPUs the board separates that file from GPU memory. Downloads include all bytes. RAM use and latency depend on which pages are resident. CPU-only and unified-memory estimates conservatively include the whole table. The installer verifies and links any shared second shard. See the [Qwen4 file layout](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).

Speed ranges require comparable crossover tests. Without them, the site may only suggest a test. For eligible dense builds on a single device, `--bandwidth-gbs` takes **measured sustained decimal GB/s**. The one-pass estimate divides that bandwidth by the bytes of weights and occupied cache read per token. It omits compute, transfer overhead and many kernel effects. For other eligible models, including routed experts, the board can show cache traffic alone. That calculation multiplies bytes per occupied token by input depth, concurrent agents and target rate. It excludes weights and compute. On known hardware a sourced peak is a reference for this scenario. Where available, your measured rate takes priority. A traffic warning deprioritizes an experiment. It cannot verify a speed or reject a successful measured run. A CPU-only query provides memory estimates because RAM capacity alone cannot identify the processor. There is no calibrated accuracy guarantee for unseen hardware.

## Library and API

```python
from llamacpp_tuner.boards.client import machine, recommend, results

job = {**machine(), "task": "coding", "context": 32768, "agents": 2}
decision = recommend(job)
print(decision["verdict"], decision["pick"], decision["reason"])
for row in results(job, search="Q4", limit=5)["rows"]:
    print(row["id"], row["fit"], row["reasons"])
```

| HTTP endpoint | Returns |
|---|---|
| `GET /v1/boards` | Tasks, version and counts |
| `GET /v1/boards/{task}/results` | Filtered rows with recipes and the unfiltered verdict |
| `POST /v1/recommend` | JSON decision, ordered IDs, memory breakdown, evidence and next test |
| `GET /v1/recipes/{id}` | Files, revision, hashes, notes and run history |
| `GET /v1/catalog` | Versioned snapshot with an ETag |
| `GET /v1/releases` | Last public Hub check with pending repositories, changed files and errors |
| `GET /v1/community` | Live reports and worker status. Filter with `search`, `status` and `offset` (100 per page) |
| `POST /v1/runs` | Authenticated, opt-in [report inbox](board-reports.md). Disabled by default |

```sh
curl -fsS http://127.0.0.1:7878/v1/recommend --json \
  '{"task":"coding","gpus":[{"name":"RTX 4090","vram":24}],"ram":64,"context":32768,"agents":2}'
curl -fsS 'http://127.0.0.1:7878/v1/boards/chat/results?tags=tools&limit=10&offset=0'
curl -fsS http://127.0.0.1:7878/v1/catalog -o catalog.json
uv run lct board --catalog catalog.json --mine --limit 5
```

The four tasks are `coding`, `chat`, `documents` and `writing`. The results endpoint uses JSON for `gpus`, comma-separated `tags`, and supports `ram`, `context`, `reply_tokens`, `agents`, `min_tps`, `max_queue_s`, `bandwidth_gbs`, `current`, `engine`, `evidence`, `search`, `limit` (1–200) and `offset`. Omit `gpus` for all hardware. Use an empty array and specify RAM for CPU.

Ranking rules version 3 returns the required per-agent `window`, an optional `suggested_context` and a nullable `pick`. A `match` is a measured option. A `try` response lists experiments in `shortlist` with no pick. Look at `target` for measured status and `speed_hint` for estimates. Download a fresh snapshot after updating older clients.

Only use trusted snapshots. The digest detects changes and identifies the exact data used. It cannot authenticate a publisher. The catalog flags snapshots older than 30 days. The same query, ranking version and snapshot give the same ordering across clients.

## Check releases and task results

```sh
uv run lct board refresh
uv run lct board releases
```

Run the refresh periodically on the server. The check reads public metadata for all pinned repositories and samples recent and trending GGUFs from their publishers. It compares file digests and ignores changes to descriptions alone. A pending repository can be an older project trending again. Review compatibility, calibration and file identity before adding weights to the installable catalog. Discovery never installs or executes remote files.

The same command refreshes OpenEvals quant references for existing builds. A failed fetch preserves the last usable report. The default API picks up a new score snapshot on its next request. Reopen a stale web view or restart a long-running terminal session for the latest scores. The browser-only export and explicit catalog files stay pinned. Discovery and refreshed scores live in `$LCT_HOME/boards/`. The CLI and terminal use the packaged references offline if there is no usable refresh.

## Run and maintain

Install the service extra with `uv sync --extra boards`. Run one worker per database. SQLite is the default for a personal deployment. Use a PostgreSQL connection URI in `LCT_BOARD_DATABASE` for shared storage. Read [collector setup and deletion handling](board-sources.md) before enabling collection. Keep credentials on the worker. Protect the service with network access controls. For an external deployment use TLS, request limits and operational monitoring. The local development server alone has no public traffic guarantee.

The browser-only edition runs the same ranking source in a Web Worker via a pinned Pyodide runtime from jsDelivr. Its default task views are precomputed. It includes no Reddit data, submission inbox, credentials or local profiles. Generate it in an empty directory and serve it locally.

```sh
uv run python -m bench.export_board tmp/static-boards
python -m http.server 8000 --bind 127.0.0.1 --directory tmp/static-boards
```

- Review artifact drift with `uv run python bench/check_catalog.py`. Add exact files to `llamacpp_tuner/boards/weights.json`. Keep a build ID tied to one version. Never carry evidence to a different revision.
- Add reviewed observations with sources to `measurements.json`. Keep calibration data and independent evaluations distinct. The collector and upload inbox cannot edit this file. Run the ranking tests before releasing a new catalog. Change the ranking version when rules change.
- Run `uv run pytest` for the Python checks. With a local test server and Node 24, run `npm install --prefix tmp/ui-test --ignore-scripts jsdom@31.3.0` then `NODE_PATH="$PWD/tmp/ui-test/node_modules" node tests/board_ui.cjs 7878` for the interactive flow. Use only a trusted local test server.
