# Board evidence on the reference PC

## Local checks on 2026-12-28

One Linux machine with an RX 7900 XTX, an RTX 4070 and 96 GB of system RAM. The running Muse Glimmer 1.5 30B INT4 server used the Glimmer Turbo build, one active slot and the FP16 KV profile. The installed target and DFlash2 draft SHA-256 digests matched the catalog. These are single-host submissions. The client did not independently attest runtime sampling, peak memory or placement in each phase.

Run the [agent check](board-reports.md) with Python 3.11.14, temperature 1, top-p 1, min-p 0.005, top-k 0, high effort and seed 42. It requests streamed answers without a token cap. The short and long runs used the same server without a restart. Cache contents could carry over.

| One stream | Checks passed | Total seconds | Retrieval input | Cached input | Retrieval prompt tokens/s | Retrieval decode tokens/s | Follow-up decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | 7/7 | 57.72 | 12,959 | 145 | — | 155.8 | 142.9 |
| Long | 7/7 | 162.42 | 204,644 | 0 | 1,861.6 | 101.9 | 115.2 |

Only retrieval and its follow-up used the long input. Retrieval took 110.14 seconds to first token and 115.29 seconds to first visible output. The follow-up reused 204,645 of 204,694 tokens. The first stream event took 0.43 seconds and the first visible answer text took 6.50 seconds. The initial event can be reasoning.

### Staggered coding requests

Use an idle server. The long test can occupy it for minutes. The driver starts a second request on the first content or reasoning event. Each task gets its own synthetic prefix from the Python standard library. It uses the same decoding settings with seeds 71 and 72. The grading functions come from the agent check.

```sh
uv run python -m bench.board_load --model muse-glimmer15 --chars 922000
```

| Task | Input tokens | Cached | Start, s | First token delay, s | Wall time, s | Decode tokens/s | Grader |
|---|---:|---:|---:|---:|---:|---:|---|
| Cache trace | 204,751 | 0 | 0 | 110.70 | 125.86 | 123.9 | Fail |
| Binary search repair | 204,765 | 0 | 110.70 | 125.84 | 139.84 | 114.2 | Pass |

Elapsed time was 250.54 seconds. The requests overlapped, but the second response started streaming after the first ended. The first-token delay includes waiting and prompt processing. We cannot separate them here. This run does not prove a 60 tokens/s floor on two simultaneously generating agents.

The failed trace was repeated on its own with the same seed and a warm cache. It passed with 204,746 cached tokens and took 17.88 seconds. The first response was not retained. The cause of the first failure is unknown. Keep that failure in the original result.

### Older task evidence

Two local Forseti reports cover the same ten hard tasks with two attempts each. Both used the same suite identifier `aa1804e50155`, a 900 second trial budget and 40 turns. Muse passed 17/20 on December 19 with harness `9b8e1acfbb52`. Nano passed 12/20 on December 21 with harness `bb6452847c39`. The reports lack sufficient build and placement details. Keep them unlinked, withhold a winner and rerun with the same harness before making a recommendation.
