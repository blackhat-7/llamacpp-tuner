# Public benchmarks

Question: how do the local models score on public benchmarks next to published numbers?
Results: `docs/gpqa-diamond-2026-11-26.md`.

- `gpqa.py DATA.parquet OUT.jsonl --model ID [--sampling JSON] [--limit N] [--stop-at UNIX] [--cool-below °C]`:
  GPQA Diamond against an OpenAI-compatible server on :6868, one question at a time, seeded order, resumable.
  Data: `fingertap/GPQA-Diamond` (ungated mirror). Needs `uv run --no-project --with pandas --with pyarrow`.
- `score.py A.jsonl B.jsonl`: scores on the shared questions, 95% intervals, paired McNemar test.
- Quick-eval research (`docs/quick-eval-research.md`), no GPU: `gpqa_cost.py A.jsonl B.jsonl` (where
  tokens go, what a 15-minute run says); `matharena_fetch.py NAME OUT.csv` (`--with duckdb`; per-answer
  public results, e.g. `smallmath_outputs`); `cat_sim.py CSV [LO HI]` (how many questions recover a
  model's score); `ab_power.py CSV` (questions an A/B needs). The last two need `--with numpy`.
- Outputs: `$LCT_HOME/experiments/benchmarks/`.
