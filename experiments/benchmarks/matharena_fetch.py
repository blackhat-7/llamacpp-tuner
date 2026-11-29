"""Per-answer results of a MathArena benchmark (all public models) as a small CSV.

Reads only the needed columns of the Hugging Face parquet over HTTP, so a 250 MB
dataset costs a few MB. Columns out: model_name, item, level, s (sample), tok, ok.

    uv run --no-project --with duckdb python -I matharena_fetch.py smallmath_outputs OUT.csv
"""

import json
import sys
import urllib.request

import duckdb

name, out = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(
    f"https://datasets-server.huggingface.co/parquet?dataset=MathArena/{name}"
) as r:
    urls = [f["url"] for f in json.load(r)["parquet_files"]]
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
cols = {c[0] for c in con.execute(f"describe select * from read_parquet({urls!r})").fetchall()}
level = "try_cast(level as int)" if "level" in cols else "null"
con.execute(
    f"""copy (select model_name, problem_idx::int item, {level} level, try_cast(idx_answer as int) s,
    try_cast(output_tokens as int) tok, (lower(correct::varchar) = 'true')::int ok
    from read_parquet({urls!r})) to '{out}' (header)"""
)
print(con.execute(f"select count(*), count(distinct model_name), count(distinct item) from '{out}'").fetchone())
