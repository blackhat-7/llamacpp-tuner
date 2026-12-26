#!/usr/bin/env bash
# Teacher-forcing only. No text generation or speed claims from this run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
d="${LCT_HOME:-$PWD/tmp}/experiments/nano-int8"
run=experiments/nano-int8/run.sh
python - <<'PY' >"$d/sample.txt"
import json
from experiments.benchmarks.agent import cases

for name, request, answer in cases(42, False):
    if name == "recall":
        break
    print(request["messages"][-1]["content"])
    print(json.dumps(answer))
PY
"$run" off tokens --file "$d/sample.txt" >"$d/sample.ids"
for mode in off decode prefill both; do
    "$run" "$mode" logits --ids "$d/sample.ids" --from 0 --out "$d/$mode"
done
for mode in prefill decode both; do
    for path in prefill decode; do
        printf '%s %s ' "$mode" "$path"
        python experiments/benchmarks/compare_logits.py "$d/off.$path" "$d/$mode.$path" \
            --ids "$d/sample.ids" --start 0 --vocab 262144
    done
done
