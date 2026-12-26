#!/usr/bin/env bash
# Use the Nano profile's target, draft and serving options without modifying the live profile.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
home=${LCT_HOME:-"$root/tmp"}
sdk="$home/rocm-10.2/lib/python3.12/site-packages"
export PYROCLAST_ROCM="$sdk/_rocm_sdk_devel" PYROCLAST_HIP="$sdk/_rocm_sdk_core/lib/libamdhip64.so.7"
export LD_LIBRARY_PATH="$sdk/_rocm_sdk_core/lib:$sdk/_rocm_sdk_libraries/lib:$sdk/_rocm_sdk_devel/lib:/usr/lib"
export PATH=/usr/bin:$PATH
export LCT_INT8=${1:?Expected off, prefill, decode or both}
command=${2:?Expected a Pyroclast command}
shift 2
binary="$home/experiments/nano-int8/nano"
case "$LCT_INT8" in
    off) binary="$home/pyroclast/pyroclast";;
    decode|prefill|both) ;;
    *) echo 'Expected off, prefill, decode or both' >&2; exit 2;;
esac
exec "$binary" "$command" \
    --model "$home/models/loom-fun%2FNemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf" \
    --draft "$home/models/unsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
    --eyes off --ctx 262144 --slots 1 --park 20 --reserve 2 --bar 0.42 --memory 64 --swaps 24 \
    --alias mistral-nano "$@"
