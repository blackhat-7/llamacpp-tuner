#!/usr/bin/env bash
# Build the published Valinor checkout for the Nano trial.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LCT_HOME=${LCT_HOME:-$(cd "$here/../../.." && pwd)/tmp}
revision=67541f749068469c1735872298947f6ac319a379
out="$LCT_HOME/llama.cpp-valinor-${revision:0:7}"
if [[ -x "$out/llama-server" && -f "$out/source-revision.txt" && $(cat "$out/source-revision.txt") == "$revision" ]]; then
    echo "$out is up to date"
    exit 0
fi
src="$LCT_HOME/scratch/nemochonk/valinor"
build="$LCT_HOME/scratch/nemochonk/build"
if [[ ! -d "$src/.git" ]]; then
    mkdir -p "$(dirname "$src")"
    git init "$src"
    git -C "$src" fetch --depth 1 https://github.com/chaples55/valinor-llm.git "$revision"
    git -C "$src" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]] || ! git -C "$src" diff --quiet HEAD; then
    echo "Expected the unmodified Valinor revision $revision at $src" >&2
    exit 1
fi
sdk_root="$LCT_HOME/rocm-10.2"
if [[ ! -d "$sdk_root/lib/python3.12/site-packages/_rocm_sdk_devel" ]]; then
    uv venv --python 3.12 "$sdk_root"
    uv pip install --python "$sdk_root/bin/python" --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1100]==10.2.0'
fi
sdk="$sdk_root/lib/python3.12/site-packages"
devel="$sdk/_rocm_sdk_devel"
export ROCM_PATH="$devel"
export LD_LIBRARY_PATH="$sdk/_rocm_sdk_core/lib:$sdk/_rocm_sdk_libraries/lib:$devel/lib:/usr/lib"
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 \
    -DAMDGPU_TARGETS=gfx1100 -DCMAKE_HIP_COMPILER="$devel/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$devel" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$devel --rocm-device-lib-path=$devel/lib/llvm/amdgcn/bitcode" \
    -DCMAKE_PREFIX_PATH="$devel" -DGGML_HIP_RCCL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build" -j "${JOBS:-8}" --target llama-server llama-quantize
mkdir -p "$out"
cp -a "$build/bin/." "$out/"
printf '%s\n' "$revision" >"$out/source-revision.txt"
