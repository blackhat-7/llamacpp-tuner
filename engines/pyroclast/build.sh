#!/usr/bin/env bash
# Build Pyroclast for the RX 7900 XTX.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LCT_HOME=${LCT_HOME:-$(cd "$here/../.." && pwd)/tmp}
revision=dc4991cfbc6f645064bba275b630e04661b15362
src="$LCT_HOME/pyroclast/src-$revision"
out="$LCT_HOME/pyroclast"
if [[ ! -d "$src/.git" ]]; then
    mkdir -p "$out"
    git init "$src"
    git -C "$src" fetch --depth 1 https://github.com/AlienTekOrigin/Pyroclast.git "$revision"
    git -C "$src" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected Pyroclast $revision at $src" >&2
    exit 1
fi
apply_patch_once() {
    local patch="$here/$1.patch"
    shift
    if git -C "$src" diff --quiet HEAD -- "$@"; then
        git -C "$src" apply "$patch"
    elif ! cmp -s <(git -C "$src" diff HEAD -- "$@" | sed 's/^ $//') "$patch"; then
        echo "Unexpected local Pyroclast changes at $src" >&2
        exit 1
    fi
}
apply_patch_once server src/main.rs src/prompt.rs src/server.rs
apply_patch_once nano kernels src/engine.rs src/nemochonk
sdk_root="$LCT_HOME/rocm-10.2"
if [[ ! -d "$sdk_root/lib/python3.12/site-packages/_rocm_sdk_devel" ]]; then
    uv venv --python 3.12 "$sdk_root"
    uv pip install --python "$sdk_root/bin/python" --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1100]==10.2.0'
fi
sdk="$sdk_root/lib/python3.12/site-packages"
export PYROCLAST_ROCM="$sdk/_rocm_sdk_devel" PYROCLAST_CHIPS=gfx1100
export LD_LIBRARY_PATH="$sdk/_rocm_sdk_core/lib:$sdk/_rocm_sdk_libraries/lib:$sdk/_rocm_sdk_devel/lib:/usr/lib"
export CARGO_HOME="$out/cargo"
# The installed 1.99.1 compiler builds this revision; upstream pins 1.100.0.
cd "$src"
if [[ ${1:-} == --force ]]; then
    cargo +1.99.1 clean
fi
cargo +1.99.1 build --release --locked
install -m 755 target/release/pyroclast "$out/pyroclast"
cp LICENSE "$out/LICENSE"
printf '%s\n' "$revision" > "$out/source-revision.txt"
