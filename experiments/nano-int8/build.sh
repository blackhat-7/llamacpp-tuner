#!/usr/bin/env bash
# Build an isolated experiment from the same upstream commit and production patches.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
home=${LCT_HOME:-"$root/tmp"}
out="$home/experiments/nano-int8"
base="$home/pyroclast/src-ffb1d4a937e7e0537803e3d708c643973bdd7668"
mkdir -p "$out"
src=$(mktemp -d "$out/build.XXXXXXXX")
git clone -q --no-hardlinks "$base" "$src"
cd "$src"
git apply "$root/engines/pyroclast/server.patch" "$root/engines/pyroclast/nano.patch"
git apply "$here/int8.patch"
cp "$here/int8.h" kernels/
sdk="$home/rocm-10.2/lib/python3.12/site-packages"
export PYROCLAST_ROCM="$sdk/_rocm_sdk_devel" PYROCLAST_CHIPS=gfx1100
export LD_LIBRARY_PATH="$sdk/_rocm_sdk_core/lib:$sdk/_rocm_sdk_libraries/lib:$sdk/_rocm_sdk_devel/lib:/usr/lib"
export CARGO_HOME="$home/pyroclast/cargo"
cargo +1.99.1 build --release --locked
install -m 755 target/release/pyroclast "$out/nano"
cp LICENSE "$out/LICENSE"
