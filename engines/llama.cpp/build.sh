#!/usr/bin/env bash
# Recreate one of the named llama.cpp builds the profiles use, at the path they use. See README.md.
# Usage: engines/llama.cpp/build.sh NAME [--force]     NAME: b12415-vk | b12974-vk | b13467-vk | rdna-r563 | h2o | hip
# Env: LCT_HOME (default <repo>/tmp), HIP_ARCH (default gfx1100), ROCM_PATH (default /opt/rocm), JOBS (default 8).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LCT_HOME=${LCT_HOME:-$(cd "$here/../.." && pwd)/tmp}
HIP_ARCH=${HIP_ARCH:-gfx1100}
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
JOBS=${JOBS:-8}

die() { echo "build.sh: $*" >&2; exit 1; }

name=${1:-}
force=0
case ${2:-} in
  "") ;;
  --force) force=1 ;;
  *) die "unknown argument: $2" ;;
esac

# Prebuilt Vulkan release: unpack, check the checksum GitHub publishes for the asset.
vulkan_release() {
  local build=$1 commit=$2 sha256=$3 out=$4
  local asset=llama-b$build-bin-ubuntu-vulkan-x64.tar.gz
  if [[ -e $out ]]; then
    if "$out/llama-server" --version 2>&1 | grep -q "build $build, commit $commit"; then
      echo "$out is up to date"
      return
    fi
    ((force)) || die "$out is not release b$build; rerun with --force to replace it"
  fi
  local tmp=$out.partial
  rm -rf "$tmp"
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp"
  curl -fsSL --retry 3 -o "$tmp/$asset" "https://github.com/ggml-org/llama.cpp/releases/download/b$build/$asset"
  echo "$sha256  $tmp/$asset" | sha256sum -c --quiet
  tar -xzf "$tmp/$asset" -C "$tmp" --strip-components=1
  rm "$tmp/$asset"
  "$tmp/llama-server" --version 2>&1 | grep -q "build $build, commit $commit" || die "$asset is not commit $commit"
  rm -rf "$out"
  mv "$tmp" "$out"
  trap - EXIT
  echo "built $out"
}

# Extract the gfx1100 runtime from the official RDNA container's two application layers.
# This avoids downloading its multi-architecture ROCm base image.
rdna_release() {
  local out=$LCT_HOME/llama.cpp-rdna-r563
  local cache=$out.layers tmp=$out.partial
  local repo=stew675/llama-cpp-rdna-boosts
  local hip_layer=9a238025699a6fcd7b1a3c81ec9b8a88a4e9670db3a5285772cd9537a874cf58
  local server_layer=a92151274f5a8dd35c98e2288805aa33507f3fbb02bbcc842d848ab93bd00c53
  local pin="$hip_layer $server_layer" digest token archive
  if [[ -e $out ]]; then
    if [[ -x $out/llama-server && -f $out/libggml-hip-gfx1100.so && $(cat "$out/.layers" 2>/dev/null || true) == "$pin" ]]; then
      echo "$out is up to date"
      return
    fi
    ((force)) || die "$out is not the pinned RDNA release; rerun with --force to replace it"
  fi
  rm -rf "$tmp"
  mkdir -p "$cache" "$tmp"
  trap 'rm -rf "$tmp"' EXIT
  for digest in "$hip_layer" "$server_layer"; do
    archive=$cache/$digest.tar.gz
    if [[ ! -f $archive ]]; then
      token=$(curl -fsSL "https://ghcr.io/token?service=ghcr.io&scope=repository:$repo:pull" | python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])')
      printf 'header = "Authorization: Bearer %s"\n' "$token" | curl -fsSL --retry 3 --config - -o "$archive.partial" "https://ghcr.io/v2/$repo/blobs/sha256:$digest"
      echo "$digest  $archive.partial" | sha256sum -c --quiet
      mv "$archive.partial" "$archive"
    fi
    echo "$digest  $archive" | sha256sum -c --quiet
  done
  tar -xzf "$cache/$hip_layer.tar.gz" -C "$tmp" --strip-components=1 app/libggml-hip-gfx1100.so app/libggml-hip-arch.so
  tar -xzf "$cache/$server_layer.tar.gz" -C "$tmp" --strip-components=1 --wildcards 'app/lib*.so*' app/llama-server app/llama-cli app/llama-bench
  echo "$pin" > "$tmp/.layers"
  rm -rf "$out"
  mv "$tmp" "$out"
  trap - EXIT
  echo "built $out"
}

# HIP build of SRC at COMMIT into SRC/build-hip. SRC may be lct's managed checkout (lct setup builds into
# SRC/build), so only build-hip is ours; the checkout moves to COMMIT only with --force. UI pins the prebuilt web UI
# version: a shallow fetch makes llama.cpp ask for UI "b1", which does not exist, and "latest" no longer fits old code.
hip_build() {
  local url=$1 commit=$2 src=$3 ui=${4:-}
  local out=$src/build-hip
  if [[ -x $out/bin/llama-server ]]; then
    local have
    have=$(sed -n 's/.*LLAMA_COMMIT = "\([0-9a-f]*\)".*/\1/p' "$out/common/build-info.cpp" 2>/dev/null || true)
    if [[ -n $have && $commit == "$have"* ]]; then
      echo "$out/bin/llama-server is up to date"
      return
    fi
    ((force)) || die "$out was built from ${have:-an unknown commit}, not $commit; rerun with --force to rebuild"
  fi
  if [[ ! -d $src/.git ]]; then
    [[ -e $src ]] && die "$src exists but is not a git checkout"
    git init -q "$src"
    git -C "$src" remote add origin "$url"
  fi
  if [[ $(git -C "$src" rev-parse HEAD 2>/dev/null) != "$commit" ]]; then
    # An existing checkout at another commit is someone else's tree; never move it silently.
    if git -C "$src" rev-parse -q --verify HEAD >/dev/null; then
      ((force)) || die "$src is at $(git -C "$src" rev-parse --short HEAD), not $commit; rerun with --force to check it out"
    fi
    git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$src" fetch -q --depth 1 "$url" "$commit"
    git -C "$src" -c advice.detachedHead=false checkout -q "$commit"
  fi
  local ui_env=()
  [[ -n $ui ]] && ui_env=(HF_UI_VERSION="$ui")
  # GGML_HIP and GPU_TARGETS are the profiles' builds' flags (their CMakeCache.txt). --rocm-path: CMake 4.5 cannot
  # identify ROCm's clang without it.
  configure() {
    env "${ui_env[@]}" cmake -S "$src" -B "$1" -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS="$HIP_ARCH" \
      -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
      -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH"
  }
  if [[ -n ${CONFIGURE_ONLY:-} ]]; then
    configure "$out.check" && rm -rf "$out.check"
    echo "configured $src at $commit"
    return
  fi
  # The binary's RUNPATH names its build dir, so build in place, with the working build set aside until the new
  # one is done: a failed rebuild must not leave a profile without its binary.
  rm -rf "$out.previous"
  [[ -e $out ]] && mv "$out" "$out.previous"
  if configure "$out" && cmake --build "$out" --target llama-server -j "$JOBS"; then
    rm -rf "$out.previous"
    echo "built $out/bin/llama-server"
  else
    rm -rf "$out"
    [[ -e $out.previous ]] && mv "$out.previous" "$out"
    die "the build failed; $out holds the previous build again"
  fi
}

case $name in
  b12415-vk)
    vulkan_release 12415 4e5116f47 be4413d83d54e062009f162c2a40056175ab291f67e1963402277215b86a0749 \
      "$LCT_HOME/llama.cpp-b12415-vk" ;;
  b12974-vk)
    vulkan_release 12974 72a780e6a 515f81dbd6ab171bb9b48fe6d7b00d6e18298514be3d28d826bfc62c5083e261 \
      "$LCT_HOME/llama.cpp-b12974-vk" ;;
  b13467-vk)
    vulkan_release 13467 ef5421c58 edeedee5e539846d621f11b57e1c7812a7efabea979d695b65f2174ff43a8c5d \
      "$LCT_HOME/llama.cpp-b13467-vk" ;;
  rdna-r563)
    rdna_release ;;
  h2o)
    hip_build https://github.com/pseudotensor/llama.cpp 6245df86208e383bd12ffeee374c52b0c0f94a3a \
      "$LCT_HOME/llama.cpp-h2o" b11713 ;;
  hip)
    hip_build https://github.com/ggml-org/llama.cpp.git 17197474510622a3b4ea7d0909d70b606f542b96 \
      "$LCT_HOME/llama.cpp" ;;
  -h | --help) sed -n '2,4p' "$0" ;;
  *) die "usage: build.sh b12415-vk|b12974-vk|b13467-vk|rdna-r563|h2o|hip [--force]" ;;
esac
