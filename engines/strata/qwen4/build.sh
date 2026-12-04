#!/usr/bin/env bash
# Rebuild what the qwen4 profiles serve: Strata at upstream PR #7774 (Qwen4-35B-A3B, geometry q4_lite) + patches/
# as a HIP engine and a CPU image reader, the model files it reads (made once from the Hub GGUF), the expert
# profile, and the run configs.  See ../README.md, "Qwen4".
#
# usage: engines/strata/qwen4/build.sh [--force]      (--force replaces outputs that differ)
# env:   LCT_HOME QWEN4_SRC STRATA_DATA HIP_ARCH ROCM_PATH JOBS PYTHON ALLOWED_HOST
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)

UPSTREAM=https://github.com/Niko1221/Strata.git
COMMIT=ac85058cad203cbd5aa2ea726fe2156a162eb0ef # PR #7774's head, branched from main 781d7d55a (v0.2.25)

FORCE=0
for arg in "$@"; do
  case $arg in
    --force) FORCE=1 ;;
    -h | --help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

export LCT_HOME=${LCT_HOME:-$REPO/tmp}
export STRATA_SRC=${QWEN4_SRC:-$LCT_HOME/strata/src-qwen4}
export STRATA_DATA=${STRATA_DATA:-$LCT_HOME/strata/data}
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
HIP_ARCH=${HIP_ARCH:-gfx1100}
JOBS=${JOBS:-$(nproc)}
PYTHON=${PYTHON:-python3}
SHARD1=$LCT_HOME/models/unsloth%2FQwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
DATA=$STRATA_DATA/qwen4
MADE=()

die() { echo "build.sh: $*" >&2; exit 1; }

# Copy SRC to DST.  A DST that differs needs --force.  (The same rule as ../build.sh.)
install_file() {
  local src=$1 dst=$2 mode=$3 tmp
  if [[ -e $dst ]]; then
    if cmp -s "$src" "$dst"; then
      echo "same: $dst"
      return
    fi
    ((FORCE)) || die "$dst exists and differs; --force replaces it"
  fi
  mkdir -p "$(dirname "$dst")"
  tmp=$(mktemp "$dst.XXXXXX")
  install -m "$mode" "$src" "$tmp"
  mv -fT "$tmp" "$dst"
  MADE+=("$dst")
}

# 1. The source: the pinned commit, fetched shallow, + patches/ on branch lct.
git_src() { git -C "$STRATA_SRC" "$@"; }
if [[ ! -d $STRATA_SRC/.git ]]; then
  [[ -e $STRATA_SRC ]] && die "$STRATA_SRC exists and is not a git checkout"
  rm -rf "$STRATA_SRC.part"
  git init -q "$STRATA_SRC.part"
  git -C "$STRATA_SRC.part" fetch -q --depth 1 "$UPSTREAM" "$COMMIT"
  git -C "$STRATA_SRC.part" checkout -q FETCH_HEAD
  mv -T "$STRATA_SRC.part" "$STRATA_SRC"
fi
[[ -z $(git_src status --porcelain --untracked-files=no) ]] || die "$STRATA_SRC has uncommitted changes"
git_src cat-file -e "$COMMIT^{commit}" 2>/dev/null || git_src fetch -q --depth 1 "$UPSTREAM" "$COMMIT"

# The tree the patches give, worked out in a scratch index, so an up-to-date checkout is left untouched.
patches=("$HERE"/patches/*.patch)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
GIT_INDEX_FILE=$scratch/index git_src read-tree "$COMMIT"
for p in "${patches[@]}"; do GIT_INDEX_FILE=$scratch/index git_src apply --cached "$p"; done
TREE=$(GIT_INDEX_FILE=$scratch/index git_src write-tree)
if [[ $(git_src rev-parse -q --verify "lct^{tree}" || true) != "$TREE" ]]; then
  git_src checkout -q -B lct "$COMMIT"
  git_src -c user.name=lct -c user.email=lct@localhost am -q "${patches[@]}"
elif [[ $(git_src symbolic-ref -q --short HEAD || true) != lct ]]; then
  git_src checkout -q lct
fi
[[ $(git_src rev-parse 'HEAD^{tree}') == "$TREE" ]] || die "HEAD's tree is not the patches' tree $TREE"
echo "source: $STRATA_SRC ($COMMIT + patches/, tree ${TREE:0:12})"

# 2. The .venv that terminal/serve/server.py runs in, as upstream's setup makes it, plus ninja and cmake for the build.
T=$STRATA_SRC/terminal
VENV=$T/.venv
REQ_ID=$(cat "$T/requirements.txt" "$T/requirements-build.txt" | sha256sum | cut -c1-16)
if [[ $(cat "$VENV/.lct-requirements" 2>/dev/null || true) != "$REQ_ID" ]]; then
  [[ -x $VENV/bin/python ]] || "$PYTHON" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q -r "$T/requirements.txt" -r "$T/requirements-build.txt"
  echo "$REQ_ID" >"$VENV/.lct-requirements"
fi
# appended, so a system cmake or ninja wins; the venv's fill in what is missing
export PATH="$PATH:$VENV/bin"

# Always configure: changed flags (HIP_ARCH, ROCM_PATH) must reach an existing build dir.
configure() { cmake -G Ninja -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release "${@:3}"; }

# 3. The HIP engine for Qwen4's geometry (q4_lite: 40 layers, 256 experts, hidden 2048).
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr HIP_PATH=$ROCM_PATH
configure "$STRATA_SRC/engine" "$STRATA_SRC/build-lct-hip" \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH --rocm-device-lib-path=$ROCM_PATH/amdgcn/bitcode"
cmake --build "$STRATA_SRC/build-lct-hip" --target strata -j "$JOBS"

# 4. The image reader on the CPU (its own vision tower; the configs set "gpu": false).
configure "$T/tools/vision" "$STRATA_SRC/build-lct-vision" -DSTRATA_PORTABLE=OFF
cmake --build "$STRATA_SRC/build-lct-vision" --target strata-vision -j "$JOBS"

# 5. Install, named by the commit so other builds stay beside it; the expert profile is kept in git.
ENGINES=$STRATA_DATA/engines
export ENGINE=$ENGINES/strata-qwen4-$HIP_ARCH-${COMMIT:0:12}
export VISION=$ENGINES/strata-vision-qwen4-${COMMIT:0:12}
install_file "$STRATA_SRC/build-lct-hip/strata" "$ENGINE" 755
install_file "$STRATA_SRC/build-lct-vision/bin/strata-vision" "$VISION" 755
install_file "$HERE/expert-profile-q6kxl.bin" "$DATA/expert-profile-q6kxl.bin" 644

# 6. The model files, made once from the Hub file with upstream's tools.  Each goes to NAME.part first, so a cut
# run never leaves a half-made NAME.
[[ -f $SHARD1 ]] || die "missing $SHARD1; get it with: lct pull unsloth/Qwen4-35B-A3B-GGUF --file UD-Q6_K_XL/${SHARD1##*/}"
make_once() {
  local out=$1 tool=$2
  if [[ -e $out ]]; then
    echo "have: $out"
    return
  fi
  rm -rf "$out.part"
  "$VENV/bin/python" -I "$T/tools/$tool" "${@:3}" --out "$out.part"
  mv -T "$out.part" "$out"
  MADE+=("$out")
}
TRUNK=$DATA/qwen4-35b-a3b-q6kxl-trunk40.gguf
make_once "$TRUNK" qwen4_split_gguf.py --gguf "$SHARD1"
make_once "$DATA/pack-q6kxl" iq_pack.py --gguf "$TRUNK" --compat-bf16
make_once "$DATA/mtp-rt" mtp_qwen4_rt.py --gguf "$SHARD1"

# 7. The run configs.
render_args=()
((FORCE)) && render_args+=(--force)
"$PYTHON" -I "$HERE/../render.py" "${render_args[@]}" "$HERE"

echo "made:"
printf '  %s\n' "${MADE[@]:-nothing new}"
