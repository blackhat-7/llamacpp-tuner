#!/usr/bin/env bash
# Rebuild what the qwen4 profiles serve: Strata v0.2.26 (Qwen4-35B-A3B, geometry q4_lite) + patches/
# as a HIP engine, the CUDA expert-helper plugin (the 4070) and a CPU image reader, the model files it reads (made
# once from the Hub GGUF), the expert profile, and the run configs.  See ../README.md, "Qwen4".
#
# usage: engines/strata/qwen4/build.sh [--force]      (--force replaces outputs that differ)
# env:   LCT_HOME QWEN4_SRC STRATA_DATA HIP_ARCH CUDA_ARCH NVCC CUDAHOSTCXX CUDAHOSTCC ROCM_PATH JOBS PYTHON ALLOWED_HOST
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)

UPSTREAM=https://github.com/Niko1221/Strata.git
COMMIT=119f81f2eff98c9a4516fe563c90cb51ff9fd9f3 # tag v0.2.26: PR #7774 merged, with the gfx11 rdna_gr fix

FORCE=0
for arg in "$@"; do
  case $arg in
    --force) FORCE=1 ;;
    -h | --help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

export LCT_HOME=${LCT_HOME:-$REPO/tmp}
export STRATA_SRC=${QWEN4_SRC:-$LCT_HOME/strata/src-qwen4}
export STRATA_DATA=${STRATA_DATA:-$LCT_HOME/strata/data}
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
HIP_ARCH=${HIP_ARCH:-gfx1100}
CUDA_ARCH=${CUDA_ARCH:-89-real}
# the CUDA build needs the system compilers: a Nix gcc's loader cannot find libcuda.so.1
CUDAHOSTCXX=${CUDAHOSTCXX:-/usr/bin/g++}
CUDAHOSTCC=${CUDAHOSTCC:-/usr/bin/gcc}
NVCC=${NVCC:-$(command -v nvcc || true)}
JOBS=${JOBS:-$(nproc)}
PYTHON=${PYTHON:-python3}
SHARD1=$LCT_HOME/models/unsloth%2FQwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
# SC117's abliteration of that same file (78 tensors in layers 8-33 edited, the rest byte-identical; its shard 2 is
# Unsloth's), for the qwen4-abl profile.  The draft layer and n-gram table are untouched, so it reuses ours.
SHARD1_ABL=$LCT_HOME/models/SC117%2FQwen4-35B-A3B-abliterated-UD-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf
# ukisai's Swift post-train of Qwen4 in the same Unsloth recipe (its shard 2, the n-gram table, is Unsloth's byte for
# byte), for the qwen4-swift-abl profile: swift_abl_graft.py writes LiberShift's 120 edited tensors into it.
SHARD1_SWIFT=$LCT_HOME/models/ukisai%2FSwift-Qwen4-35B-A3B-GGUF/Q6_K_XL/Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf
# Qwen's 2026-12-07 draft layer (the main weights did not change), as Unsloth's standalone Q8_0 file
MTP7=$LCT_HOME/models/unsloth%2FQwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
DATA=$STRATA_DATA/qwen4
MADE=()

die() { echo "build.sh: $*" >&2; exit 1; }
[[ -n $NVCC ]] || die "nvcc not found: set NVCC (here ~/cuda-13.4/opt/cuda/bin/nvcc)"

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
# Outputs are named by the patched tree and the two launch-path sources (steps 3, 5b): a change to any gives new names.
ID=$( (echo "$TREE"; cat "$HERE/selfacq.cpp" "$HERE/kmirror.cpp") | sha256sum | cut -c1-12)
echo "source: $STRATA_SRC ($COMMIT + patches/, tree ${TREE:0:12}, outputs $ID)"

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

# 3. The HIP engine for Qwen4's geometry (q4_lite: 40 layers, 256 experts, hidden 2048), compiled with the selfacq
# pass (selfacq.cpp): every kernel invalidates its own caches, so kmirror (step 6) may drop the command processor's
# acquire before it.  A pass plugin must match the compiler's LLVM, so ROCm's clang builds it.  Named by its source's
# hash: a changed pass changes the HIP flags, and that rebuilds the engine.
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr HIP_PATH=$ROCM_PATH
SELFACQ=$STRATA_SRC/build-lct-selfacq/libselfacq-$(sha256sum "$HERE/selfacq.cpp" | cut -c1-12).so
if [[ ! -e $SELFACQ ]]; then
  mkdir -p "${SELFACQ%/*}"
  "$ROCM_PATH/llvm/bin/clang++" -O2 -std=c++17 -fPIC -shared -fno-rtti -I"$ROCM_PATH/llvm/include" \
    -o "$SELFACQ.part" "$HERE/selfacq.cpp"
  mv -T "$SELFACQ.part" "$SELFACQ"
fi
configure "$STRATA_SRC/engine" "$STRATA_SRC/build-lct-hip" \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH --rocm-device-lib-path=$ROCM_PATH/amdgcn/bitcode -fpass-plugin=$SELFACQ"
cmake --build "$STRATA_SRC/build-lct-hip" --target strata -j "$JOBS"

# 4. The image reader on the CPU (its own vision tower; the configs set "gpu": false).
configure "$T/tools/vision" "$STRATA_SRC/build-lct-vision" -DSTRATA_PORTABLE=OFF
cmake --build "$STRATA_SRC/build-lct-vision" --target strata-vision -j "$JOBS"

# 5. The NVIDIA helper plugin (STRATA_NV_HELPER): the 4070 holds the experts the XTX has no room for.  Its geometry
# and window size (16) must match the HIP engine's, or the engine refuses it.  A shared library: the static kernel
# libraries it links must be PIC too.
configure "$STRATA_SRC/engine" "$STRATA_SRC/build-lct-cuda" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_Q6K_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCUDAToolkit_ROOT="$(dirname "$(dirname "$NVCC")")" -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" -DCMAKE_CXX_COMPILER="$CUDAHOSTCXX" -DCMAKE_C_COMPILER="$CUDAHOSTCC"
cmake --build "$STRATA_SRC/build-lct-cuda" --target strata_nvhelper -j "$JOBS"

# 5b. kmirror (HSA_TOOLS_LIB, kmirror.cpp): kernels read their arguments from VRAM (HIP's own graph kernargs with a
# large BAR, else VRAM copies of host ones), and selfacq kernels skip the acquire.  Built against the installed ROCr's
# headers.
mkdir -p "$STRATA_SRC/build-lct-kmirror"
"$ROCM_PATH/llvm/bin/clang++" -O2 -std=c++17 -fPIC -shared -DAMD_INTERNAL_BUILD -I"$ROCM_PATH/include" \
  -I"$ROCM_PATH/include/hsa" -o "$STRATA_SRC/build-lct-kmirror/libkmirror.so" "$HERE/kmirror.cpp"

# 6. Install, named by $ID so older builds stay beside new ones; the expert profile is kept in git.
ENGINES=$STRATA_DATA/engines
export ENGINE=$ENGINES/strata-qwen4-$HIP_ARCH-$ID
export VISION=$ENGINES/strata-vision-qwen4-$ID
export NVHELPER=$ENGINES/libstrata_nvhelper-qwen4-$ID.so
export KMIRROR=$ENGINES/libkmirror-qwen4-$ID.so
install_file "$STRATA_SRC/build-lct-hip/strata" "$ENGINE" 755
install_file "$STRATA_SRC/build-lct-vision/bin/strata-vision" "$VISION" 755
install_file "$STRATA_SRC/build-lct-cuda/libstrata_nvhelper.so" "$NVHELPER" 755
install_file "$STRATA_SRC/build-lct-kmirror/libkmirror.so" "$KMIRROR" 755
install_file "$HERE/expert-profile-q6kxl.bin" "$DATA/expert-profile-q6kxl.bin" 644
install_file "$HERE/gfx1100-hipblaslt-100202.txt" "$DATA/gfx1100-hipblaslt-100202.txt" 644

# 7. The model files, made once from the Hub file with upstream's tools.  Each goes to NAME.part first, so a cut
# run never leaves a half-made NAME.
[[ -f $SHARD1 ]] || die "missing $SHARD1; get it with: lct pull unsloth/Qwen4-35B-A3B-GGUF --file UD-Q6_K_XL/${SHARD1##*/}"
[[ -f $SHARD1_ABL ]] || die "missing $SHARD1_ABL; get it with: lct pull SC117/Qwen4-35B-A3B-abliterated-UD-GGUF --file UD-Q6_K_XL/${SHARD1_ABL##*/}"
[[ -f $MTP7 ]] || die "missing $MTP7; get it with: lct pull unsloth/Qwen4-35B-A3B-GGUF --file MTP/${MTP7##*/}"
[[ -f $SHARD1_SWIFT ]] || die "missing $SHARD1_SWIFT; get it with: lct pull ukisai/Swift-Qwen4-35B-A3B-GGUF --file Q6_K_XL/${SHARD1_SWIFT##*/}"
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
TRUNK_ABL=$DATA/qwen4-35b-a3b-abl-q6kxl-trunk40.gguf
make_once "$TRUNK_ABL" qwen4_split_gguf.py --gguf "$SHARD1_ABL"
make_once "$DATA/pack-abl-q6kxl" iq_pack.py --gguf "$TRUNK_ABL" --compat-bf16
SWIFT_ABL=$DATA/Swift-Qwen4-35B-A3B-LiberShift-UD-Q6_K_XL-00001-of-00002.gguf
if [[ ! -e $SWIFT_ABL ]]; then
  "$PYTHON" -I "$HERE/swift_abl_graft.py" --base "$SHARD1_SWIFT" --out "$SWIFT_ABL.new"
  echo "6055574ac6ab2419421b0d0fc195db1109fa9e88b9e57dbe20fbacc5bb8c5791  $SWIFT_ABL.new" | sha256sum -c --quiet ||
    die "$SWIFT_ABL.new is not the adopted file"
  mv -T "$SWIFT_ABL.new" "$SWIFT_ABL"
  MADE+=("$SWIFT_ABL")
fi
TRUNK_SWIFT=$DATA/swift-qwen4-abl-q6kxl-trunk40.gguf
make_once "$TRUNK_SWIFT" qwen4_split_gguf.py --gguf "$SWIFT_ABL"
make_once "$DATA/pack-swift-abl-q6kxl" iq_pack.py --gguf "$TRUNK_SWIFT" --compat-bf16
make_once "$DATA/mtp-lean" mtp_qwen4_rt.py --gguf "$SHARD1"
make_once "$DATA/mtp-lean-dec7" mtp_qwen4_rt.py --gguf "$MTP7"

# 8. The run configs.
render_args=()
((FORCE)) && render_args+=(--force)
"$PYTHON" -I "$HERE/../render.py" "${render_args[@]}" "$HERE"

echo "made:"
printf '  %s\n' "${MADE[@]:-nothing new}"
