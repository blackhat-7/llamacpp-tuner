#!/usr/bin/env bash
# Rebuild the pinned Glimmer Turbo port for the RX 7900 XTX.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LCT_HOME=${LCT_HOME:-$(cd "$here/../../.." && pwd)/tmp}
mode=${1:-rdna3}
out="$LCT_HOME/llama.cpp-glimmer-turbo-rdna3"
backend_flags=(-DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF)
gates=(u4-gate draft-gate lattice-gate)
cpp_gates=()
patches=(rdna3-port.patch)
case "$mode" in
  rdna3) ;;
  prefill|next)
    out="$LCT_HOME/llama.cpp-glimmer-turbo-prefill"
    patches+=(prefill.patch)
    gates+=(prefill-u4-gate prefill-attention-gate)
    if [[ "$mode" == next ]]; then
      out="$LCT_HOME/llama.cpp-glimmer-turbo-next"
      patches+=(next.patch prompt-lookup.patch cold-prefill.patch cached-prefill.patch unpack.patch)
      gates+=(narrow-gate wide-fused-gate compact-attention-gate)
      cpp_gates+=(ffn-split-gate attention-balance)
    fi
    nvcc=${NVCC:-$(command -v nvcc || true)}
    if [[ -z "$nvcc" ]]; then nvcc="$HOME/cuda-13.4/opt/cuda/bin/nvcc"; fi
    [[ -x "$nvcc" ]] || { echo "Set NVCC to the CUDA toolkit compiler" >&2; exit 1; }
    cuda_root=$(dirname "$(dirname "$nvcc")")
    backend_flags=(-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF
      -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_AVX_VNNI=ON
      -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON
      "-DCUDAToolkit_ROOT=$cuda_root" "-DCMAKE_CUDA_COMPILER=$nvcc" -DCMAKE_CUDA_ARCHITECTURES=89-real
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_FLAGS=--allow-unsupported-compiler
      -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++)
    ;;
  *) echo "Usage: $0 [rdna3|prefill|next]" >&2; exit 2 ;;
esac
cache="$LCT_HOME/glimmer-turbo-cache"
sdk_root="$LCT_HOME/rocm-10.2"
revision=e922afc6eaafefa3aafe1ef5a806643171b46841
turbo_revision=3e5dfe8808c09177b22c5d15e392531f2af3c576
fingerprint=$(cd "$here" && sha256sum -- build.sh "${patches[@]}" "${gates[@]/%/.cu}" "${cpp_gates[@]/%/.cpp}" | sha256sum | cut -d' ' -f1)
if [[ -x "$out/llama-server" && -f "$out/build.sha256" && $(cat "$out/build.sha256") == "$fingerprint" ]]; then
  echo "$out is up to date"
  exit 0
fi
if [[ ! -d "$sdk_root/lib/python3.12/site-packages/_rocm_sdk_devel" ]]; then
  uv venv --python 3.12 "$sdk_root"
  uv pip install --python "$sdk_root/bin/python" --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1100]==10.2.0'
fi
# Trial directories link to the same SDK. A different compiler path resets CMake's cache.
sdk_root=$(realpath "$sdk_root")
sdk="$sdk_root/lib/python3.12/site-packages"
devel="$sdk/_rocm_sdk_devel"
export ROCM_PATH="$devel"
export LD_LIBRARY_PATH="$sdk/_rocm_sdk_core/lib:$sdk/_rocm_sdk_libraries/lib:$devel/lib:/usr/lib"
if [[ "$mode" != rdna3 ]]; then
  export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$cuda_root/lib64"
  export PATH="$cuda_root/bin:$PATH"
fi
mkdir -p "$cache"
fetch() {
  local url=$1 file=$2 digest=$3
  if [[ ! -f "$file" ]]; then
    curl -fsSL --retry 3 "$url" -o "$file.partial"
    echo "$digest  $file.partial" | sha256sum -c --quiet
    mv "$file.partial" "$file"
  fi
  echo "$digest  $file" | sha256sum -c --quiet
}
archive="$cache/llama-$revision.tar.gz"
upstream_patch="$cache/glimmer-turbo-$turbo_revision.patch"
fetch "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$revision" "$archive" f49fc1fd6fb450aa0e2bb1cfdf26530606913c2cd7f6228a3816d499f228ea89
fetch "https://raw.githubusercontent.com/NevermindNilas/glimmer-turbo/$turbo_revision/patches/glimmer-turbo.patch" "$upstream_patch" 8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43
work=$(mktemp -d "$LCT_HOME/glimmer-turbo-build.XXXXXXXX")
cleanup() {
  if [[ ! -e "$out" && -e "$work/previous" ]]; then mv "$work/previous" "$out"; fi
  rm -rf "$work"
}
trap cleanup EXIT
src="$work/src"
mkdir "$src" "$work/output"
tar -xzf "$archive" --strip-components=1 -C "$src"
patch -s -d "$src" -p1 < "$upstream_patch"
for file in "${patches[@]}"; do patch -s -d "$src" -p1 < "$here/$file"; done
if [[ "$mode" == next ]]; then
  chat_revision=bbd3cb71ed5842cb94242ef56797172435349c9f
  chat_patch="$cache/glimmer-chat-cache-$chat_revision.patch"
  fetch "https://raw.githubusercontent.com/NevermindNilas/glimmer-turbo/$chat_revision/patches/glimmer-chat-cache.patch" "$chat_patch" 6a8cbc4b9a7277228d928d53e1d5c7e0329c25afb8fe321efdb5ba34c2256730
  patch -s -d "$src" -p1 < "$chat_patch"
fi
build="$work/build"
if [[ -n ${MUSE_BUILD_REUSE:-} ]]; then
  build=$(realpath "$MUSE_BUILD_REUSE")
  existing_src=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$build/CMakeCache.txt")
  # Reuse compiled objects only from the exact pinned, patched source tree.
  diff -qr "$src" "$existing_src"
  src="$existing_src"
fi
cmake -S "$src" -B "$build" -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DCMAKE_HIP_COMPILER="$devel/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$devel" -DCMAKE_HIP_FLAGS="--rocm-path=$devel --rocm-device-lib-path=$devel/lib/llvm/amdgcn/bitcode" \
  -DCMAKE_PREFIX_PATH="$devel" -DGGML_HIP_RCCL=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  '-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0' -DGGML_CUDA_GRAPHS=ON "${backend_flags[@]}" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build" -j "${JOBS:-12}" --target llama-server llama-bench test-tree test-tree-sampling test-tree-real test-smallops
cp -a "$build/bin/." "$work/output/"
ggml="$src/ggml"
cuda="$ggml/src/ggml-cuda"
flags=(--rocm-path="$devel" --rocm-device-lib-path="$devel/lib/llvm/amdgcn/bitcode" --offload-arch=gfx1100 -O2 -DNDEBUG -std=gnu++17 -fPIC -Wno-pass-failed -mcmodel=large -ftls-model=initial-exec)
definitions=(-DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_BACKEND_DL '-DGGML_CUDA_DEVICE_ARCHES="gfx1100"' -DGGML_HIP_GRAPHS -DGGML_HIP_NO_VMM -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -DGGML_USE_HIP -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1)
for gate in "${gates[@]}"; do
  "$devel/llvm/bin/clang++" "${flags[@]}" "${definitions[@]}" -I"$ggml/include" -I"$ggml/src" -I"$cuda" -I"$src/src" \
    -include "$cuda/device-pass.h" -ffunction-sections -fdata-sections -x hip "$here/$gate.cu" -Wl,--gc-sections \
    -L"$devel/lib" -Wl,-rpath,"$sdk/_rocm_sdk_core/lib" -Wl,-rpath,"$sdk/_rocm_sdk_libraries/lib" \
    -Wl,-rpath-link,"$sdk/_rocm_sdk_libraries/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_core/lib" -o "$work/output/$gate"
done
if [[ "$mode" == next ]]; then
  for gate in "${cpp_gates[@]}"; do
    /usr/bin/g++ -std=c++17 -O2 -I"$ggml/include" -I"$src/src" "$here/$gate.cpp" \
      -L"$build/bin" -Wl,-rpath,'$ORIGIN' -lggml -lggml-base -pthread -o "$work/output/$gate"
  done
  "$nvcc" --allow-unsupported-compiler -ccbin /usr/bin/g++ -O3 -DNDEBUG -std=c++17 -arch=sm_89 \
    -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_BACKEND_DL '-DGGML_CUDA_DEVICE_ARCHES="89"' \
    -DGGML_SHARED -DGGML_USE_CUDA -D_GNU_SOURCE -I"$ggml/include" -I"$ggml/src" -I"$cuda" -I"$src/src" \
    -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections "$here/compact-attention-gate.cu" \
    -o "$work/output/compact-attention-cuda-gate"
fi
printf '%s\n' "$fingerprint" > "$work/output/build.sha256"
if [[ -e "$out" ]]; then mv "$out" "$work/previous"; fi
mv "$work/output" "$out"
echo "built $out"
