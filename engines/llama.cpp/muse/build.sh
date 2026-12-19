#!/usr/bin/env bash
# Build the pinned Muse F16 attention, QAD verification and DFlash2 proposal shims.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LCT_HOME=${LCT_HOME:-$(cd "$here/../../.." && pwd)/tmp}
export LCT_HOME
revision=41ee005490c786589970d3332a9ab03a30db5aa7
archive_sha=01df7cf6e34b468a5cdac6cda3167ddbee34913ceeb61d278c1492a308561330
runtime="$LCT_HOME/llama.cpp-rdna-r563"
sdk_root="$LCT_HOME/rocm-10.2"
out="$LCT_HOME/muse-r563-shims"
"$here/../build.sh" rdna-r563
if [[ ! -d "$sdk_root/lib/python3.12/site-packages/_rocm_sdk_devel" ]]; then
  uv venv --python 3.12 "$sdk_root"
  uv pip install --python "$sdk_root/bin/python" --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1100]==10.2.0'
fi
sdk="$sdk_root/lib/python3.12/site-packages"
devel="$sdk/_rocm_sdk_devel"
export LD_LIBRARY_PATH="$runtime:$sdk/_rocm_sdk_core/lib:$sdk/_rocm_sdk_libraries/lib:$devel/lib:/usr/lib"
archive="$LCT_HOME/rdna-r563-source.tar.gz"
if [[ ! -f "$archive" ]]; then
  curl -fsSL --retry 3 -o "$archive.partial" "https://codeload.github.com/stew675/llama-cpp-rdna-boosts/tar.gz/$revision"
  echo "$archive_sha  $archive.partial" | sha256sum -c --quiet
  mv "$archive.partial" "$archive"
fi
echo "$archive_sha  $archive" | sha256sum -c --quiet
fingerprint=$(cd "$here" && sha256sum -- *.cpp *.cu *.patch build.sh | sha256sum | cut -d' ' -f1)
if [[ -f "$out/build.sha256" && $(cat "$out/build.sha256") == "$fingerprint" ]]; then
  echo "$out is up to date"
  exit 0
fi
work=$(mktemp -d "$LCT_HOME/muse-build.XXXXXXXX")
cleanup() {
  if [[ ! -e "$out" && -e "$work/previous" ]]; then
    mv "$work/previous" "$out"
  fi
  rm -rf "$work"
}
trap cleanup EXIT
mkdir "$work/source" "$work/output"
tar -xzf "$archive" -C "$work/source" --strip-components=1
src="$work/source"
patch -d "$src" -p1 < "$here/f16-attention.patch"
ggml="$src/ggml"
cuda="$ggml/src/ggml-cuda"
flags=(--rocm-path="$devel" --rocm-device-lib-path="$devel/lib/llvm/amdgcn/bitcode" --offload-arch=gfx1100 -O3 -DNDEBUG -std=gnu++17 -fPIC -Wno-pass-failed -mcmodel=large -ftls-model=initial-exec)
definitions=(-DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_BACKEND_DL '-DGGML_CUDA_DEVICE_ARCHES="gfx1100"' -DGGML_HIP_GRAPHS -DGGML_HIP_NO_VMM -DGGML_USE_NCCL -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -DGGML_USE_HIP -DUSE_PROF_API=1 -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -DMUSE_Q41_NCOLS=2 -DMUSE_LDS_NBATCH=32 -DMUSE_LDS_KV2=64)
"$devel/llvm/bin/clang++" "${flags[@]}" "${definitions[@]}" -I"$ggml/include" -I"$ggml/src" -I"$cuda" -x hip -c "$here/f16-wide.cu" -o "$work/f16-wide.o"
/usr/bin/g++ -std=c++17 -O2 -fPIC -Wall -Wextra -Werror -I"$ggml/include" -c "$here/f16-prefill-dispatch.cpp" -o "$work/f16-prefill-dispatch.o"
"$devel/llvm/bin/clang++" "${flags[@]}" --hip-link -shared "$work/f16-wide.o" "$work/f16-prefill-dispatch.o" -L"$runtime" -L"$devel/lib" -Wl,-rpath,"$runtime" -Wl,-rpath,"$devel/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_core/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_libraries/lib" -Wl,--no-undefined -l:libggml-hip-gfx1100.so -lggml-base -lamdhip64 -lhipblas -lrocblas -lrccl -ldl -o "$work/output/libmuse-prefill8x16-lds32.so"
/usr/bin/g++ -std=c++17 -O2 -fPIC -shared -Wall -Wextra -Werror -I"$ggml/include" "$here/f16-decode-dispatch.cpp" -ldl -o "$work/output/libmuse-f16-wide-decode.so"
"$devel/llvm/bin/clang++" "${flags[@]}" "${definitions[@]}" -I"$ggml/include" -I"$ggml/src" -I"$cuda" -x hip -c "$here/qad-verify.cu" -o "$work/qad-verify.o"
"$devel/llvm/bin/clang++" "${flags[@]}" --hip-link -shared "$work/qad-verify.o" -L"$runtime" -L"$devel/lib" -Wl,-rpath,"$runtime" -Wl,-rpath,"$devel/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_core/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_libraries/lib" -Wl,--no-undefined -l:libggml-hip-gfx1100.so -lggml-base -lamdhip64 -lhipblas -lrocblas -lrccl -ldl -o "$work/output/libmuse-qad-verify-widths.so"
"$devel/llvm/bin/clang++" "${flags[@]}" "${definitions[@]}" -I"$ggml/include" -I"$ggml/src" -I"$cuda" -x hip -c "$here/qad-verify-gate.cu" -o "$work/qad-verify-gate.o"
"$devel/llvm/bin/clang++" "${flags[@]}" --hip-link "$work/qad-verify-gate.o" -L"$work/output" -L"$runtime" -L"$devel/lib" -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$runtime" -Wl,-rpath,"$devel/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_core/lib" -Wl,-rpath-link,"$sdk/_rocm_sdk_libraries/lib" -lmuse-qad-verify-widths -l:libggml-hip-gfx1100.so -lggml-base -lamdhip64 -lhipblas -lrocblas -lrccl -ldl -o "$work/output/verify-gate"
includes=(-I"$src/include" -I"$src/common" -I"$src/src" -I"$src/src/models" -I"$ggml/include" -I"$ggml/src" -I"$src/vendor")
/usr/bin/g++ -std=c++17 -O2 -fPIC -shared "${includes[@]}" "$here/dflash2-prefix.cpp" -L"$runtime" -Wl,-rpath,"$runtime" -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 -o "$work/output/dflash2-prefix.so"
for name in defer-inject selector-control; do
  /usr/bin/g++ -std=c++17 -O2 -fPIC -shared "${includes[@]}" "$here/$name.cpp" -L"$runtime" -Wl,-rpath,"$runtime" -l:libllama-common.so.1 -l:libllama.so.1 -ldl -o "$work/output/$name.so"
done
/usr/bin/g++ -std=c++17 -O2 -fPIC -shared "${includes[@]}" "$here/draft-sweep.cpp" -ldl -o "$work/output/draft-sweep.so"
printf '7 0\n' > "$work/output/limit.txt"
printf '1.0\n' > "$work/output/gain.txt"
printf '%s\n' "$fingerprint" > "$work/output/build.sha256"
if [[ -e "$out" ]]; then mv "$out" "$work/previous"; fi
mv "$work/output" "$out"
echo "built $out"
