#!/usr/bin/env bash
# Native Linux segment worker. The default WSL CPU build and the opt-in
# Vulkan build use separate sources, CMake caches and output directories.
set -euo pipefail
umask 077
src=$(cd -- "$(dirname -- "$0")" && pwd)
root="$HOME/.cache/moenet-phase0"
vulkan=OFF
configure_only=0
for arg in "$@"; do
    case "$arg" in
        --vulkan) vulkan=ON; root="$HOME/.cache/moenet-phase0-vulkan" ;;
        --configure-only) configure_only=1 ;;
        --help) echo 'Usage: bash runtime/wan/build-wsl.sh [--vulkan] [--configure-only]'; exit 0 ;;
        *) echo "Unknown build option: $arg" >&2; exit 2 ;;
    esac
done
archive="$src/../../.cache/llama-src-b13735.tar.gz"
node=${NODE:-node}
jobs=${JOBS:-1}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be a positive integer" >&2; exit 2; }
# Apply the same parallelism limit to the nested Shaderc and metadata builds.
export CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
if [[ ! -f "$archive" ]]; then
    echo "Missing pinned b13735 source archive. See docs/linux-vulkan.md." >&2
    exit 1
fi
printf '%s  %s\n' 'cd90709e82c94df2d7499e7fd6fec15b5f4e5025eda783f79bbd0e739aa78430' "$archive" | sha256sum -c -
mkdir -p "$root/runtime/wan" "$root/.cache"
cd "$root"
# Run the same pinned source checks and graph patches in an isolated copy.
if [[ ! -f .cache/llama.cpp-b13735/src/llama-graph.cpp ]]; then
    tar -xzf "$archive" -C .cache
fi
# The CPU math header is included in many objects. Preserve its timestamp
# on repeat builds so editing only the harness does not recompile GGML.
for file in patch.mjs compact-loader.mjs segment-graph.mjs local-state.mjs cpu-source.mjs cpu-math.h \
    gpu-guard.mjs gpu-guard.hpp native-backend.hpp segment.cpp segment-bridge.inc segment-context.hpp state-ring.hpp shader-log.hpp \
    build-wsl.cpp vulkan-info.cpp; do
    cmp -s "$src/$file" "runtime/wan/$file" || cp "$src/$file" "runtime/wan/$file"
done
"$node" runtime/wan/patch.mjs
# The graph and loader are identical. Only I/O and the build targets
# are different. Windows-only targets stay in the Windows build.
sed -i -e 's/__declspec(dllexport) //g' runtime/wan/segment-bridge.inc
sed -i -e 's/__declspec(dllimport) //g' runtime/wan/state-ring.hpp
sed -i -e 's/__declspec(dllimport) //g' -e '/#include <io.h>/d' \
    -e '/require(_setmode/,/cannot configure binary transport/d' \
    -e 's/_putenv_s("MOENET_MTP_REF","1")/setenv("MOENET_MTP_REF","1",1)/' runtime/wan/segment.cpp
source_dir=.cache/llama.cpp-b13735
# Generate a Linux target file without altering patch.mjs's tracked suffix.
cp "$source_dir/src/CMakeLists.txt" "$root/targets.orig"
trap 'cp "$root/targets.orig" "$source_dir/src/CMakeLists.txt"' EXIT
sed -i '/# MOENET_NANO_V1/,$d' "$source_dir/src/CMakeLists.txt"
cat >> "$source_dir/src/CMakeLists.txt" <<'CMAKE'
set(MOENET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/wan")
target_sources(llama PRIVATE "${MOENET_DIR}/build-wsl.cpp")
# Keep bridge globals separate from llama.cpp's per-model unity batches.
set_source_files_properties("${MOENET_DIR}/build-wsl.cpp" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
add_executable(moenet-segment "${MOENET_DIR}/segment.cpp")
target_link_libraries(moenet-segment PRIVATE llama ggml)
target_compile_features(moenet-segment PRIVATE cxx_std_17)
if(GGML_VULKAN)
    add_executable(moenet-vulkan-info "${MOENET_DIR}/vulkan-info.cpp")
    target_link_libraries(moenet-vulkan-info PRIVATE ggml)
    target_compile_features(moenet-vulkan-info PRIVATE cxx_std_17)
endif()
CMAKE
# Pin the same reduction width on Intel and AMD, including warm CMake caches.
for feature in avx2 fma f16c bmi2; do
    grep -qw "$feature" /proc/cpuinfo || { echo "Missing $feature" >&2; exit 1; }
done
features=(-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON
    -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF
    -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF
    -DGGML_AVX_VNNI=OFF -DGGML_CPU_REPACK=OFF)
cmake -S "$source_dir" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_CPU=ON \
    -DGGML_VULKAN="$vulkan" -DGGML_VULKAN_SHADERC_SHARED=OFF \
    -DGGML_BLAS=OFF -DGGML_OPENMP=ON -DGGML_CCACHE=OFF \
    -DCMAKE_C_FLAGS=-ffp-contract=off -DCMAKE_CXX_FLAGS=-ffp-contract=off \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_NUMBER=13735 \
    -DLLAMA_BUILD_COMMIT=fd36a77cf "${features[@]}"
if (( configure_only )); then
    printf 'Configured Linux segment (Vulkan %s). No binary built.\n' "$vulkan"
    exit 0
fi
targets=(moenet-segment)
if [[ "$vulkan" == ON ]]; then
    targets+=(moenet-vulkan-info)
fi
cmake --build build --parallel "$jobs" --target "${targets[@]}"
printf 'Linux segment (Vulkan %s): %s/build/bin/moenet-segment\n' "$vulkan" "$root"
