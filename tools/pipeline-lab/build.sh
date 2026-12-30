#!/usr/bin/env bash
# Lab only: build the coordinator and worker for Linux from this checkout, with
# the shim in place of Win32. Usage: build.sh [--vulkan]. JOBS defaults to 4.
set -euo pipefail
umask 077
src=$(cd -- "$(dirname -- "$0")/../.." && pwd)
vulkan=OFF root="$HOME/.cache/moenet-pipeline-lab"
[[ "${1:-}" == --vulkan ]] && { vulkan=ON; root="$HOME/.cache/moenet-pipeline-lab-vulkan"; }
archive=${ARCHIVE:-$src/.cache/llama-src-b13735.tar.gz} jobs=${JOBS:-4}
export CMAKE_BUILD_PARALLEL_LEVEL=$jobs
echo "cd90709e82c94df2d7499e7fd6fec15b5f4e5025eda783f79bbd0e739aa78430  $archive" | sha256sum -c -
mkdir -p "$root/runtime/wan" "$root/.cache"; cd "$root"
[[ -d .cache/llama.cpp-b13735 ]] || tar -xzf "$archive" -C .cache
for f in "$src"/runtime/wan/*; do cmp -s "$f" "runtime/wan/${f##*/}" || cp "$f" runtime/wan/; done
tree=.cache/llama.cpp-b13735
node runtime/wan/patch.mjs
cp $tree/src/CMakeLists.txt targets.orig
trap 'cp "$root/targets.orig" "$root/$tree/src/CMakeLists.txt"' EXIT
# Match the default 8-row GPU tile in the CPU decoder.
sed -i 's/gpu_rows():64;/gpu_rows():8;/' runtime/wan/decode.cpp
# Let the CPU build use the deep rollback window and send ahead, as GPU workers do.
sed -i 's/strict?moenet_native::gpu_drafts():3;/moenet_native::gpu_drafts();/' runtime/wan/decode.cpp runtime/wan/segment.cpp
sed -i 's/ahead=strict \&\& moenet_native::send_ahead()/ahead=moenet_native::send_ahead()/' runtime/wan/segment.cpp
# With LAB_TOP set, print the two best candidates of every scored row in order.
sed -i 's/^        return pick;$/        if(std::getenv("LAB_TOP")) {\
            int second=pick?0:1;\
            for(int j=0;j<n_vocab;j++) if(j!=pick \&\& scores[j]>scores[second]) second=j;\
            std::fprintf(stderr,"LAB_TOP %s %d %.9g %d %.9g\\n",prefix?"prefix":"token",pick,scores[pick],second,scores[second]);\
        }\
        return pick;/' runtime/wan/decode.cpp
grep -q LAB_TOP runtime/wan/decode.cpp
sed -i -e '/require(_setmode/,/cannot configure binary transport/d' runtime/wan/segment.cpp
sed -i '/# MOENET_NANO_V1/,$d' $tree/src/CMakeLists.txt
cat >> $tree/src/CMakeLists.txt <<CMAKE
set(W "$root/runtime/wan")
target_sources(llama PRIVATE "\${W}/bridge.cpp")
set_source_files_properties("\${W}/bridge.cpp" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
    INCLUDE_DIRECTORIES "$src/tools/pipeline-lab/shim")
foreach(t decode segment)
    add_executable(moenet-\${t} "\${W}/\${t}.cpp")
    target_include_directories(moenet-\${t} PRIVATE "$src/tools/pipeline-lab/shim")
    target_compile_options(moenet-\${t} PRIVATE -include "$src/tools/pipeline-lab/shim/windows.h")
    target_link_libraries(moenet-\${t} PRIVATE llama ggml)
    target_compile_features(moenet-\${t} PRIVATE cxx_std_20)
endforeach()
CMAKE
cmake -S $tree -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF \
    -DGGML_CPU=ON -DGGML_VULKAN=$vulkan -DGGML_VULKAN_SHADERC_SHARED=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON \
    -DGGML_CCACHE=OFF -DCMAKE_C_FLAGS=-ffp-contract=off -DCMAKE_CXX_FLAGS=-ffp-contract=off \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_NUMBER=13735 -DLLAMA_BUILD_COMMIT=fd36a77cf -DGGML_NATIVE=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF \
    -DGGML_AVX_VNNI=OFF -DGGML_CPU_REPACK=OFF > configure.log
cmake --build build --parallel "$jobs" --target moenet-decode moenet-segment
