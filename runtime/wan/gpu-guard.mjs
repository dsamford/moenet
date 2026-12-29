// The caller verifies the SHA-256 of the unmodified b13735 files. Keep
// these insertions reversible so a second build checks the same originals.
const include='#include "../../../runtime/wan/gpu-guard.hpp"';
const model=[
  ['#include "llama-model.h"', line=>`${line}
${include}
int moenet_model_guard_version() { return 1; }`],
  ['    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);',
   line=>`    const auto moenet_gpu_device = moenet_gpu::requested_device();
    if (moenet_gpu_device && (devices.size() != 1 || devices.front().dev != moenet_gpu_device ||
            split_mode != LLAMA_SPLIT_MODE_NONE || n_gpu_layers < n_layer_all + 1)) {
        throw std::runtime_error("strict GPU requires all layers on the selected device");
    }
${line}`],
  ['        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());',
   line=>`        if (!moenet_gpu_device) {
    ${line}
        }`],
  ['    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };',
   line=>`    if (moenet_gpu_device) {
        pimpl->dev_input = get_layer_buft_list(0);
    } else {
    ${line}
    }`]
];
const context=[
  ['#include "llama-context.h"', line=>`${line}
${include}
int moenet_context_guard_version() { return 1; }`],
  ['    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);',
   line=>'    moenet_gpu::check_graph(sched.get(), gf);\n'+line]
];

// Time Shaderc and pipeline creation separately. Codegen can reject a
// variant and return without creating a pipeline. Charge only successful
// results on the compiling thread and consume the time before driver work.
const shaderClock='std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count()';
const shaders=[
  ['#include "ggml-common.h"', line=>`${line}
#include <chrono>
#include <cstdlib>
#include <string_view>
static thread_local double moenet_shaderc_ms = 0;
static bool moenet_shader_logging() {
    static const bool enabled = [] {
        const char *value = std::getenv("MOENET_GPU_SHADERS");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}`],
  ['vk_compiled_shader ggml_vk_compile_variant(size_t size, const char * data, bool optimize, const std::string & epilogue, size_t n_slots) {',
   line=>`${line}
    const double moenet_begin = moenet_shader_logging() ? ${shaderClock} : 0.0;`],
  ['        }, &result);\n    return result;',
   ()=>`        }, &result);
    if (moenet_shader_logging()) {
        moenet_shaderc_ms = result.spirv.empty() ? 0.0 : ${shaderClock} - moenet_begin;
    }
    return result;`],
  ['        pipeline->pipeline = device->device.createComputePipeline(VK_NULL_HANDLE, compute_pipeline_create_info).value;',
   line=>`        const bool moenet_report = moenet_shader_logging();
        const double moenet_start = moenet_report ? ${shaderClock} : 0.0;
        const double moenet_compile_ms = moenet_shaderc_ms;
        moenet_shaderc_ms = 0;
${line}
        if (moenet_report) {
            GGML_LOG_INFO("MOENET_SHADER %s %.3f %.3f\\n", pipeline->name.c_str(), moenet_compile_ms, ${shaderClock} - moenet_start);
        }`]
];

function transform(input,edits,undo) {
  let source=input;
  for(const [anchor,insert] of edits) {
    const patched=insert(anchor);
    const clean=source.replace(patched,anchor);
    if(clean.split(anchor).length!==2) throw Error('Unexpected GPU guard anchor '+anchor);
    source=undo?clean:clean.replace(anchor,patched);
  }
  return source;
}

export const gpuModel=(source,undo=false)=>transform(source,model,undo);
export const gpuShaders=(source,undo=false)=>transform(source,shaders,undo);
export const gpuContext=(source,undo=false)=>transform(source,context,undo);
