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

// b13735 keeps one prepared graph per context and sets it up again whenever
// the number of rows changes. Keep one per row and output count instead. The
// extra schedulers are children of the first, so all graphs of a context use
// the same compute buffer. A new reservation or memory update drops them all.
const rowGraphs=[
  ['    auto * res = get_gf_res_prev();\n    auto * gf  = res->get_gf();\n',
   line=>'    moenet_select_graph(ubatch.n_tokens);\n'+line],
  ['llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {',
   line=>`void llama_context::moenet_select_graph(uint32_t rows) {
    if (!moenet_gpu::row_graphs() || moe_cache || !sched || sched_params_cur.parallel) {
        return;
    }
    const std::pair<uint32_t, int32_t> key(rows, int32_t(n_outputs));
    if (key == moenet_graph_key) {
        return;
    }
    if (moenet_graph_key.first == 0) {
        moenet_graph_key = key;
        return;
    }
    // the previous graph may still use the shared compute buffer
    ggml_backend_sched_synchronize(sched.get());
    auto & next = moenet_graphs[key];
    if (!next.sched) {
        next.sched.reset(ggml_backend_sched_new_child(sched.get(), backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                graph_max_nodes(), sched_params_cur.parallel, sched_params_cur.op_offload));
        ggml_backend_sched_set_copy_callback(next.sched.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(next.sched.get(), sched_graph_realloc, this);
        for (auto & res : next.results) {
            res.reset(new llm_graph_result(graph_max_nodes()));
        }
        moenet_gpu::row_graph_added(next.sched.get(), rows, n_outputs, moenet_graphs.size());
    }
    auto & last = moenet_graphs[moenet_graph_key];
    last.sched   = std::move(sched);
    last.results = std::move(gf_res_prev);
    last.active  = gf_res_prev_active;
    sched              = std::move(next.sched);
    gf_res_prev        = std::move(next.results);
    gf_res_prev_active = next.active;
    moenet_graph_key   = key;
}

// the entry of the current graph is empty while its parts are in use
void llama_context::moenet_reset_graphs() {
    for (auto & entry : moenet_graphs) {
        entry.second.active = nullptr;
        for (auto & res : entry.second.results) {
            if (res) {
                res->reset();
            }
        }
    }
}

${line}`],
  ['    GGML_ASSERT(n_outputs >= 1);\n\n    ggml_backend_sched_reset(sched.get());\n',
   line=>line+'    moenet_reset_graphs();\n'],
  ['        // reset the previous graph results to make sure that they won\'t be reused\n',
   line=>line+'        moenet_reset_graphs();\n'],
  // A reservation may replace the scheduler or change the graph size limit.
  // Start again with one graph instead of keeping others made for old settings.
  ['    gf_res_prev_active = nullptr;\n\n    gf_res_reserve->set_max_nodes(max_nodes);\n',
   line=>`    // the other graphs were made for the old settings, and hold the old compute buffer
    moenet_graphs.clear();
    moenet_graph_key = {0, 0};
${line}`]
];
const rowGraphMembers=[
  ['    ggml_backend_sched_ptr sched;\n', line=>`${line}
    // MOENET_ROW_GRAPHS: the prepared graphs that are not in use, by rows and outputs. The current one is in
    // sched, gf_res_prev and gf_res_prev_active.
    struct moenet_graph {
        ggml_backend_sched_ptr sched;
        std::array<llm_graph_result_ptr, 2> results;
        llm_graph_result * active = nullptr;
    };
    std::map<std::pair<uint32_t, int32_t>, moenet_graph> moenet_graphs;
    std::pair<uint32_t, int32_t> moenet_graph_key{0, 0};
    void moenet_select_graph(uint32_t rows);
    void moenet_reset_graphs();
`]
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
export const gpuContext=(source,undo=false)=>transform(source,[...context,...rowGraphs],undo);
export const gpuContextHeader=(source,undo=false)=>transform(source,rowGraphMembers,undo);
