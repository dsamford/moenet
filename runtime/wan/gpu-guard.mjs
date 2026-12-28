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
export const gpuContext=(source,undo=false)=>transform(source,context,undo);
