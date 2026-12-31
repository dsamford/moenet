import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {nativeEnvironment} from '../runtime/wan/gpu-env.mjs';
import {gpuContext,gpuContextHeader,gpuModel} from '../runtime/wan/gpu-guard.mjs';

const loader=[
  '#include "llama-model.h"',
  '    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);',
  '        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());',
  '    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };'
];
const scheduler=[
  '#include "llama-context.h"',
  '    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);',
  '    auto * res = get_gf_res_prev();\n    auto * gf  = res->get_gf();\n',
  'llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {',
  '    GGML_ASSERT(n_outputs >= 1);\n\n    ggml_backend_sched_reset(sched.get());\n',
  '        // reset the previous graph results to make sure that they won\'t be reused\n',
  '    gf_res_prev_active = nullptr;\n\n    gf_res_reserve->set_max_nodes(max_nodes);\n'
];
const members=['    ggml_backend_sched_ptr sched;\n'];
const source=name=>readFileSync(new URL('../runtime/wan/'+name,import.meta.url),'utf8');

for(const [name,transform,lines] of [['loader',gpuModel,loader],['scheduler',gpuContext,scheduler],['graph members',gpuContextHeader,members]]) {
  test('strict GPU '+name+' edits are reversible and refuse ambiguous upstream source',()=>{
    const raw=lines.join('\n')+'\n';
    const changed=transform(raw);
    assert.notEqual(raw,changed);
    assert.equal(transform(changed),changed);
    assert.equal(transform(changed,true),raw);
    assert.equal(transform(raw,true),raw);
    for(const line of lines) {
      assert.throws(()=>transform(raw.replace(line,'')),/GPU guard anchor/);
      assert.throws(()=>transform(raw+line),/GPU guard anchor/);
    }
  });
}

test('strict input placement and weight buffers exclude a mixed or partial device request',()=>{
  const patched=gpuModel(loader.join('\n'));
  assert.match(patched,/devices\.size\(\) != 1 \|\| devices\.front\(\)\.dev != moenet_gpu_device/);
  assert.match(patched,/split_mode != LLAMA_SPLIT_MODE_NONE \|\| n_gpu_layers < n_layer_all \+ 1/);
  assert.match(patched,/if \(!moenet_gpu_device\) \{\s+buft_list\.insert/);
  assert.match(patched,/if \(moenet_gpu_device\) \{\s+pimpl->dev_input = get_layer_buft_list\(0\);\s+\} else \{\s+pimpl->dev_input = \{ cpu_dev,/);
  assert.match(patched,/int moenet_model_guard_version\(\) \{ return 1; \}/);
});

test('the first GPU checkpoint has no leading comma even after multiple prefill tiles',()=>{
  // At position 64 the first checkpoint starts with i=56 on the GPU, i=0 on
  // the CPU. Only an already written entry should trigger a separator.
  const decoder=source('decode.cpp');
  assert.match(decoder,/if\(stage\) for\(int at=i\+1;at<=completed;at\+\+\) if\(at%64==0 \|\| at==n\)/);
  assert.match(decoder,/if\(prefixes\.tellp\(\)>0\) prefixes<<',';\s+prefixes<<'\['<<at<<',';/);
});

test('each row and output count keeps its own graph in one shared compute buffer',()=>{
  const patched=gpuContext(scheduler.join('\n'));
  // Select before the graph is read, so reuse and allocation see one entry.
  assert.match(patched,/moenet_select_graph\(ubatch\.n_tokens\);\s+auto \* res = get_gf_res_prev\(\);/);
  assert.match(patched,/key\(rows, int32_t\(n_outputs\)\)/);
  assert.match(patched,/ggml_backend_sched_synchronize\(sched\.get\(\)\);\s+auto & next = moenet_graphs\[key\];/);
  assert.match(patched,/ggml_backend_sched_new_child\(sched\.get\(\)/);
  assert.doesNotMatch(patched,/ggml_backend_sched_new\(/);
  // Reservations and memory updates invalidate the graphs not in use as well.
  assert.equal(patched.match(/^ +moenet_reset_graphs\(\);$/gm).length,2);
  // A new reservation drops them, before it can replace the scheduler.
  assert.match(patched,/moenet_graphs\.clear\(\);\s+moenet_graph_key = \{0, 0\};\s+gf_res_prev_active = nullptr;/);
  const guard=source('gpu-guard.hpp');
  assert.match(guard,/return requested_device\(\) && !\(value && \*value == '0'\);/);
  const env=(value,device='Vulkan0')=>nativeEnvironment(device,value===undefined?{}:{MOENET_ROW_GRAPHS:value},'linux').MOENET_ROW_GRAPHS;
  assert.equal(env(undefined),undefined);
  assert.equal(env('0'),'0');
  assert.equal(env('1'),undefined);
  assert.equal(nativeEnvironment(undefined,{MOENET_ROW_GRAPHS:'0'},'linux').MOENET_ROW_GRAPHS,undefined);
});

test('only the off switch of the Intel keep-awake thread reaches a GPU worker',()=>{
  const env=(value,device='Vulkan0',platform='linux')=>nativeEnvironment(device,{MOENET_GPU_KEEP_AWAKE:value},platform).MOENET_GPU_KEEP_AWAKE;
  assert.equal(env('0'),'0');
  assert.equal(env('0','Vulkan0','win32'),'0');
  assert.equal(env('70'),undefined);
  assert.equal(nativeEnvironment(undefined,{MOENET_GPU_KEEP_AWAKE:'0'},'linux').MOENET_GPU_KEEP_AWAKE,undefined);
});

test('the scheduler guard inspects every graph before dispatch and binds both patches to the bridge',()=>{
  const patched=gpuContext(scheduler.join('\n'));
  assert.match(patched,/moenet_gpu::check_graph\(sched\.get\(\), gf\);\s+auto status = ggml_backend_sched_graph_compute_async/);
  assert.match(patched,/int moenet_context_guard_version\(\) \{ return 1; \}/);
  const bridge=source('segment-bridge.inc');
  assert.match(bridge,/int moenet_gpu_guard_version\(\) \{\s+return moenet_model_guard_version\(\)==1 && moenet_context_guard_version\(\)==1 \? 1 : 0;/);
  // A generic CUSTOM operation or a lookalike tensor name is not transport.
  assert.match(bridge,/if\(node->op!=GGML_OP_CUSTOM\) return false;/);
  assert.match(bridge,/return callback==feed_streams \|\| callback==capture_streams \|\| callback==span_forward;/);
  const guard=source('gpu-guard.hpp');
  assert.match(guard,/ggml_backend_dev_type\(dev\) != GGML_BACKEND_DEVICE_TYPE_GPU/);
  assert.match(guard,/ggml_backend_sched_get_tensor_backend\(sched, node\)/);
  assert.match(guard,/if \(!device\) throw/);
  assert.match(guard,/if \(device != target\) \{\s+throw/);
  assert.match(guard,/if \(!math\) throw/);
  assert.match(guard,/MOENET_GPU_GUARD 1 %s %d %d/);
});
