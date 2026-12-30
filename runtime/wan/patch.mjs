// Patch only the extracted, pinned build tree. The stock engine stays intact.
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {segmentGraph} from './segment-graph.mjs';
import {compactLoader,sliceWeights} from './compact-loader.mjs';
import {localState} from './local-state.mjs';
import {patchCpu} from './cpu-source.mjs';
import {gpuContext,gpuContextHeader,gpuModel,gpuShaders} from './gpu-guard.mjs';
// The Linux build stages only its own graph sources. Keep it independent of
// the Windows coordinator and of the CUDA source tree.
const cuda=process.platform==='win32'?await import('./cuda-draft-graph.mjs'):null;
const cudaDraftGraph=cuda?.cudaDraftGraph??(source=>source);
const root=new URL('../../.cache/llama.cpp-b13735/src/',import.meta.url);
const graph=new URL('llama-graph.cpp',root);
const cmake=new URL('CMakeLists.txt',root);
const anchor='    // compute the expert input before the slot lookup';
const marker='// MOENET_NANO_V1';
const hook=`    ${marker}
    ggml_tensor *moenet_result = nullptr;
    if (arch == LLM_ARCH_NEMOCHONK && moenet_enabled(il)) {
        GGML_ASSERT(n_embd == 768 && n_expert == 512 && n_expert_used == 10 && type_op == LLM_FFN_RELU_SQR);
        GGML_ASSERT(!cparams.moe_random_routing && !selected_experts_in && !weight_before_ffn);
        GGML_ASSERT(loras->empty() && !gate_up_exps && !gate_exps && !up_exps_b && !down_exps_b && !post_exp_norm);
        GGML_ASSERT((up_exps == nullptr) == (down_exps == nullptr));
        GGML_ASSERT(up_exps || !moenet_verifying());
        GGML_ASSERT(!up_exps || (!get_weight_scale(up_exps) && !get_input_scale(up_exps)));
        GGML_ASSERT(!down_exps || (!get_weight_scale(down_exps) && !get_input_scale(down_exps)));
        GGML_ASSERT(!hdmd || (!hdmd->rot.count(up_exps) && !hdmd->rot.count(down_exps)));
        // The only supported artifact has unrotated IQ weights on both projections.
        auto *remote = moenet_build(ctx0, il, cur, selected_experts, weights);
        cb(remote, "ffn_moe_out", il);
        ggml_build_forward_expand(gf, remote);
        if (!moenet_verifying()) return remote;
        moenet_result = remote;
    }

`;
const decl=`bool moenet_enabled(int);
bool moenet_verifying();
ggml_tensor *moenet_verify(ggml_context *, int, ggml_tensor *, ggml_tensor *);
ggml_tensor *moenet_build(ggml_context *, int, ggml_tensor *, ggml_tensor *, ggml_tensor *);

`;
const original=await readFile(graph,'utf8');
const randomGuard='    GGML_ASSERT(!cparams.moe_random_routing || down_exps);\n';
const check='    if (moenet_result) moe_out = moenet_verify(ctx0, il, moenet_result, moe_out);\n';
const base=original.replace(/bool moenet_enabled\(int\);[\s\S]*?(?=\/\/ dedup helpers)/,'')
  .replace(/    \/\/ MOENET_NANO_V1[\s\S]*?(?=    \/\/ compute the expert input before the slot lookup)/,'')
  .replace(randomGuard,'').replace(check,'');
if(createHash('sha256').update(base).digest('hex')!=='1c0ed4707f67cf7e3b9b5b1895b1facdc4df721c5bc28e4a488a3b4b2e455ba0')
  throw Error('Wrong llama-graph.cpp. Extract the pinned b13735 source into a fresh cache.');
const join='    cb(moe_out, "ffn_moe_out", il);';
const patched=base.replace('// dedup helpers',decl+'// dedup helpers').replace(anchor,hook+anchor)
  .replace('    if (cparams.moe_random_routing &&',randomGuard+'    if (cparams.moe_random_routing &&')
  .replace(join,check+join);
if (original!==patched) await writeFile(graph,patched);
// A compact spine has no tensor descriptors or payloads for bank-owned weights.
// Only an explicitly admitted worker mask may skip those tensors at load time.
const nano=new URL('models/nemochonk.cpp',root);
const previous=await readFile(nano,'utf8');
const guard='            if (!moenet_omitted(i)) {\n',end='            } // MOENET_OMITTED\n';
const signature='bool moenet_omitted(int);\n';
const baseNano=compactLoader(localState(sliceWeights(cudaDraftGraph(previous,true),true),true),true);
const clean=segmentGraph(baseNano,true).replace(signature,'').replace(guard,'').replace(end,'');
if(createHash('sha256').update(clean).digest('hex')!=='ed24d969be648991b3d6a5bc4e1826ee6d45a050bfe6c6e3703ada4eb1ee4503')
  throw Error('Unexpected NemoChonk source');
const body=clean.replace('            l.ffn_up_exps ',guard+'            l.ffn_up_exps ')
  .replace('            l.ffn_up_shexp ',end+'            l.ffn_up_shexp ');
if(!body.includes(guard)||!body.includes(end)) throw Error('Missing expert tensor anchors');
const next=cudaDraftGraph(signature+sliceWeights(localState(compactLoader(segmentGraph(body)))));
if(cuda) await cuda.patchDraftCuda(root,process.argv.includes('--flash-cuda'));
await patchCpu(root);
// Lightweight correctness runs touch only the expert pages they route to.
// Full deployment and throughput runs retain llama.cpp's prefetch policy.
const loaderFile=new URL('llama-model.cpp',root);
const loaderSource=await readFile(loaderFile,'utf8');
const beforeMap='    ml.init_mappings(prefetch, use_mlock ? &pimpl->mlock_mmaps : nullptr);';
const mapped='    if (std::getenv("MOENET_DEMAND_MMAP") && !use_mlock) prefetch = false;\n'+beforeMap;
const plainLoader=gpuModel(loaderSource,true).replace(mapped,beforeMap);
if(createHash('sha256').update(plainLoader).digest('hex')!=='5641feabe072b873ba3a3e5a957806e962b27aa69a9d8e09770fe8d9daa88d0c'||
   !plainLoader.includes(beforeMap)) throw Error('Unexpected model mapping code');
const demandLoader=gpuModel(plainLoader.replace(beforeMap,mapped));
if(demandLoader!==loaderSource) await writeFile(loaderFile,demandLoader);
if(previous!==next) await writeFile(nano,next);
// The optimized CPU backend can select another reduction for a matrix of
// several rows. Keep greedy and verification in the same arithmetic mode.
const context=new URL('llama-context.cpp',root);
const ctxOld=await readFile(context,'utf8');
const cpuAnchor='        backends.emplace_back(backend_cpu);';
const cpuRef=`
        if (std::getenv("MOENET_MTP_REF")) {
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            auto set_ref = reinterpret_cast<void (*)(ggml_backend_t, bool)>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref"));
            if (!set_ref) throw std::runtime_error("missing CPU reference arithmetic");
            set_ref(backend_cpu, true);
        }`;
const ctxClean=gpuContext(ctxOld,true).replace(cpuRef,'');
if(createHash('sha256').update(ctxClean).digest('hex')!=='586457f7df22960869422aa3b8f5e5f7a992b42cb8b4a4a161f135b4bac3c6de' ||
   !ctxClean.includes(cpuAnchor)) throw Error('Unexpected llama-context.cpp');
const ctxPatched=gpuContext(ctxClean.replace(cpuAnchor,cpuAnchor+cpuRef));
if(ctxOld!==ctxPatched) await writeFile(context,ctxPatched);
const header=new URL('llama-context.h',root);
const headerOld=await readFile(header,'utf8');
const headerClean=gpuContextHeader(headerOld,true);
if(createHash('sha256').update(headerClean).digest('hex')!=='fec99e684c5a8adae2975376b28bfe7070714271d63b9fc75bd69ecc1ca7434f')
  throw Error('Unexpected llama-context.h');
const headerPatched=gpuContextHeader(headerClean);
if(headerOld!==headerPatched) await writeFile(header,headerPatched);
const vulkan=new URL('../ggml/src/ggml-vulkan/ggml-vulkan.cpp',root);
const vkOld=await readFile(vulkan,'utf8');
const vkClean=gpuShaders(vkOld,true);
if(createHash('sha256').update(vkClean).digest('hex')!=='a98dcdd5b5429dbc99a90c7a2ad0ed2b6e1cebd3377a4d0c8d6bcac60f2397ce')
  throw Error('Unexpected ggml-vulkan.cpp');
const vkPatched=gpuShaders(vkClean);
if(vkOld!==vkPatched) await writeFile(vulkan,vkPatched);
const settings=await readFile(cmake,'utf8');
const addition=`
# MOENET_NANO_V1
set(MOENET_DIR "\${CMAKE_CURRENT_SOURCE_DIR}/../../../runtime/wan")
target_sources(llama PRIVATE "\${MOENET_DIR}/bridge.cpp")
target_link_libraries(llama PRIVATE ws2_32)
if(EXISTS "\${MOENET_DIR}/worker.cpp")
    add_executable(moenet-bank "\${MOENET_DIR}/worker.cpp")
    target_link_libraries(moenet-bank PRIVATE ggml)
    target_compile_features(moenet-bank PRIVATE cxx_std_17)
endif()
`;
const executable=`add_executable(moenet-decode "\${MOENET_DIR}/decode.cpp")
target_link_libraries(moenet-decode PRIVATE llama ggml psapi)
target_compile_features(moenet-decode PRIVATE cxx_std_17)
`;
const segment=`add_executable(moenet-segment "\${MOENET_DIR}/segment.cpp")
target_link_libraries(moenet-segment PRIVATE llama ggml)
target_compile_features(moenet-segment PRIVATE cxx_std_17)
`;
const inventory=`add_executable(moenet-vulkan-info "\${MOENET_DIR}/vulkan-info.cpp")
target_link_libraries(moenet-vulkan-info PRIVATE ggml)
target_compile_features(moenet-vulkan-info PRIVATE cxx_std_17)
`;
if(!settings.includes('# MOENET_NANO_V1')) await writeFile(cmake,settings+addition+executable+segment+inventory);
else if(settings.endsWith(addition)) await writeFile(cmake,settings+executable+segment+inventory);
else if(settings.endsWith(addition+executable)) await writeFile(cmake,settings+segment+inventory);
else if(settings.endsWith(addition+executable+segment)) await writeFile(cmake,settings+inventory);
else if(!settings.endsWith(addition+executable+segment+inventory)) throw Error('Unexpected previous CMake patch');
