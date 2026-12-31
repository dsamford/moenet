// Changes to the extracted b13735 tree are reversible. Hash the stock files
// after undoing our edits so an upstream change cannot silently alter a node.
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';

const enabled=`static bool moenet_native_draft() {
#ifdef _WIN32
    const char *mode=std::getenv("MOENET_CUDA_DRAFT");
    return mode && std::strcmp(mode,"native-q8")==0 && std::getenv("MOENET_COORDINATOR_PCI");
#else
    return false;
#endif
}
`;
const loads=[
  ['    if (!shard) tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);',
   '    const int skip_projection = ml.load_mtp && moenet_native_draft() ? TENSOR_SKIP : 0;\n    if (!shard) tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, skip_projection);'],
  ['    if (!shard) output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);',
   '    if (!shard) output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, skip_projection);'],
  ...['LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}',
      'LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}',
      'LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}'].map(s=>[s+', flags);',s+', flags | skip_projection);'])
];
const input=`    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));`;
const projected=`    ggml_tensor * x;
    if (moenet_native_draft()) {
        ggml_tensor * args[]={input->tokens, input->h};
        x = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1,
                args, 2, nullptr, 1, (void *) "moenet_q8_pair");
        res->add_input(std::move(input));
    } else {
${input.replace(/^    /gm,'        ').replace('auto * x =','x =')}
    }`;
const result='    res->t_embd = x;\n    res->t_logits = build_lora_mm(model.output, x);';
const edits=[
  ['bool moenet_compact();\n\nvoid llama_model_nemochonk::load_arch_tensors',enabled+'bool moenet_compact();\n\nvoid llama_model_nemochonk::load_arch_tensors'],
  ...loads,
  ['!model.layers[n_layer].nextn.eh_proj :','!(moenet_native_draft() ? model.layers[n_layer].nextn.shared_head_norm : model.layers[n_layer].nextn.eh_proj) :'],
  [input,projected],
  [result,`    res->t_embd = x;
    if (draft && moenet_native_draft()) {
        // Only predictions request an output. KV commits still use the
        // projection above but never compute the vocabulary.
        if (n_outputs==1 && n_tokens==1) {
            ggml_tensor * args[]={x};
            auto * pick=ggml_custom_4d(ctx0, GGML_TYPE_I32, 2, 1, 1, 1,
                    args, 1, nullptr, 1, (void *) "moenet_q8_pick");
            ggml_set_output(pick);
            ggml_build_forward_expand(gf,pick);
        }
        return;
    }
    res->t_logits = build_lora_mm(model.output, x);`]
];
export function cudaDraftGraph(source,undo=false){
  for(const [before,after] of edits) {
    if(!undo&&source.split(before).length!==2) throw Error('Unexpected CUDA draft anchor '+before);
    source=undo?source.replace(after,before):source.replace(before,after);
  }
  return source;
}
const ops=`int moenet_draft_width() noexcept;
void moenet_draft_project(int, cudaStream_t, const int *, const float *, void *, int);

static bool moenet_q8_pair_ok(const ggml_tensor * op) {
    const auto * ids=op->src[0], * h=op->src[1];
    return ids && h && ids->type==GGML_TYPE_I32 && h->type==GGML_TYPE_F32 &&
        op->type==GGML_TYPE_F32 && op->ne[0]==moenet_draft_width() && ggml_nrows(op)>=1 && ggml_nrows(op)<=256 &&
        ggml_nelements(ids)==ggml_nrows(op) && ggml_are_same_shape(h,op) &&
        ggml_is_contiguous(ids) && ggml_is_contiguous(h) && ggml_is_contiguous(op);
}
static bool moenet_q8_pick_ok(const ggml_tensor * op) {
    const auto * h=op->src[0];
    return h && !op->src[1] && h->type==GGML_TYPE_F32 && ggml_nelements(h)==moenet_draft_width() &&
        op->type==GGML_TYPE_I32 && ggml_nelements(op)==2 && ggml_is_contiguous(h) && ggml_is_contiguous(op);
}
static void moenet_q8_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool pair=dst->src[1]!=nullptr;
    GGML_ASSERT(pair ? moenet_q8_pair_ok(dst) : moenet_q8_pick_ok(dst));
    moenet_draft_project(ctx.device, ctx.stream(), pair ? (const int *)dst->src[0]->data : nullptr,
                          (const float *)dst->src[pair ? 1 : 0]->data, dst->data, (int)ggml_nrows(dst));
}

`;
const table='static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {\n';
const native=ops+table+`    { "moenet_q8_pair", moenet_q8_pair_ok, moenet_q8_forward },
    { "moenet_q8_pick", moenet_q8_pick_ok, moenet_q8_forward },
`;
const cmake=`
# Compile the Q8 kernels separately to avoid GGML's -use_fast_math.
if(WIN32 AND TARGET ggml-cuda)
    add_library(moenet-draft OBJECT "\${CMAKE_CURRENT_SOURCE_DIR}/../../../../../runtime/backend/cuda/draft/native.cu")
    if(MOENET_FLASH)
        target_compile_definitions(moenet-draft PRIVATE MOENET_FLASH=1)
    endif()
    set_target_properties(moenet-draft PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(moenet-draft PRIVATE --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=/EHsc,/Zc:preprocessor)
    target_sources(ggml-cuda PRIVATE $<TARGET_OBJECTS:moenet-draft>)
endif()
`;
// b13735 has instantiations for 4, 16, 32 and 64 heads, but not Flash's 8.
// The 4-head paths handle multiples of four without requiring 16-head MMA
// tiles. Reuse both for Flash (vector for <8 tokens, tiled for >=8).
export function flashIndexer(source) {
  const four='    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {';
  const end='    } else {\n        GGML_ABORT("fatal error");';
  const start=source.indexOf(four),stop=source.indexOf(end,start);
  if(start<0||stop<0) throw Error('Unexpected b13735 CUDA indexer dispatch');
  const eight=source.slice(start,stop).replaceAll('n_head == 4','n_head == 8').replaceAll(', 128, 4, k,',', 128, 8, k,');
  const only='neq1 != 16 && neq1 != 4',both='neq1 != 16 && neq1 != 8 && neq1 != 4';
  const clean=source.replace(eight+four,four).replace(both,only);
  if(createHash('sha256').update(clean).digest('hex')!=='27522c7a0c58f4f544e23f733f88d4fc77b9c72863c693319ce9617ee3a1c436')
    throw Error('Unexpected b13735 CUDA indexer source');
  return clean.replace(four,eight+four).replace(only,both);
}
export async function patchDraftCuda(root,flash=false) {
  const base=new URL('../ggml/src/ggml-cuda/',root);
  if(flash) {
    const file=new URL('lightning-indexer.cu',base);
    const old=await readFile(file,'utf8'),next=flashIndexer(old);
    if(old!==next) await writeFile(file,next);
  }
  for(const [file,hash,before,after] of [
    ['internal-ops.cu','e93a6216ff59b4e19f8f11150dca94d825db804370c562b6ffde6aed26d518e6',table,native],
    ['CMakeLists.txt','2ded7ecb6f9aecc42621724c8a134a6ce0a1804a0bec2b9d738a319b64f734bb','',cmake]
  ]){
    const url=new URL(file,base);
    const old=await readFile(url,'utf8');
    // Accept caches bearing the former Nano-only patch only if the clean
    // upstream file still passes the pinned SHA-256 below.
    const former=file==='internal-ops.cu'?
      after.replace('int moenet_draft_width() noexcept;\n','').replaceAll('moenet_draft_width()','3072'):
      after.replace(/    if\(MOENET_FLASH\)\n.*\n    endif\(\)\n/,'');
    // A parked build may still contain the 16-row input dispatch.
    // Undo only a known patch, then require the pristine upstream digest.
    const candidates=[after,former];
    if(file==='internal-ops.cu') for(const patch of [after,former])
      candidates.push(patch.replace('ggml_nrows(op)<=256','ggml_nrows(op)<=16'));
    const applied=candidates.find(patch=>old.includes(patch));
    const raw=applied?old.replace(applied,before):old;
    if(createHash('sha256').update(raw).digest('hex')!==hash) throw Error('Unexpected b13735 CUDA source '+file);
    const next=before?raw.replace(before,after):raw+after;
    if(old!==next) await writeFile(url,next);
  }
}
