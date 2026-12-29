// Prune the in-memory GGUF index before llama.cpp records model statistics
// or creates any tensors. Do not relax the loader's normal full-count check:
// every remaining entry must still be consumed. Original file offsets stay
// valid, and init_mappings counts only the retained entries for progress.
const hparams='void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {';
const selected=`bool moenet_partial_shard();
bool moenet_skip_tensor(const char *);
${hparams}
    if (!ml.load_mtp && moenet_partial_shard()) {
        for (auto it = ml.weights_map.begin(); it != ml.weights_map.end();) {
            if (!moenet_skip_tensor(it->first.c_str())) {
                ++it;
                continue;
            }
            ml.n_bytes -= ggml_nbytes(it->second.tensor);
            ml.n_elements -= ggml_nelements(it->second.tensor);
            --ml.n_tensors;
            it = ml.weights_map.erase(it);
        }
        if (ml.n_tensors <= 0 || ml.n_tensors != int(ml.weights_map.size())) {
            throw std::runtime_error("invalid V4 shard tensor count");
        }
    }`;
export function sliceWeights(source,undo=false) {
  const clean=source.replace(selected,hparams);
  if(clean.split(hparams).length!==2 || clean.includes('moenet_partial_shard'))
    throw Error('Unexpected Nano shard filter');
  return undo?clean:clean.replace(hparams,selected);
}

// Keep global layer numbers, hybrid memory geometry and the separate MTP file.
export function compactLoader(source,undo=false) {
  // These two changes are reversible separately for pre-return caches.
  // The MTP model retains all of its own tensors and graph.
  const oldHead='    if (!nf.trunk && !shard) {';
  const newHead='    if (!nf.trunk && (!shard || moenet_normalizes()) && !(compact && moenet_project_only())) {';
  const oldGuard=' : (!model.output_norm && !(moenet_worker() && moenet_compact()))) {';
  const newGuard=' : (!model.output_norm && !(moenet_worker() && moenet_compact()) && !moenet_project_only())) {';
  if(undo) source=source.replace(newHead,oldHead).replace(newGuard,oldGuard);
  const edits=[
    ['void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {',
     'bool moenet_compact();\n\nvoid llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {'],
    ['    tok_embd     = create_tensor(', '    const bool compact = moenet_compact() && !ml.load_mtp;\n    const bool shard = compact && moenet_worker();\n    if (!shard) tok_embd     = create_tensor('],
    ['    output       = create_tensor(', '    if (!shard) output       = create_tensor('],
    ['    const auto nf = nextn_flags(ml);','    auto nf = nextn_flags(ml);\n    if (shard) nf.trunk = 0;'],
    ['    if (!nf.trunk) {',oldHead],
    ['        auto & l = layers[i];',`        if (shard && i >= n_layer) continue;
        if (compact && i < n_layer) {
            if (moenet_outside(i)) continue;
            const int last = moenet_span_end(i);
            if (last >= 0) { i = last; continue; }
        }
        auto & l = layers[i];`],
    [' : !model.output_norm) {',oldGuard]
  ];
  for(const [before,after] of edits) {
    if(!undo&&!source.includes(before)) throw Error('Missing compact loader anchor '+before);
    source=undo?source.replace(after,before):source.replace(before,after);
  }
  return undo ? source : source.replace(oldHead,newHead).replace(oldGuard,newGuard);
}
