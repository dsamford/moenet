// A layer's required normalization tensor exists exactly when the compact
// loader kept its trunk weights. Intervening dense layers also own state.
const anchor='    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer';
// Accept the exact pre-pipeline filter when rebuilding a cached source tree.
const previous=`        res.attn = [this](uint32_t il) {
            return il < hparams.n_layer() && layers[il].attn_norm && !hparams.is_recr(il);
        };
        res.recr = [this](uint32_t il) {
            return il < hparams.n_layer() && layers[il].attn_norm && hparams.is_recr(il);
        };`;
const current=`        // Split contexts share the same model. Capture their layer ranges
        // now, before another graph changes the process-wide selector.
        const uint32_t first = moenet_tail() ? moenet_span_end(3) + 1 : 0;
        const uint32_t end = moenet_head() ? 3 : hparams.n_layer();
        const auto local = [this, first, end](uint32_t il) {
            return first <= il && il < end && layers[il].attn_norm;
        };
        res.attn = [this, local](uint32_t il) { return local(il) && !hparams.is_recr(il); };
        res.recr = [this, local](uint32_t il) { return local(il) && hparams.is_recr(il); };`;
const filter=`    // MOENET_LOCAL_STATE
    if (moenet_compact() && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
${current}
        // Hybrid memory still needs the KV position map even with zero
        // local attention layers. Only the optional indexer may be omitted.
        if (res.idx) {
            res.idx = nullptr;
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                if (res.attn(il)) { res.idx = res.attn; break; }
            }
        }
    }

`;
export function localState(source,undo=false) {
  if(source.split(anchor).length!==2) throw Error('Unexpected Nano memory layer hook');
  const clean=source.replace(filter+anchor,anchor).replace(filter.replace(current,previous)+anchor,anchor);
  if(clean.includes('MOENET_LOCAL_STATE')) throw Error('Unexpected previous layer filter');
  return undo?clean:clean.replace(anchor,filter+anchor);
}
