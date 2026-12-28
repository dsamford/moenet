// Reversible edits for the pinned graph. Keep global indices for memory.
export function segmentGraph(source,undo=false) {
  // A worker or the tail of a split coordinator takes residuals, never an
  // embedding input. The head of a split coordinator ends at the first span.
  // An unused embedding would register a setter for an unallocated tensor.
  const embedding='auto * x = build_inp_embd(model.tok_embd);';
  const repeat='auto * streams = ggml_repeat_4d(';
  // Existing build trees may still carry the worker-only graph. Undo its
  // exact insertions before patch.mjs verifies the original b13735 hash.
  const legacy=undo&&source.includes('auto * x = moenet_worker() ? nullptr : build_inp_embd(model.tok_embd);');
  const fed=legacy?'moenet_worker()':'moenet_fed()';
  const cut=legacy?'moenet_worker()':'moenet_cut()';
  for(const original of [embedding,repeat]) {
    const guarded=original.replace(' = ',` = ${fed} ? nullptr : `);
    source=undo?source.replace(guarded,original):source.replace(original,guarded);
  }
  const phases=legacy?'':`bool moenet_fed();
bool moenet_cut();
bool moenet_head();
bool moenet_tail();
`;
  const declarations=`
bool moenet_worker();
${phases}bool moenet_outside(int);
int moenet_span_end(int);
ggml_tensor *moenet_segment_input(ggml_context *,int,ggml_tensor **,int);
ggml_tensor *moenet_segment_output(ggml_context *,ggml_tensor *);
ggml_tensor *moenet_remote_span(ggml_context *,int,ggml_tensor *);
`;
  const early=`    if (!draft && ${cut}) {
        res->t_embd = moenet_segment_output(ctx0, build_trunk(inp));
        return;
    }
`;
  const entry=`    if (${fed}) {
        auto * rs = inp->get_recr();
        auto * att = inp->get_attn();
        ggml_tensor * args[] = {rs->s_copy, att->get_k_idxs(), att->get_v_idxs(), rs->rep_n, rs->rep_cols};
        streams = moenet_segment_input(ctx0, n_tokens, args, rs->has_rep ? 5 : 3);
    }
`;
  const dispatch=legacy?'streams = moenet_remote_span(ctx0, il, streams);':`if (moenet_head()) return streams;
            if (!moenet_tail()) streams = moenet_remote_span(ctx0, il, streams);`;
  const skip=`        if (moenet_outside(il)) continue;
        const int remote_end = moenet_span_end(il);
        if (remote_end >= 0) {
            ${dispatch}
            il = remote_end;
            continue;
        }
`;
  const edits=[
    ['    auto * x = moenet_fed() ? nullptr : build_inp_embd(model.tok_embd);',`    if (moenet_span_end(3) >= 0) {
        // The hybrid input setter always writes KV indices. All normal
        // attention layers can be remote on the compact coordinator.
        ggml_build_forward_expand(gf, inp->get_attn()->get_k_idxs());
        ggml_build_forward_expand(gf, inp->get_attn()->get_v_idxs());
    }
`],
    ['void llama_model_nemochonk::load_arch_hparams',declarations],
    ['    auto * ids = build_inp_out_ids();',early],
    ['    auto read = [&](ggml_tensor * weights',entry],
    ['        const auto & l = model.layers[il];',skip],
    ['    return read(model.hc_head_read, model.output_norm, -1);','    if (moenet_worker()) return streams;\n']
  ];
  for(const [anchor,insert] of edits) {
    if(undo&&anchor.includes('build_inp_embd')) {
      source=source.replace(insert+'    '+embedding,'    '+embedding);
      continue;
    }
    if(!source.includes(anchor)) throw Error('Unknown Nano segment anchor '+anchor);
    source=undo?source.replace(insert+anchor,anchor):source.replace(anchor,insert+anchor);
  }
  return source;
}
