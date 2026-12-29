import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {segmentGraph} from '../runtime/wan/segment-graph.mjs';
import {localState} from '../runtime/wan/local-state.mjs';

const memory='    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer';
const original=[
  'void llama_model_nemochonk::load_arch_hparams',
  memory,
  '    auto * ids = build_inp_out_ids();',
  '    auto * x = build_inp_embd(model.tok_embd);',
  '    auto * streams = ggml_repeat_4d(',
  '    auto read = [&](ggml_tensor * weights',
  '        const auto & l = model.layers[il];',
  '    return read(model.hc_head_read, model.output_norm, -1);'
].join('\n');
const decoder=readFileSync(new URL('../runtime/wan/decode.cpp',import.meta.url),'utf8');

test('a cached pre-pipeline graph upgrades to the same source as a fresh extraction',()=>{
  const fresh=localState(segmentGraph(original));
  // Only the pre-pipeline cache differs here. Keep the shared b13735 anchors.
  const previous=fresh
    .replace(/bool moenet_fed\(\);\n[\s\S]*?bool moenet_tail\(\);\n/,'')
    .replaceAll('moenet_fed()','moenet_worker()')
    .replaceAll('moenet_cut()','moenet_worker()')
    .replace('            if (moenet_head()) return streams;\n            if (!moenet_tail()) ','            ')
    .replace(/        \/\/ Split contexts[\s\S]*?(?=        \/\/ Hybrid memory)/,[
      '        res.attn = [this](uint32_t il) {',
      '            return il < hparams.n_layer() && layers[il].attn_norm && !hparams.is_recr(il);',
      '        };',
      '        res.recr = [this](uint32_t il) {',
      '            return il < hparams.n_layer() && layers[il].attn_norm && hparams.is_recr(il);',
      '        };',''
    ].join('\n'));
  assert.doesNotMatch(previous,/moenet_(fed|cut|head|tail)\(/);
  for(const input of [original,previous,fresh]) {
    const clean=segmentGraph(localState(input,true),true);
    assert.equal(clean,original);
    assert.equal(localState(segmentGraph(clean)),fresh);
  }
  assert.throws(()=>localState(previous.replace('layers[il].attn_norm','true'),true),/Unexpected previous layer filter/);
});

test('the two target contexts capture disjoint layer ranges and leave MTP alone',()=>{
  const filtered=localState(memory);
  assert.match(filtered,/moenet_compact\(\) && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP/);
  assert.match(filtered,/first = moenet_tail\(\) \? moenet_span_end\(3\) \+ 1 : 0;/);
  assert.match(filtered,/end = moenet_head\(\) \? 3 : hparams.n_layer\(\);/);
  assert.match(filtered,/\[this, first, end\]\(uint32_t il\) \{\s+return first <= il && il < end && layers\[il\]\.attn_norm;/);
  assert.match(filtered,/res.attn = \[this, local\].*return local\(il\) && !hparams.is_recr\(il\)/);
  assert.match(filtered,/res.recr = \[this, local\].*return local\(il\) && hparams.is_recr\(il\)/);
});

test('the final worker normalizes once and the split coordinator consumes all hidden rows',()=>{
  const patched=segmentGraph(original);
  assert.match(patched,/moenet_segment_input\([^;]+;\s+if \(moenet_project_only\(\)\) return streams;/);
  assert.match(patched,/if \(moenet_worker\(\) && !moenet_normalizes\(\)\) return streams;\s+return read\(model.hc_head_read, model.output_norm, -1\);/);
  // Accept the previous cached graph, whose worker always returned three streams.
  const legacy=patched.replace('bool moenet_normalizes();\nbool moenet_project_only();\n','')
    .replace('        if (moenet_project_only()) return streams;\n','')
    .replace('moenet_worker() && !moenet_normalizes()', 'moenet_worker()');
  assert.equal(segmentGraph(legacy,true),original);
});

test('native readiness totals both target caches and confirms warm-up after it finishes',()=>{
  assert.match(decoder,/target_cache=moenet_cache_bytes\(ctx.get\(\)\)\+\(split\?moenet_cache_bytes\(split->ctx.get\(\)\):0\);/);
  assert.ok(decoder.includes(String.raw`\"cacheBytes\":"<<target_cache`));
  assert.ok(decoder.includes(String.raw`\"headCacheBytes\":"<<(head?moenet_cache_bytes(head->ctx.get()):0)`));
  assert.match(decoder,/if\(warmup\) engine.warm\([\s\S]*?\\"warmup\\":"<<\(warmup\?"true":"false"\)/);
});
