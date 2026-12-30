import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {flashIndexer} from '../runtime/wan/cuda-draft-graph.mjs';

test('Flash CUDA refuses a changed or incomplete indexer',()=>{
  assert.throws(()=>flashIndexer(''),/indexer dispatch/);
  assert.throws(()=>flashIndexer(
    '    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {\n'+
    '    } else {\n        GGML_ABORT("fatal error");'),/indexer source/);
});

const archive=fileURLToPath(new URL('../.cache/llama-src-b13735.tar.gz',import.meta.url));
test('Flash CUDA enables both eight-head paths and keeps every original dispatch',{
  skip:existsSync(archive)?false:'requires the pinned b13735 source archive'
},()=>{
  const stock=execFileSync('tar',['-xOf',archive,'llama.cpp-b13735/ggml/src/ggml-cuda/lightning-indexer.cu'],
    {encoding:'utf8',windowsHide:true});
  const patched=flashIndexer(stock);
  assert.equal(flashIndexer(patched),patched);
  assert.match(patched,/neq1 != 16 && neq1 != 8 && neq1 != 4/);
  assert.match(patched,/n_head == 8 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS/);
  assert.match(patched,/n_head == 8\) \{/);
  const cases=s=>s.split('\n').filter(line=>line.includes('LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_'));
  assert.deepEqual(cases(patched).filter(line=>!line.includes(', 128, 8, k,')),cases(stock));
  for(const kernel of ['tile','vec']){
    const rows=cases(patched).filter(line=>line.includes('kernel_'+kernel+', 128, 8, k,'));
    assert.equal(rows.length,9);
    assert.ok(rows.some(line=>line.includes('GGML_TYPE_F16)')));
  }
  assert.throws(()=>flashIndexer(patched.replace('kernel_vec, 128, 8,','kernel_vec, 128, 4,')),/indexer source/);
});
