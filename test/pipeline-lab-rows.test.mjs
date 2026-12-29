import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {checkPromptRows,labDecoderEnvironment,labSite} from '../tools/pipeline-lab/batches.mjs';

const config=site=>JSON.parse(readFileSync(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));

test('lab workers agree with the decoder on prompt rows and pipeline depth',()=>{
  for(const options of [
    {rows:8,depth:5,context:4096},
    {rows:16,depth:1,context:8192,tokens:4096},
    {rows:8,depth:16,tokens:32768},
    {rows:16,depth:16,tokens:32768}
  ]) {
    const {rows,depth}=options;
    const windows=labSite(config('windows'),options),linux=labSite(config('linux'),options);
    assert.deepEqual(windows.owners,linux.owners);
    validateGroups(windows.owners,windows.profile);
    for(const owner of [...windows.workers,...linux.workers]) {
      assert.equal(owner.rows,rows===8?undefined:rows);
      assert.equal(owner.depth,depth<=8?undefined:depth);
      assert.equal(owner.context,windows.context);
    }
    const env=labDecoderEnvironment('Vulkan0',windows.owners[0],depth);
    assert.equal(env.MOENET_GPU_ROWS,rows===8?undefined:'16');
    assert.equal(env.MOENET_PIPELINE,String(depth));
    assert.equal(env.MOENET_CONTEXT,String(windows.context));
  }
});

test('lab rejects unsupported context and batch combinations before launching',()=>{
  const site=options=>labSite(config('windows'),options);
  assert.throws(()=>site({rows:16,depth:1,context:1048576}),/allows 8/);
  assert.throws(()=>site({rows:16,depth:17}),/depth/);
  assert.throws(()=>site({rows:16,tokens:4096,context:4096}),/fit/);
});

test('lab verifies actual prefill widths, including the partial tile, before reporting timings',()=>{
  checkPromptRows([16,16,3,4,1],35,16);
  checkPromptRows([6,4,1],6,8);
  assert.throws(()=>checkPromptRows([8,8,8,8],32,16),/position 0/);
  assert.throws(()=>checkPromptRows([16,16,4],35,16),/position 32/);
});
