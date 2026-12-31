import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {decoderProgram} from '../runtime/wan/cuda-coordinator.mjs';
import {checkPrefill,decoderPipelineLimit,openDecoder} from '../runtime/wan/decoder.mjs';

test('decoder admission reads the selected executable and launch rechecks legacy builds',async t=>{
  const flashBin=await mkdtemp(join(tmpdir(),'moenet-window-'));
  t.after(()=>rm(flashBin,{recursive:true,force:true}));
  const file=join(flashBin,decoderProgram());
  assert.equal(await decoderPipelineLimit(8,{flashBin}),16);
  await writeFile(file,'MOENET_PREFILL_WINDOW_1024');
  for(const rows of [8,16])
    assert.equal(await decoderPipelineLimit(rows,{flashBin}),1024/rows);
  await writeFile(file,'MOENET_PREFILL_WINDOW_2048');
  for(const rows of [8,16])
    assert.equal(await decoderPipelineLimit(rows,{flashBin}),128);
  await assert.rejects(decoderPipelineLimit(32,{flashBin}),/rows/);
  // The selected program was replaced after planning. Reject before spawning it.
  await writeFile(file,'MOENET_PIPELINE');
  assert.equal(await decoderPipelineLimit(16,{flashBin}),16);
  const pipe=(process.platform==='win32'?'\\\\.\\pipe\\':'/tmp/')+'moenet-'+'a'.repeat(32);
  for(const [marker,depth] of [['MOENET_PIPELINE',64],['MOENET_PREFILL_WINDOW_1024',65]]) {
    await writeFile(file,marker);
    const cluster={depth,bridge:{chain:true,pipe,key:'b'.repeat(32)}};
    await assert.rejects(openDecoder('model',1,cluster,'mtp',{},4096,{
      pipeline:depth,rows:16,strictDevice:'Vulkan0',flashBin,returnHead:true
    }),/extended prefill window/);
  }
});

test('extended prefill requires native confirmation, leaving legacy windows usable',()=>{
  for(const rows of [8,16]) {
    const pipeline=128,ready={batchRows:rows,pipeline,warmup:true};
    checkPrefill({...ready,pipeline:16},16,true,rows);
    for(const prefillWindowRows of [undefined,512,4096])
      assert.throws(()=>checkPrefill({...ready,prefillWindowRows},pipeline,true,rows),/extended prefill window/);
    const previous={...ready,pipeline:1024/rows,prefillWindowRows:1024};
    checkPrefill(previous,previous.pipeline,true,rows);
    if(rows===16) assert.throws(()=>checkPrefill({...previous,pipeline:65},65,true,rows),/extended prefill window/);
    checkPrefill({...ready,prefillWindowRows:rows*pipeline},pipeline,true,rows);
    assert.throws(()=>checkPrefill({...ready,pipeline:129,prefillWindowRows:2048},129,true,rows),/Pipeline depth/);
  }
});
