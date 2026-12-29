import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {gpuHello,verifyGpuHello,validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {gpuLayout,gpuModel} from '../runtime/wan/gpu-model.mjs';
import {nativeEnvironment} from '../runtime/wan/gpu-env.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {launch,workerArguments} from '../runtime/wan/transport.mjs';

const profile='mxfp4';
const manifest={version:4,modelSha256:gpuModel(profile).sha256,spineSha256:'a'.repeat(64),
  banks:[0,1,2,3].map(i=>({sha256:String(i).repeat(64)}))};
const fixed=gpuLayout(2,profile).map((group,index)=>({...group,index,strictGpu:true,chain:true,compact:true,
  segment:true,device:index===2?'Vulkan1':'Vulkan0',rows:16,promptTokens:16384,context:32768,
  outputCap:4096,warmPrefix:16384}));
const adaptive=fixed.map(o=>({...o,maxDraft:7}));

test('GPU hello binds rollback to every owner and keeps fixed mode compatible with alpha.9',()=>{
  const legacy=gpuHello(manifest,fixed);
  const roles=fixed.map(o=>[o.index,o.segments,o.blocks,o.device,o.promptTokens]);
  roles.push([4096,16384]);
  assert.deepEqual(legacy.subarray(56,88),createHash('sha256').update(JSON.stringify(roles)).digest());
  verifyGpuHello(legacy,manifest,fixed.map(o=>({...o,maxDraft:3})));
  const deep=gpuHello(manifest,adaptive);
  verifyGpuHello(deep,manifest,adaptive);
  assert.throws(()=>verifyGpuHello(deep,manifest,fixed),/mismatch/);
  assert.throws(()=>verifyGpuHello(legacy,manifest,adaptive),/mismatch/);
  for(const i of [0,1,2]) assert.throws(()=>validateGroups(adaptive.with(i,fixed[i]),profile),/group/);
  for(const maxDraft of [null,'7',0,1,4,6,8,16,true])
    assert.throws(()=>validateGroups(fixed.map(o=>({...o,maxDraft})),profile),/rollback/);
});

test('the full-window warm-up reserves 40 positions for seven drafts and 16 for three',()=>{
  const full=(owners,reserve)=>owners.map(o=>({...o,rows:8,outputCap:16,context:1048576,
    promptTokens:1048560,warmPrefix:1048576-reserve}));
  validateGroups(full(fixed,16),profile);
  validateGroups(full(adaptive,40),profile);
  assert.throws(()=>validateGroups(full(adaptive,39),profile),/warm-up/);
  assert.throws(()=>launch(full(adaptive,39)[0],'part-0',2),/warm-up/);
  assert.throws(()=>workerArguments({...adaptive[0],strictGpu:false},'part-0',2),/strict GPU/);
});

function frame(owner,drafts) {
  const ready=Buffer.alloc(24);
  ready.write('RDG3');
  ready.writeUInt32LE(owner.blocks.length,4);
  ready.writeUInt32LE(owner.context,8);
  ready[13]=owner.rows===16?16:0;
  ready[14]=drafts;
  ready.writeBigUInt64LE(1024n,16);
  return ready;
}

test('RDG3 confirms the native rollback window independently of prefill width',()=>{
  for(const rows of [8,16]) {
    const owner={...adaptive[0],rows};
    for(const stale of [0,3,4,6,8,16])
      assert.throws(()=>segmentReady(frame(owner,stale),owner),/rollback window/);
    const ready=frame(owner,7);
    assert.equal(segmentReady(ready,owner).cacheBytes,1024);
    assert.throws(()=>segmentReady(ready,{...fixed[0],rows}),/rollback window/);
    ready[15]=1;
    assert.throws(()=>segmentReady(ready,owner),/Rebuild/);
  }
});

test('only negotiated workers inherit a deep window and stale workers fail before inference',async t=>{
  const inherited={MOENET_GPU_DRAFTS:'7',moenet_gpu_drafts:'7'};
  for(const device of ['Vulkan0',undefined])
    assert.deepEqual(nativeEnvironment(device,inherited),nativeEnvironment(device,{}));
  t.mock.method(console,'error',()=>{});
  let child,env;
  t.mock.method(childProcess,'spawn',(_exe,_args,options)=>{
    env=options.env;
    const proc=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()});
    proc.stdin.on('finish',()=>{proc.stderr.end();proc.emit('close');});
    return child=proc;
  });
  for(const [owner,flag,ok] of [[fixed[0],0,true],[adaptive[0],0,false],[adaptive[0],7,true]]) {
    const worker=launch(owner,'part-0',2);
    try {
      assert.equal(env.MOENET_GPU_DRAFTS,owner.maxDraft===7?'7':undefined);
      assert.equal(env.MOENET_GPU_ROWS,'16');
      assert.equal(env.MOENET_WARM_PREFIX,'16384');
      child.stdout.end(frame(owner,flag));
      if(ok) await worker.ready();
      else await assert.rejects(worker.ready(),/W0 .*rollback window/);
    } finally {await worker.close();}
  }
});
