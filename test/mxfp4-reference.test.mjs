import test from 'node:test';
import assert from 'node:assert/strict';
import {cpuProfile} from '../runtime/wan/native-profile.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {profiles} from '../runtime/wan/network.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {collectReference,main} from '../tools/mxfp4-reference.mjs';
import {controlIdentity,stageFixture,validateControl} from '../tools/native-long.mjs';

const engine=Object.fromEntries(['moenet-decode.exe','llama.dll','moenet-cpu.dll','ggml.dll','ggml-base.dll']
  .map(name=>[name,'a'.repeat(64)]));
const fixture=await stageFixture(4096);
const {context,cap,promptTokens}=fixture;
const model=gpuModel('mxfp4');
const identity=controlIdentity(1,context,engine,fixture,model.sha256);

// Synthetic CPU responses exercise the generator without loading weights.
function decoder(patch={}) {
  const hash='b'.repeat(64);
  return {
    cacheBytes:1024,headCacheBytes:512,cpuProfile,
    async run(...args) {
      assert.deepEqual(args,['check',cap,0,profiles.loopback]);
      return {k:0,promptTokens,tokens:Array(cap).fill(42),text:'fixture',
        logitHashes:Array(cap).fill(hash),stop:'cap',drafted:0,accepted:0,trimmed:0,
        prefixes:Array.from({length:promptTokens/64},(_,i)=>[64*(i+1),42,hash]),...patch};
    }
  };
}

test('MXFP4 CPU reports preserve the stage, exact model and sidecar identities',async()=>{
  const report=JSON.parse(JSON.stringify(await collectReference(decoder(),fixture,identity)));
  assert.equal(report.device,'CPU');
  assert.equal(report.stage,promptTokens);
  assert.equal(report.threads,1);
  assert.equal(report.context,context);
  assert.equal(report.cap,cap);
  assert.deepEqual(report.inputs,fixture.inputs);
  assert.equal(report.identity.modelSha256,model.sha256);
  assert.equal(report.identity.mtpSha256,mtp.sha256);
  assert.equal(validateControl(report,identity),report.local);
  const old=controlIdentity(1,context,engine,fixture);
  assert.equal(old.modelSha256,gpuModel('iq2').sha256);
  assert.throws(()=>validateControl(report,old),/incompatible/);
  assert.equal(controlIdentity(1,context,engine,null,model.sha256).modelSha256,model.sha256);
  assert.throws(()=>controlIdentity(1,context,engine,fixture,'mxfp4'),/model identity/);
});

test('stale weights, speculative answers and incomplete prefill cannot become controls',async()=>{
  for(const bad of [{modelSha256:gpuModel('iq2').sha256},{mtpSha256:'0'.repeat(64)}])
    await assert.rejects(collectReference(decoder(),fixture,{...identity,...bad}),/incompatible/);
  for(const patch of [{k:3},{accepted:1},{tokens:[]},{stop:'eog'},{prefixes:[]}])
    await assert.rejects(collectReference(decoder(patch),fixture,identity),/Incomplete/);
});

test('CPU reference CLI rejects invalid requests before loading a model',async()=>{
  const paths=['--model','missing.gguf','--head','missing-head.gguf','--out','test.json'];
  await assert.rejects(main([]),/--model/);
  await assert.rejects(main([...paths,'--threads','3']),/--threads/);
  await assert.rejects(main([...paths,'--tokens','2048']),/--stage/);
});
