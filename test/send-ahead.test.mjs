import test from 'node:test';
import assert from 'node:assert/strict';
import {aheadPattern,maxGpuDraft} from '../runtime/wan/context.mjs';
import {validate} from '../runtime/wan/decoder.mjs';
import {decoderChoice,experiment} from '../runtime/wan/gpu-experiment.mjs';
import {finishLedger} from '../runtime/wan/network.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {gpuHello,verifyGpuHello,validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {gpuLayout,gpuModel} from '../runtime/wan/gpu-model.mjs';
import {gpuDraftMode,gpuPlan} from '../tools/gpu-plan.mjs';
import {eog,trace} from './ahead-trace.mjs';

const pattern=name=>aheadPattern('ahead-'+name);
const check=({row,report,cap},name)=>{
  const stats=validate(row,'ahead-'+name,cap,maxGpuDraft);
  const net=finishLedger(structuredClone(report),row,1,true);
  assert.equal(net.discardedBatches,stats.sendAhead.discarded);
  return {stats,net};
};
const rights={always:()=>true,never:()=>false,third:i=>i%3!==0,fifth:i=>i%5!==4,runs:i=>(i>>3)%2===0};

test('the simulated pipe drains discarded replies before starting a new chain',()=>{
  const {submitted,row,report}=trace(pattern('1-4'),24,rights.never);
  // Only two batches fit the seven-guess window. A fixed queue depth of
  // four would submit the corrected chain before detecting the rejection.
  assert.deepEqual(submitted.slice(0,4),[2,2,4,4]);
  assert.equal(row.steps[1].discarded,1);
  assert.equal(submitted.length,report.calls-Math.ceil(row.promptTokens/16));
});

test('every pattern and every place of the first wrong guess passes the checks',()=>{
  for(const name of ['1-2','1-1','1-4','3-3','2-2','6-1','1-6'])
    for(const [kind,right] of Object.entries(rights)) for(const length of [2,3,5,31,48]) for(const stop of ['cap','eog']) {
      const {stats}=check(trace(pattern(name),length,right,{stop,cap:stop==='eog'?length+9:length}),name);
      if(kind==='always') assert.equal(stats.accepted,stats.drafted);
      if(kind==='never') assert.equal(stats.passes,length-1);
    }
});

test('the checks refuse a wrong batch, position, order or token',()=>{
  const fresh=()=>trace(pattern('1-2'),48,rights.fifth);
  assert.ok(fresh().row.steps.some(s=>s.discarded>0)&&fresh().row.steps.some(s=>s.ahead==='used'));
  const at=(steps,f)=>steps.findIndex((s,i)=>i>2&&i<steps.length-3&&f(s));
  const errors={
    'reply taken from the next batch':({row})=>{row.steps[at(row.steps,s=>s.ahead==='used')].batch++;},
    'thrown-away batch not counted':({row})=>{row.steps[at(row.steps,s=>s.discarded>0)].discarded--;},
    'rollback one row too short':({row,report})=>{report.groupPositions[row.steps[at(row.steps,s=>s.discarded>0)].batch-1]++;},
    'rollback one row too far':({row,report})=>{report.groupPositions[row.steps[at(row.steps,s=>s.discarded>0)].batch-1]--;},
    'thrown-away batch at a wrong position':({row,report})=>{report.groupPositions[row.steps[at(row.steps,s=>s.discarded>0)].batch-2]++;},
    'chain goes on after a wrong guess':({row})=>{const s=row.steps[at(row.steps,s=>s.accepted<s.draft)];s.committed--;},
    'wrong guess counted as right':({row})=>{const s=row.steps[at(row.steps,s=>s.accepted<s.draft)];s.accepted++;s.committed++;},
    'token changed':({row})=>{row.tokens[20]++;},
    'batch wider than the pattern':({row,report})=>{const s=row.steps[at(row.steps,s=>s.ahead==='used')];s.rows++;report.groupRows[s.batch-1]++;},
    'MTP rows not synchronized':({row})=>{row.syncRows--;},
    'reply left unread at the end':({row,report})=>{report.groupPositions.push(report.groupPositions.at(-1)+2);report.groupRows.push(2);report.calls++;report.workers[0].calls++;},
    'other pattern':({row})=>{row.pattern=[1,4];}
  };
  for(const [what,plant] of Object.entries(errors)) {
    const t=fresh();
    plant(t);
    assert.throws(()=>check(t,'1-2'),undefined,what);
  }
});

test('patterns fit the rollback window and need a negotiated session',()=>{
  assert.deepEqual(aheadPattern('ahead-1-4'),{first:1,next:4});
  assert.equal(aheadPattern('fixed-3'),null);
  assert.throws(()=>aheadPattern('ahead-4-4'),/unconfirmed/);
  assert.deepEqual(experiment('ahead'),{draftMode:'ahead'});
  assert.deepEqual(experiment('ahead-1-4'),{draftMode:'ahead',policy:'ahead-1-4'});
  assert.equal(decoderChoice('ahead'),'ahead-1-2');
  assert.equal(decoderChoice('ahead','fixed-3'),3);
  assert.throws(()=>decoderChoice('adaptive','ahead-1-2'),/Start the session/);
  assert.equal(gpuDraftMode(undefined),'adaptive');
  assert.throws(()=>gpuDraftMode('ahead',true,false),/upgraded worker/);
  assert.equal(gpuPlan(16384,2,'mxfp4',undefined,256,16,'ahead').maxDraft,maxGpuDraft);
});

test('a worker confirms rollback across batches in its ready frame',()=>{
  const owner={device:'Vulkan0',blocks:[3,4],strictGpu:true,context:4096,rows:16,maxDraft:7};
  const frame=flags=>{const b=Buffer.alloc(24);b.write('RDG3');b.writeUInt32LE(2,4);b.writeUInt32LE(4096,8);b.writeUInt32LE(flags,12);b.writeBigUInt64LE(1n,16);return b;};
  const plain=16<<8|7<<16;
  assert.ok(segmentReady(frame(plain),owner));
  assert.ok(segmentReady(frame(plain|4),{...owner,sendAhead:true}));
  assert.throws(()=>segmentReady(frame(plain),{...owner,sendAhead:true}),/Rebuild/);
  assert.throws(()=>segmentReady(frame(plain|4),owner),/Rebuild/);
});

test('the hello binds sending ahead to every owner and stays the same without it',()=>{
  const profile='mxfp4';
  const manifest={version:4,modelSha256:gpuModel(profile).sha256,spineSha256:'a'.repeat(64),
    banks:[0,1,2,3].map(i=>({sha256:String(i).repeat(64)}))};
  const plain=gpuLayout(2,profile).map((group,index)=>({...group,index,strictGpu:true,chain:true,compact:true,
    segment:true,device:index===2?'Vulkan1':'Vulkan0',rows:16,promptTokens:16384,context:32768,outputCap:4096,warmPrefix:16384,maxDraft:7}));
  const ahead=plain.map(o=>({...o,sendAhead:true}));
  const hello=gpuHello(manifest,ahead);
  verifyGpuHello(hello,manifest,ahead);
  assert.throws(()=>verifyGpuHello(hello,manifest,plain),/mismatch/);
  assert.throws(()=>verifyGpuHello(gpuHello(manifest,plain),manifest,ahead),/mismatch/);
  for(const i of [0,1,2]) assert.throws(()=>validateGroups(ahead.with(i,plain[i]),profile),/group/);
  for(const bad of [false,1,'yes']) assert.throws(()=>validateGroups(plain.map(o=>({...o,sendAhead:bad})),profile),/send-ahead/);
  assert.throws(()=>validateGroups(ahead.map(({maxDraft,...o})=>o),profile),/send-ahead/);
});

test('the plan counts three more rollback states, but not for native workers',()=>{
  const state=(draft,native)=>{
    const {sites}=gpuPlan(16384,2,'mxfp4',undefined,256,16,draft,false,native);
    return [sites.windows,...sites.linux.gpus].map(g=>g.targetStateBytes);
  };
  const plain=state('adaptive',[]),ahead=state('ahead',[]);
  const one=2343168+4*141888; // one recurrent block with seven rollback rows
  for(const [i,bytes] of ahead.entries()) {
    assert.ok(bytes>plain[i]);
    assert.equal((bytes-plain[i])%(3*one),0);
  }
  const native=[false,true,true];
  assert.deepEqual(state('ahead',native).slice(1),state('adaptive',native).slice(1));
});
