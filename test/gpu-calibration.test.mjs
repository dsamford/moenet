import test from 'node:test';
import assert from 'node:assert/strict';
import {promptLayerSample} from '../tools/gpu-report.mjs';
import {confirmPromptCosts,residentCosts} from '../tools/gpu-registration.mjs';
import {chooseAfterUnload,reviewResident} from '../tools/gpu-benchmark.mjs';

const split=[5,5,6,6,6],unit=[1,1.6,1.6,1.6,1.6];
const ids=['Vulkan0','Vulkan0','Vulkan3','Vulkan1','Vulkan2'];
const devices=ids.map((id,i)=>({id,worker:{backend:i?'hip':'cuda',arch:i?'gfx1201':'sm_120'},
  freeBytes:(i?31:24)*2**30,totalBytes:32*2**30,...(!i&&{layerMs:1})}));
const options={profile:'mxfp4',tokens:16384,outputCap:4096,draftMode:'adaptive',returnHead:true,devices,
  rows:16,layers:{localCards:1}};
function fixture() {
  const rows=16,n=64,series=f=>Array.from({length:n+1},(_,i)=>f(i));
  const sites=[[0],[1,2,3,4]].map((indices,site)=>{
    const columns={seq:series(i=>i+8),pos:series(i=>i*rows),rows:series(i=>i<n?rows:5)};
    const gpus=indices.map((index,k)=>{
      columns['service'+k+'Ms']=series(i=>i===0||i===n?555:unit[index]*split[index]);
      return {index,layers:split[index],device:ids[index]};
    });
    return {site,options:{rows,promptTokens:n*rows},gpus,batches:{omitted:0,columns}};
  });
  return {sites,complete:true,status:'ok'};
}

test('a legacy untimed peer can rebalance from prompt service times within a fixed native session',()=>{
  const p=chooseAfterUnload(options),sample=promptLayerSample(fixture());
  assert.deepEqual(p.layerCounts,split);
  assert.equal(p.policy,'equal-stage-speed');
  const measured=residentCosts(p,sample,16,1);
  assert.ok(measured.every((x,i)=>Math.abs(x-unit[i])<1e-9));
  const timed={...options,devices:devices.map((d,i)=>({...d,layerMs:measured[i]}))};
  const review=reviewResident(timed,p);
  assert.equal(review.reason,'balance');
  assert.deepEqual(review.to,[8,5,5,5,5]);
  const next=chooseAfterUnload(timed);
  assert.deepEqual(next.layerCounts,review.to);
  assert.equal(reviewResident(timed,next).reload,false);
  assert.equal(residentCosts(next,sample,16,1),undefined);
  assert.equal(residentCosts(p,sample,8,1),undefined);
  for(const change of [x=>x.devices.reverse(),x=>x.devices[1].layerMs=1,
    x=>x.devices[0].worker.backend='vulkan',x=>x.layerCounts[1]++,x=>x.devices.pop()]){
    const copy=structuredClone(p);
    change(copy);
    assert.equal(residentCosts(copy,sample,16,1),undefined);
  }
});

test('ignore short, incomplete, misaligned or nonphysical samples',()=>{
  for(const change of [r=>r.complete=false,r=>r.status='failed',(_,s)=>s.batches.omitted=1,
    (_,s)=>s.batches.columns.service0Ms[1]=Infinity,(_,s)=>s.batches.columns.service0Ms.length=63,
    (_,s)=>s.batches.columns.pos[1]++,(_,s)=>s.batches.columns.seq[0]++,(_,s)=>s.gpus[0].layers=0,
    r=>r.sites[0].options.promptTokens=16,(_,s)=>s.batches.columns.rows[0]=8]){
    const report=fixture();
    change(report,report.sites[1]);
    assert.equal(promptLayerSample(report),undefined);
  }
});

test('Automatic corrects a repeatable prefill error without a fixed cut or a VRAM override',()=>{
  const timed={...options,devices:devices.map(d=>({...d,layerMs:1.6}))};
  const plan=chooseAfterUnload(timed),sample=promptLayerSample(fixture());
  assert.equal(plan.policy,'all-layer-ms');
  assert.deepEqual(plan.layerCounts,split);
  const first=confirmPromptCosts(plan,sample,16);
  assert.equal(first.costs,undefined);
  const {costs}=confirmPromptCosts(plan,sample,16,first.pending);
  assert.ok(costs.every((v,i)=>Math.abs(v-unit[i])<1e-9));
  const adjusted={...timed,devices:timed.devices.map((d,i)=>({...d,layerMs:costs[i]}))};
  assert.deepEqual(reviewResident(adjusted,plan).to,[8,5,5,5,5]);
  assert.equal(reviewResident(adjusted,chooseAfterUnload(adjusted)).reload,false);
  assert.deepEqual(plan.devices.map(d=>d.layerMs),devices.map(()=>1.6));
});

test('prompt confirmation is scoped to the same placement, phase and stable devices',()=>{
  const timed={...options,devices:devices.map(d=>({...d,layerMs:1.6}))};
  const plan=chooseAfterUnload(timed),sample=promptLayerSample(fixture());
  const {pending}=confirmPromptCosts(plan,sample,16);
  const noisy=structuredClone(sample);
  noisy.devices[1].layerMs=3;
  assert.equal(confirmPromptCosts(plan,noisy,16,pending).costs[1],1.6);
  for(const value of [0.65,1.38,1.59,2.1]) {
    noisy.devices[0].layerMs=value;
    assert.equal(confirmPromptCosts(plan,noisy,16,pending).costs,undefined);
  }
  assert.equal(confirmPromptCosts(chooseAfterUnload(timed),sample,16,pending).costs,undefined);
  for(const args of [[plan,sample,8],[plan,undefined,16],[{...plan,policy:'resident-experts'},sample,16],
     [{...plan,expertMoves:[{}]},sample,16],[plan,{...sample,devices:sample.devices.slice(1)},16]])
    assert.deepEqual(confirmPromptCosts(...args,pending),{});
});
