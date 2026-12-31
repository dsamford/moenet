import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {RunRecorder,packParts} from '../runtime/wan/run-report.mjs';
import {phaseSamples} from '../runtime/wan/phase-samples.mjs';
import {RunReporter,combineParts,readReport,render} from '../tools/gpu-report.mjs';

// Use the real recorder and column positions, including restarted decoder
// batch numbers and nonzero sequence offsets in a resident request.
const hash='c'.repeat(64);
function record(rec,{flash=false,full=false,ahead=false}={}) {
  const {site}=rec,indices=[[0],[1,2,3],[4]][site];
  const rows=flash?8:16,width=flash?4:5,promptTokens=3*rows+width;
  const layerCounts=flash?[7,7,7,7,8]:[8,5,5,5,5];
  rec.begin();
  rec.set({rows,profile:flash?'flash-mxfp4':'mxfp4',returnMode:full?'full':'head',layerCounts,
    promptTokens:site&&flash?undefined:promptTokens,pipeline:12,maxDraft:7});
  rec.software={modelSha256:hash};
  for(const [slot,index] of indices.entries()) {
    const layers=layerCounts[index],firstLayer=1+layerCounts.slice(0,index).reduce((a,b)=>a+b,0);
    rec.gpu(index,{device:'Vulkan'+slot,backend:site?'hip':'cuda',arch:site?'gfx1201':'sm_120',path:'matrix',
      layers,firstLayer,lastLayer:firstLayer+layers-1});
  }
  const batch=(pos,n,ms)=>{
    const seq=41+rec.batches.length;
    const workers=indices.map(index=>{
      rec.line(index,'MOENET_GPU_SEGMENT '+[seq,pos,n,ms+index-0.25].join(' '));
      return {index,serviceMs:ms+index,queueMs:2000,idleMs:3000};
    });
    rec.batch({seq,pos,rows:n,at:performance.now(),workers,heldMs:8000,replyMs:9000,localMs:7000});
  };
  for(const [i,ms] of [500,5,6].entries()) batch(i*rows,rows,ms);
  batch(3*rows,width,900); // partial prompt, same width as verification
  const rounds=[];
  for(const [i,ms] of [80,4,2,3,7,1].entries()) {
    const pos=promptTokens+i,n=i%2?width-1:width;
    if(ahead&&i===2) batch(pos+1,width,1000); // abandoned after a rejection
    batch(pos,n,ms);
    rounds.push({draft:n-1,committed:1,accepted:0,trimmed:n-1,
      ...(ahead&&{batch:rec.batches.length,ahead:i===2?2:1,discarded:Number(i===2)})});
  }
  return site?{}:{rounds,result:{promptTokens,outputTokens:1+rounds.length}};
}

function fixture(opts) {
  return combineParts([0,1,2].map(site=>{
    const rec=new RunRecorder({site,role:site?'worker':'coordinator',id:'0123456789abcdef'});
    return rec.finish('ok',record(rec,opts));
  }));
}

test('Nano and Flash separate verified widths, partial prompts, worker service and native times',()=>{
  for(const flash of [false,true]) {
    const r=fixture({flash}),s=phaseSamples(r),width=flash?4:5;
    assert.match(render(r),/Placement observations in ms/);
    assert.equal(s.model,flash?'flash':'nano');
    assert.equal(s.modelSha256,hash);
    assert.deepEqual(s.devices.map(d=>d.site),[0,1,1,1,2]);
    assert.equal(s.devices[2].arch,'gfx1201');
    assert.equal(s.devices[0].backend,'cuda');
    for(const [i,d] of s.devices.entries()) {
      assert.equal(d.tail,i===4);
      assert.equal(d.coordinator,i===0);
      assert.deepEqual(d.prefill,[{rows:flash?8:16,batches:3,serviceMs:6+i,dispatchMs:.25,gpuMs:5.75+i}]);
      assert.deepEqual(d.generation,[{rows:width-1,batches:3,serviceMs:3+i,dispatchMs:.25,gpuMs:2.75+i},
        {rows:width,batches:3,serviceMs:7+i,dispatchMs:.25,gpuMs:6.75+i}]);
    }
    assert.equal(phaseSamples(r,{minBatches:4}),undefined);
  }
  assert.ok(phaseSamples(fixture({full:true})).devices.every(d=>!d.tail));
  assert.deepEqual(phaseSamples(fixture({ahead:true})),phaseSamples(fixture()));
});

test('frames computed as one batch count once, with both widths, and never as a time of their own width',()=>{
  const plain=fixture(),parts=[0,1,2].map(site=>{
    const indices=[0,1,4],rec=new RunRecorder({site,role:site?'worker':'coordinator',id:'0123456789abcdef'}),end=record(rec);
    // The second card of site 1 computed the first two prompt frames together, the
    // last one all three.
    if(site===1) rec.line(2,'MOENET_GPU_BATCH 41 2 32 9.5 8.25 0.75 3');
    if(site===2) rec.line(4,'MOENET_GPU_BATCH 41 3 48 12 11 0.000 0.5');
    for(const bad of ['41 1 16 5 5 0 0','41 65 1040 5 5 0 0','41 2 32 5','x 2 32 5 5 0 0']) rec.line(indices[site],'MOENET_GPU_BATCH '+bad);
    return rec.finish('ok',end);
  });
  const c=parts[1].batches.columns;
  assert.deepEqual(c.execution1.slice(0,4),[41,41,null,null]);
  assert.deepEqual(c.frames1.slice(0,3),[2,2,null]);
  assert.deepEqual(c.computeRows1.slice(0,3),[32,32,null]);
  assert.deepEqual(['execution','decode','gather','backlog'].map(k=>c[k+'1Ms'].slice(0,3)),[9.5,8.25,.75,3].map(x=>[x,null,null]));
  assert.equal(c.execution0,undefined);
  const report=readReport(JSON.stringify(combineParts(parts))),{devices}=phaseSamples(report,{minBatches:1});
  const old=phaseSamples(plain,{minBatches:1}).devices;
  for(const i of [0,1,3]) assert.deepEqual(devices[i],old[i]);
  const run={phase:'prefill',rows:16,executions:1};
  assert.deepEqual(devices[2].executions,[{...run,computeRows:32,frames:2,runMs:9.5,decodeMs:8.25,gatherMs:.75,backlogMs:3}]);
  assert.deepEqual(devices[4].executions,[{...run,computeRows:48,frames:3,runMs:12,decodeMs:11,gatherMs:0,backlogMs:.5}]);
  // One prompt frame was left on its own, and none on the last card.
  assert.deepEqual([devices[2].prefill.map(p=>[p.rows,p.batches,p.serviceMs]),devices[4].prefill],[[[16,1,8]],[]]);
  assert.deepEqual([devices[2].generation,devices[4].generation],[old[2].generation,old[4].generation]);
  assert.deepEqual(phaseSamples(report).devices[2].prefill,[]);
  const view=render(report);
  assert.match(view,/computed together[^]*W2\s+32\s+1\s+9\.5 \/ 9\.5\s+8\.3 \/ 8\.3\s+0\.8 \/ 0\.8\s+3\.0 \/ 3\.0/);
  assert.doesNotMatch(render(plain),/computed together/);
  // A part of a joined batch, or one with a wrong width, gives no observation.
  const cut=structuredClone(report);
  cut.sites[1].batches.columns.computeRows1[0]=16;
  cut.sites[2].batches.columns.execution0[2]=null;
  const wrong=phaseSamples(cut,{minBatches:1}).devices;
  assert.deepEqual([wrong[2].executions,wrong[4].executions],[[],[]]);
});

test('the coordinator supplies the current Nano policy for each completed request',()=>{
  const report=fixture();
  Object.assign(report.sites[0].options,{draftMode:'adaptive',policy:'fixed-4'});
  assert.equal(phaseSamples(report).draftMode,'adaptive');
  assert.equal(phaseSamples(report).policy,'fixed-4');
  report.sites[0].options.policy=null;
  assert.equal(phaseSamples(readReport(JSON.stringify(report))).policy,null);
});

test('owners and shared helpers are both exposed, without private lists or stable set IDs',()=>{
  for(const flash of [false,true]) {
    const r=fixture({flash}),[a,b,h]=r.sites[1].gpus;
    a.splits=[a.firstLayer,a.lastLayer].map(layer=>({layer,to:h.index,experts:64,set:'a'.repeat(64),ids:[418,497]}));
    b.moved={to:h.index,layer:b.firstLayer,firstExpert:384};
    const view=render(r);
    assert.match(view,/W3\s+generation\s+\d+\s+3\s+[\d.]+\s+0\.250\s+-\s+-\s+no\s+2/);
    assert.doesNotMatch(view,/a{64}/);
    const s=phaseSamples(r);
    assert.deepEqual(s.devices[h.index].helperOwners,[a.index,b.index]);
    assert.deepEqual(s.devices[a.index].splits,a.splits.map(({layer,to,experts})=>({layer,to,experts})));
    assert.deepEqual(s.devices[b.index].splits,[{layer:b.firstLayer,to:h.index,experts:128}]);
    assert.doesNotMatch(JSON.stringify(s),/aaaaaaa|418|497/);
  }
});

test('a same-architecture worker running a different expert kernel is not a tail control',()=>{
  const report=fixture(),worker=report.sites[1];
  worker.gpus[2].lastLayer=28;
  worker.gpus[2].layers+=5;
  worker.gpus[2].experts='int8';
  for(const g of worker.gpus.slice(0,2)) g.experts='nvfp4';
  report.sites.pop();
  for(const s of report.sites) s.options.layerCounts=[8,5,5,10];
  assert.match(render(report),/W3\s+generation\s+\d+\s+3\s+[\d.]+\s+0\.250\s+-\s+-/);
});

test('worker dispatch uses paired samples even when the service and native medians come from different batches',()=>{
  const report=fixture(),c=report.sites[1].batches.columns;
  c.service0Ms.splice(0,3,10,14,17);
  c.gpu0Ms.splice(0,3,9,3,15);
  const p=phaseSamples(report).devices[1].prefill[0];
  assert.equal(p.dispatchMs,2);
  assert.equal(p.serviceMs-p.gpuMs,5);
});

test('shared-memory receiver service cannot undercut native work and missing GPU times stay unknown',()=>{
  const r=fixture({flash:true}),worker=r.sites[1],c=worker.batches.columns;
  worker.gpus[1].handoff='shared';
  c.service1Ms.fill(0.1);
  delete c.gpu0Ms;
  const {devices}=phaseSamples(r);
  assert.equal(devices[2].prefill[0].serviceMs,7.75);
  assert.equal(devices[2].prefill[0].dispatchMs,0);
  assert.equal(devices[1].prefill[0].dispatchMs,null);
  assert.equal(devices[1].prefill[0].gpuMs,null);
  delete c.gpu1Ms;
  assert.equal(phaseSamples(r),undefined);
});

test('an incomplete, misaligned or ambiguous route cannot teach automatic placement',()=>{
  for(const change of [
    r=>r.complete=false,r=>r.status='failed',(_,s)=>s.status='stopped',(_,s)=>s.batches.omitted=2,
    (_,s)=>s.options.promptTokens=3,(_,s)=>s.options.layerCounts.reverse(),(_,s)=>s.software.modelSha256='b'.repeat(64),
    (_,s)=>s.gpus[0].lastLayer++,(_,s)=>s.gpus[1].index++,(_,s)=>s.gpus[1].device=s.gpus[0].device,
    (_,s)=>s.gpus[0].splits=[{to:4,layer:9,experts:128}],
    (_,s,c)=>c.pos[7]++,(_,s,c)=>c.seq[5]++,(_,s,c)=>c.rows[6]--,(_,s,c)=>c.service0Ms.pop(),
    (_,s,c)=>c.service1Ms[1]=NaN,(_,s,c)=>delete c.service2Ms,
    r=>r.sites[0].rounds.columns.committed[1]++,r=>r.sites[0].rounds.columns.draft[2]--
  ]) {
    const r=fixture(),worker=r.sites[1];
    change(r,worker,worker.batches.columns);
    assert.equal(phaseSamples(r),undefined,String(change));
  }
});

test('only the coordinator sees a fresh phase sample, and observer errors never fail the report',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-phase-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const events=[],logs=[];
  const reporters=[0,1,2].map(site=>new RunReporter({site,role:site?'worker':'coordinator',sites:3,
    dir:join(dir,String(site)),peer:true,log:line=>logs.push(line),
    onPhaseSample(sample){events.push({site,sample});throw Error('private error');}}));
  const parts=await Promise.all(reporters.map(rec=>rec.conclude('ok',record(rec,{flash:true}))));
  const packed=packParts(parts);
  await Promise.all(reporters.map(rec=>rec.combine(packed)));
  await reporters[0].combine(packed);
  assert.deepEqual(events,[{site:0,sample:phaseSamples(combineParts(parts))}]);
  assert.ok(reporters[0].phaseSample);
  assert.equal(reporters[1].phaseSample,undefined);
  assert.ok(logs.some(line=>line.startsWith('Automatic phase calibration unavailable')));
  assert.doesNotMatch(logs.join('\n'),/private error|Run report not written/);
  reporters[0].begin();
  assert.equal(reporters[0].phaseSample,undefined);
  await Promise.all(reporters.map(rec=>rec.close()));
});
