import test from 'node:test';
import assert from 'node:assert/strict';
import {RunRecorder,checkPart,maxBatches,maxWorkerSlots,packPart,packParts,readPart,readParts} from '../runtime/wan/run-report.mjs';
import {RunReporter,combineParts,promptLayerSample,readReport,render} from '../tools/gpu-report.mjs';

function recorder(profile='mxfp4',site=1,joinedBatches=true) {
  const rec=new RunReporter({site,role:site?'worker':'coordinator',joinedBatches});
  rec.set({profile,rows:8,pipeline:12,...(!site&&{promptTokens:28})});
  for(const index of site?[5,3]:[0]) rec.gpu(index,{device:'Vulkan'+index,layers:2});
  rec.begin();
  return rec;
}
function frames(rec) {
  // Sequence numbers need not restart in a resident session. The prompt
  // ends halfway through the fourth wire frame, followed by verification.
  for(const [seq,pos,rows] of [[21,0,8],[22,8,8],[23,16,8],[24,24,4],[25,28,5]]) {
    const workers=[...rec.gpus.keys()].map(index=>({index,serviceMs:1.7,...(index===5&&seq<24&&{
      joined:{seq:21,rows:24,ms:3.4,serviceMs:4.1,waitMs:.3}})}));
    for(const w of workers) rec.line(w.index,'MOENET_GPU_SEGMENT '+[seq,pos,rows,1].join(' '));
    rec.batch({seq,pos,rows,at:seq*10,workers});
  }
}
function worker(profile,enabled) {
  const rec=recorder(profile,1,enabled);
  rec.line(3,'MOENET_GPU_JOIN 21 2 16 2.6 3.1 0.5');
  frames(rec);
  rec.line(3,'MOENET_GPU_JOIN 23 2 12 2.4 2.7 0');
  return rec.finish('ok');
}

for(const profile of ['mxfp4','flash-mxfp4']) test(profile+' retains joins per local slot through both report hops',()=>{
  const source=worker(profile);
  const other=readPart(packPart(source),1);
  assert.deepEqual(other,source);
  const c=other.batches.columns;
  assert.equal(c.join0QueuedMs,undefined);
  assert.equal(c.join0Invalid,undefined);
  assert.deepEqual(c.join0Seq,[21,21,23,23,null]);
  assert.deepEqual(c.join0Rows,[16,16,12,12,null]);
  assert.deepEqual(c.join0Ms,[2.6,2.6,2.4,2.4,null]);
  assert.deepEqual(c.join0ServiceMs,[3.1,3.1,2.7,2.7,null]);
  assert.deepEqual(c.join0WaitMs,[.5,.5,0,0,null]);
  assert.deepEqual(c.join1Seq,[21,21,21,null,null]);
  assert.deepEqual(c.join1Rows,[24,24,24,null,null]);
  assert.deepEqual(c.join1Ms,[3.4,3.4,3.4,null,null]);
  assert.deepEqual(c.gpu0Ms,[1,1,1,1,1]);
  assert.deepEqual(c.service1Ms,[1.7,1.7,1.7,1.7,1.7]);
  const main=recorder(profile,0);
  frames(main);
  const local=main.finish('ok');
  const {parts}=readParts(packParts([local,other]),source);
  assert.deepEqual(parts,[local,source]);
  const report=readReport(JSON.stringify(combineParts(parts)));
  const {prompt,output}=report.summary.workers.find(w=>w.index===3);
  assert.deepEqual(prompt.joined.map(j=>[j.rows,j.groups,j.gpuMs.p50,j.serviceMs.p50,j.waitMs.p50]),
    [[12,1,2.4,2.7,0],[16,1,2.6,3.1,.5]]);
  // W3 joined all four frames. W5 joined three and ran its short
  // last frame alone. Both keep the raw timeline and output timings.
  assert.equal(prompt.batches,4);
  assert.equal(prompt.singleFrames,0);
  assert.equal(prompt.gpuMs,null);
  assert.equal(prompt.pipeMs,null);
  assert.equal(prompt.busyPercent,null);
  assert.deepEqual(prompt.byRows,[]);
  const otherGpu=report.summary.workers.find(w=>w.index===5).prompt;
  assert.equal(otherGpu.singleFrames,1);
  assert.equal(otherGpu.gpuMs.n,1);
  assert.equal(otherGpu.pipeMs.n,1);
  assert.deepEqual(otherGpu.byRows.map(a=>a.rows),[4]);
  assert.equal(output.gpuMs.n,1);
  assert.equal(output.pipeMs.n,1);
  assert.equal(output.joined,undefined);
  assert.match(render(report),/only single-frame executions/);
  assert.match(render(report),/Joined prompt batches/);
  const changed=structuredClone(other);
  changed.batches.columns.join0WaitMs.fill(1,0,2);
  assert.throws(()=>readParts(packParts([local,changed]),source),/own part/);
});

test('legacy sessions emit no join columns, and cannot carry old joins into a later request',()=>{
  const rec=recorder('flash-mxfp4',1,false);
  rec.line(3,'MOENET_GPU_JOIN 21 2 16 2.6 3.1 0.5');
  rec.line(3,'MOENET_GPU_BATCH 23 2 12 3.1 2.6 0.5 1.5');
  frames(rec);
  assert.doesNotMatch(JSON.stringify(rec.finish('ok')),/join\d/);
  rec.joinedBatches=true;
  rec.begin();
  frames(rec);
  const c=rec.finish('ok').batches.columns;
  assert.equal(c.join0Seq,undefined);
  assert.deepEqual(c.join1Rows,[24,24,24,null,null]);
  rec.begin();
  rec.line(3,'MOENET_GPU_JOIN 21 2 16 2.6 3.1 0.5');
  rec.begin();
  frames(rec);
  assert.equal(rec.finish('ok').batches.columns.join0Seq,undefined);
});

test('malformed or truncated joins never erase normal frames or unrelated groups',()=>{
  for(const edit of [
    c=>c.join0WaitMs[0]='secret',c=>c.join0Ms[1]=0,c=>c.join0Ms[1]=NaN,c=>c.join0Rows.fill(17,0,2),
    c=>c.join0Seq[1]=22,c=>c.join0ServiceMs[0]=4,c=>c.pos[1]=9
  ]) {
    const part=worker();
    edit(part.batches.columns);
    const clean=checkPart(part);
    assert.deepEqual(clean.dropped,[]);
    assert.deepEqual(clean.batches.columns.join0Seq,[null,null,23,23,null]);
    assert.deepEqual(clean.batches.columns.gpu0Ms,[1,1,1,1,1]);
    assert.doesNotMatch(JSON.stringify(clean),/secret/);
  }
  const part=worker();
  part.batches.columns.join0Rows.pop();
  const c=checkPart(part).batches.columns;
  assert.equal(c.join0Ms,undefined);
  assert.deepEqual(c.join1Rows,[24,24,24,null,null]);
  const short=worker();
  short.options.promptTokens=24;
  assert.deepEqual(checkPart(short).batches.columns.join0Seq,[21,21,null,null,null]);
});

test('bad markers are ignored and unknown service and wait stay absent measurements',()=>{
  const rec=recorder();
  frames(rec);
  for(const fields of ['21 3 16 1 1 1','23 1 12 1 1 1','21 2 16 1 1 -1','22 2 16 1 bad 1',
    '21 2 16 1 1 1 extra','21 2 1025 1 1 1','24 3 9 1 2 1','21 129 16 1 1 1'])
    rec.line(3,'MOENET_GPU_JOIN '+fields);
  for(const b of rec.batches.slice(0,3)) {
    const {joined}=b.workers.find(w=>w.index===5);
    delete joined.serviceMs; delete joined.waitMs;
  }
  const c=rec.finish('ok').batches.columns;
  assert.equal(c.join0Seq,undefined);
  assert.deepEqual(c.join1ServiceMs,Array(5).fill(null));
  assert.deepEqual(c.join0Invalid,[1,null,null,null,null]);
  assert.equal(c.join1Invalid,undefined);
  assert.deepEqual(c.join1WaitMs,Array(5).fill(null));
  assert.deepEqual(c.join1Ms,[3.4,3.4,3.4,null,null]);
});

test('wire frames, pipeline depth and joined rows have separate bounds',()=>{
  const rec=new RunRecorder({joinedBatches:true});
  rec.gpu(0,{device:'Vulkan0',layers:1});
  rec.set({pipeline:128,rows:8,promptTokens:1024});
  rec.begin();
  rec.line(0,'MOENET_GPU_JOIN 1 128 1024 11 12 1');
  for(let seq=1;seq<=128;seq++) rec.batch({seq,pos:(seq-1)*8,rows:8,inFlight:128,at:seq});
  const part=rec.finish('ok');
  assert.deepEqual(part.batches.columns.join0Rows,Array(128).fill(1024));
  for(const options of [{pipeline:129,rows:8},{pipeline:129,rows:16}])
    assert.throws(()=>checkPart({...part,options}),/Invalid run report/);
  part.batches.columns.inFlight[0]=129;
  assert.deepEqual(checkPart(part).dropped,[{table:'batches',column:'inFlight'}]);
});

test('the 2048-row queue accommodates two 1024-row GPU executions and rejects a join beyond GPU capacity',()=>{
  const rec=new RunRecorder({joinedBatches:true});
  rec.gpu(0,{device:'Vulkan0',layers:1});
  rec.set({pipeline:128,rows:16,promptTokens:2048});
  rec.begin();
  for(const first of [1,65]) rec.line(0,'MOENET_GPU_BATCH '+first+' 64 1024 80.5 70 0.1 9');
  for(let seq=1;seq<=128;seq++) rec.batch({seq,pos:(seq-1)*16,rows:16,inFlight:128,at:seq});
  const part=rec.finish('ok');
  const c=part.batches.columns;
  assert.deepEqual(c.join0Rows,Array(128).fill(1024));
  assert.deepEqual(c.join0Seq,Array(128).fill(1).fill(65,64));
  const summary=combineParts([part]).summary.workers[0].prompt.joined;
  assert.deepEqual(summary.map(g=>[g.rows,g.groups,g.serviceMs.p50,g.gpuMs.p50,g.waitMs.p50,g.queuedMs.p50]),
    [[1024,2,80.5,70,.1,9]]);
  c.join0Rows.fill(2048);
  c.join0Seq.fill(1);
  assert.equal(checkPart(part).batches.columns.join0Seq,undefined);
});

for(const profile of ['mxfp4','flash-mxfp4']) test(profile+' BATCH uses service and decode in the emitted order, outside of queue time',()=>{
  const rec=recorder(profile);
  rec.set({rows:16,...(profile==='mxfp4'&&{promptTokens:48})});
  rec.line(3,'MOENET_GPU_BATCH 41 2 32 9.5 8.25 0.75 3');
  rec.line(3,'MOENET_GPU_BATCH 43 1 16 5.000 4.000 0.000 0.500');
  rec.line(3,'MOENET_GPU_BATCH 44 1 4 2.000 1.900 0.000 0.000');
  for(const [seq,pos,rows,ms] of [[41,0,16,4.75],[42,16,16,4.75],[43,32,16,5],[44,48,4,2]]) {
    rec.line(3,'MOENET_GPU_SEGMENT '+[seq,pos,rows,ms].join(' '));
    rec.batch({seq,pos,rows,at:seq,workers:[{index:3,serviceMs:80}]});
  }
  const source=rec.finish('ok');
  const part=readPart(packPart(source),1);
  assert.deepEqual(part,source);
  const c=part.batches.columns;
  assert.deepEqual(c.gpu0Ms,[4.75,4.75,5,2]);
  assert.deepEqual(c.service0Ms,[80,80,80,80]);
  assert.deepEqual(c.join0Seq,[41,41,43,null]);
  assert.deepEqual(c.join0Rows,[32,32,16,null]);
  assert.deepEqual(c.join0Ms,[8.25,8.25,4,null]);
  assert.deepEqual(c.join0ServiceMs,[9.5,9.5,5,null]);
  assert.deepEqual(c.join0WaitMs,[.75,.75,0,null]);
  assert.deepEqual(c.join0QueuedMs,[3,3,.5,null]);
  assert.equal(c.join0Invalid,undefined);
  const report=readReport(JSON.stringify(combineParts([part],[{site:0,reason:'pending'}])));
  assert.deepEqual(report.summary.workers[0].prompt.joined.map(j=>[j.rows,j.groups,j.queuedMs.p50]),
    [[16,1,.5],[32,1,3]]);
  assert.match(render(report),/W3\s+32\s+1\s+9\.5 \/ 9\.5\s+8\.3 \/ 8\.3\s+0\.8 \/ 0\.8\s+3\.0 \/ 3\.0/);
  const bad=structuredClone(part);
  bad.batches.columns.join0QueuedMs[0]=.1;
  const invalid=readPart(packPart(bad),1).batches.columns;
  assert.deepEqual(invalid.join0Seq,[null,null,43,null]);
  assert.deepEqual(invalid.join0Invalid,[1,null,null,null]);
  assert.deepEqual(invalid.service0Ms,c.service0Ms);
});

test('lab execution columns with times on the first frame survive echo and disk import',()=>{
  const rec=recorder('mxfp4');
  rec.set({rows:16,promptTokens:48});
  for(const [seq,pos] of [[41,0],[42,16],[43,32]]) rec.batch({seq,pos,rows:16,at:seq});
  const other=rec.finish('ok');
  const lab={execution0:[41,41,null],frames0:[2,2,null],computeRows0:[32,32,null],
    execution0Ms:[9.5,null,null],decode0Ms:[8.25,null,null],gather0Ms:[.75,null,null],backlog0Ms:[3,null,null]};
  Object.assign(other.batches.columns,lab);
  const main=recorder('mxfp4',0).finish('ok');
  const {parts}=readParts(packParts([main,readPart(packPart(other),1)]),other);
  const saved=combineParts([main,other]);
  for(const p of [parts[1],readReport(JSON.stringify(saved)).sites[1]]) {
    const c=p.batches.columns;
    for(const [key,array] of Object.entries(lab)) assert.deepEqual(c[key],array);
    assert.deepEqual(c.join0Ms,[8.25,8.25,null]);
    assert.deepEqual(c.join0ServiceMs,[9.5,9.5,null]);
    assert.deepEqual(c.join0QueuedMs,[3,3,null]);
  }
  for(const change of [{frames0:[3,3,null]},{decode0Ms:[8.25,8.25,null]},{execution0Ms:['bad',null,null]}]) {
    const bad=structuredClone(other);
    Object.assign(bad.batches.columns,change);
    const c=checkPart(bad).batches.columns;
    assert.equal(c.join0Seq,undefined);
    assert.equal(c.execution0,undefined);
    assert.deepEqual(c.join0Invalid,[1,null,null]);
    assert.deepEqual(c.seq,[41,42,43]);
  }
});

test('a long prompt drops joins across omitted frames and keeps later joins',()=>{
  const rec=new RunRecorder({joinedBatches:true});
  rec.gpu(0,{device:'Vulkan0',layers:1});
  rec.begin();
  const boundary=maxBatches>>2;
  rec.line(0,'MOENET_GPU_JOIN '+boundary+' 2 16 2 3 0');
  rec.line(0,'MOENET_GPU_JOIN '+(boundary+1)+' 2 16 2 3 0');
  for(let seq=1;seq<=maxBatches+1;seq++) rec.batch({seq,pos:(seq-1)*8,rows:8,at:seq});
  rec.line(0,'MOENET_GPU_JOIN '+(boundary+1)+' 2 16 2 3 0');
  rec.line(0,'MOENET_GPU_JOIN '+maxBatches+' 2 16 2 3 0');
  assert.equal(rec.joins.has('0/'+(boundary+1)),false);
  const {columns,omitted}=rec.finish('ok').batches;
  assert.equal(omitted,1024);
  assert.deepEqual(columns.join0Seq.filter(Number.isFinite),[maxBatches,maxBatches]);
});

test('a join-only worker beyond the legacy slots retains its timing slot',()=>{
  const rec=new RunRecorder({joinedBatches:true,slots:maxWorkerSlots});
  for(let index=0;index<10;index++) rec.gpu(index,{device:'Vulkan'+index,layers:1});
  rec.begin();
  rec.batch({seq:1,pos:0,rows:8,at:10});
  rec.batch({seq:2,pos:8,rows:8,at:20});
  rec.line(9,'MOENET_GPU_JOIN 1 2 16 2 3 0');
  const report=combineParts([rec.finish('ok')]);
  assert.equal(report.summary.workers.length,10);
  assert.equal(report.summary.workers[8].prompt.joined,undefined);
  assert.equal(report.summary.workers[9].prompt.joined[0].serviceMs.p50,3);
});

test('legacy prompt sampler cannot mistake a combined service time for per-frame service',()=>{
  const sites=[0,1].map(site=>{
    const service=Array(32).fill(2);
    return {site,gpus:[{index:site,layers:1}],options:{rows:8,promptTokens:256},
      batches:{columns:{pos:service.map((_,i)=>i*8),seq:service.map((_,i)=>i+1),rows:service.map(()=>8),service0Ms:service}}};
  });
  const report={complete:true,status:'ok',sites};
  assert.ok(promptLayerSample(report));
  sites[1].batches.columns.join0Seq=Array(32).fill(null).fill(1,0,2);
  assert.equal(promptLayerSample(report),undefined);
});
