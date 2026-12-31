import test from 'node:test';
import assert from 'node:assert/strict';
import {residentDemand} from '../tools/resident-demand.mjs';

const sha='a'.repeat(64);
const row=n=>Array.from({length:10},(_,i)=>i+n);
const sample=[[row(0),row(0)],[row(0),row(480)],[row(490),row(490)],[row(475),row(475)]];
function snapshot({model='flash',id='b',block=3,phase='verify',batches=sample}={}) {
  const rows=batches[0].length,count=batches.length,bins=()=>Array(512).fill(0);
  const b={block,rows,count,phase,activationCounts:bins(),rowMaxCounts:bins(),
    batchMinCounts:bins(),batchMaxCounts:bins(),batchPresence:bins(),selections:10*rows*count,
    helperRows:0,helperBatches:0,helperSelections:0,distinctExpertSum:0};
  for(const batch of batches) {
    const all=batch.flat();
    b.batchMinCounts[Math.min(...all)]++;
    b.batchMaxCounts[Math.max(...all)]++;
    for(const r of batch) b.rowMaxCounts[Math.max(...r)]++;
    for(const x of all) b.activationCounts[x]++;
    for(const x of new Set(all)) {b.batchPresence[x]++;b.distinctExpertSum++;}
  }
  return {model:'mistral-5-'+model+'-mxfp4',kind:'moenet-expert-stats-v1',
    backend:'hip',arch:'gfx1201',device:0,path:'matrix',overlap:false,
    complete:true,droppedBatches:0,runId:id.repeat(32),modelSha256:sha,pairs:false,
    batches:[{phase,rows,count,rolledBackRows:0}],blocks:[b]};
}

for(const [model,block] of [['nano',37],['flash',49]]) {
  test(model+' native demand retains actual widths, repeated jobs and all 15 suffix costs',()=>{
    const p=snapshot({model,block});
    const b=residentDemand(model,sha,[p]).get(block)[0];
    assert.deepEqual({...b,cuts:null},{phase:'verify',count:4,rows:2,jobs:20,distinct:12.5,cuts:null});
    assert.equal(b.cuts.length,15);
    for(const [i,c] of b.cuts.entries()) {
      const suffix=r=>r.filter(id=>id>=512-32*(i+1));
      const jobs=sample.map(batch=>suffix(batch.flat()));
      assert.deepEqual(c,{
        jobs:jobs.flat().length/sample.length,
        distinct:jobs.reduce((sum,b)=>sum+new Set(b).size,0)/sample.length,
        touch:jobs.filter(b=>b.length).length/sample.length,
        rows:sample.flat().filter(r=>suffix(r).length).length/sample.length
      });
    }
    assert.ok(!JSON.stringify(b).includes('activationCounts'));
  });
}

test('combine counts per native block and phase independent of run order, omitting warm-up',()=>{
  const p=snapshot(),one=snapshot({id:'1',batches:[[row(0),row(0)]]});
  const other=snapshot({id:'2',block:4}),warm=snapshot({id:'3',phase:'warmup'});
  const prefill=snapshot({id:'4',phase:'prefill',batches:[[row(0),row(0)]]});
  const single=snapshot({batches:[[row(0)]]});
  p.batches.push(...single.batches);
  p.blocks.push(...single.blocks);
  const runs=[one,p,warm,other,prefill];
  const m=residentDemand('flash',sha,runs);
  assert.deepEqual([...m.keys()],[3,4]);
  assert.deepEqual(m,residentDemand('flash',sha,runs.reverse()));
  assert.deepEqual(m.get(3).map(b=>[b.phase,b.rows,b.count]),
    [['prefill',2,1],['verify',1,1],['verify',2,5]]);
  const b=m.get(3)[2];
  assert.equal(b.distinct,12);
  assert.deepEqual(b.cuts[0],{jobs:8,distinct:5,touch:.6,rows:1});
  assert.deepEqual(residentDemand('flash',sha,[]),new Map());
  assert.deepEqual(residentDemand('flash',sha,[warm]),new Map());
});

test('partial legacy evidence has job counts but no inferred suffix exposure',()=>{
  const p=snapshot();
  for(const field of ['rowMaxCounts','batchMinCounts','batchMaxCounts','batchPresence']) delete p.blocks[0][field];
  for(const runs of [[p],[snapshot({id:'c'}),p],[p,snapshot({id:'c'})]]) {
    const b=residentDemand('flash',sha,runs).get(3)[0];
    assert.equal(b.cuts,null);
    assert.equal(b.jobs,20);
    assert.equal(b.distinct,12.5);
  }
});

test('a real helper contributes through its owner once and must match the recorded cut',()=>{
  const p=snapshot();
  p.helper={block:3,firstExpert:480,device:1};
  Object.assign(p.blocks[0],{helperSelections:40,helperBatches:3,helperRows:5});
  const b=residentDemand('flash',sha,[p]).get(3)[0];
  assert.equal(b.jobs,20);
  assert.deepEqual(b.cuts[0],{jobs:10,distinct:6.25,touch:.75,rows:1.25});
  p.blocks[0].helperRows=4;
  assert.throws(()=>residentDemand('flash',sha,[p]),/Invalid/);
});

test('reject incompatible, incomplete, inconsistent or repeated profiles before allocation',()=>{
  const p=snapshot();
  const read=(...runs)=>residentDemand('flash',sha,runs);
  for(const bad of [{modelSha256:'f'.repeat(64)},{modelDigest:'a'},{runId:null},{run:'another'},
    {complete:undefined},{complete:false},{droppedBatches:2}])
    assert.throws(()=>read({...p,...bad}));
  assert.throws(()=>read(p,{...p,runId:p.runId.toUpperCase(),updatedAt:9999}),/one cumulative/);
  assert.throws(()=>read(snapshot({model:'nano'})),/identity/);
  assert.throws(()=>read(snapshot({block:10})),/Invalid/);
  assert.throws(()=>residentDemand('nano',sha,[snapshot({model:'nano',block:49})]),/Invalid/);
  assert.throws(()=>residentDemand('nano',null,[]),/Invalid/);
  p.blocks[0].batchMaxCounts[511]++;
  assert.throws(()=>read(p),/Invalid/);
});
