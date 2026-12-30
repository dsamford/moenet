import test from 'node:test';
import assert from 'node:assert/strict';
import {inspectDemand,renderDemand} from '../tools/expert-inspect.mjs';

const row=start=>Array.from({length:10},(_,i)=>start+i);
const workload=[[row(0),row(0)],[row(0),row(480)],[row(490),row(490)],[row(475),row(475)]];
function fixture(sets=workload) {
  const timing={mean:1,p50:1,p95:1},rows=sets[0].length,count=sets.length;
  const bins=()=>Array(512).fill(0);
  const b={block:3,rows,count,phase:'verify',routedMs:timing,activationCounts:bins(),rowMaxCounts:bins(),
    batchMaxCounts:bins(),batchMinCounts:bins(),batchPresence:bins(),selections:10*rows*count,
    helperRows:0,helperBatches:0,helperSelections:0,distinctExpertSum:0};
  const pairs=new Map();
  for(const batch of sets){
    const ids=batch.flat();
    ++b.batchMaxCounts[Math.max(...ids)];
    ++b.batchMinCounts[Math.min(...ids)];
    const distinct=new Set(ids);
    b.distinctExpertSum+=distinct.size;
    for(const i of distinct) ++b.batchPresence[i];
    for(const r of batch){
      ++b.rowMaxCounts[Math.max(...r)];
      r.forEach((a,i)=>{
        ++b.activationCounts[a];
        for(const c of r.slice(i+1)) pairs.set(a*512+c,(pairs.get(a*512+c)??0)+1);
      });
    }
  }
  const top=[...pairs].sort((a,c)=>c[1]-a[1]||a[0]-c[0]).slice(0,64).map(([k,n])=>[Math.floor(k/512),k%512,n]);
  return {model:'mistral-5-flash-mxfp4',kind:'moenet-expert-stats-v1',backend:'hip',path:'matrix',arch:'gfx1201',
    device:0,overlap:false,blocks:[b],batches:[{count,rows,phase:'verify',rolledBackRows:0,decodeMs:timing}],
    coactivations:[{phase:'verify',block:3,distinctPairs:pairs.size,pairs:45*count*rows,top}]};
}
function legacy(p){
  for(const name of ['rowMaxCounts','batchMinCounts','batchMaxCounts','batchPresence']) delete p.blocks[0][name];
  return p;
}

test('all 15 legal high-ID cuts reproduce exact per-row and batch dispatch counts, including mixed batches',()=>{
  const sets=Array.from({length:40},(_,i)=>[row((i*61)%503),row(i*11),row(i*11)]);
  const p=fixture(sets),report=inspectDemand(p),prior=inspectDemand(legacy(structuredClone(p)));
  assert.equal(report.blocks[0].cuts.length,15);
  for(const [i,c] of report.blocks[0].cuts.entries()){
    const selected=r=>r.some(e=>e>=c.first);
    const rows=sets.flat().filter(selected).length;
    const batches=sets.filter(batch=>batch.some(selected)).length;
    const mixed=sets.filter(batch=>batch.some(selected)&&batch.flat().some(e=>e<c.first)).length;
    assert.equal(c.jobs,sets.flat(2).filter(e=>e>=c.first).length);
    assert.deepEqual(c.rows,{lo:rows,hi:rows});
    assert.deepEqual(c.batches,{lo:batches,hi:batches});
    assert.deepEqual(c.byWidth[0].mixedBatches,{lo:mixed,hi:mixed});
    assert.equal(c.byWidth[0].distinctHelperTouches,sets.reduce((s,b)=>s+new Set(b.flat().filter(e=>e>=c.first)).size,0));
    const old=prior.blocks[0].cuts[i];
    assert.ok(old.rows.lo<=rows&&old.rows.hi>=rows&&old.batches.lo<=batches&&old.batches.hi>=batches);
    assert.equal(old.byWidth[0].mixedBatches,null);
  }
});

test('current Flash HIP staging charges all rows, even when no helper ID is selected',()=>{
  const p=fixture(),r=inspectDemand(p,{move:32,copyGbps:100,holdout:fixture()});
  const cut=r.blocks[0].cuts[0],io=cut.byWidth[0].hipStaging;
  assert.equal(r.stability.blocks[0].jsBits,0);
  assert.equal(cut.movedWeightBytes,32*11698176);
  assert.equal(cut.jobs,40);
  assert.equal(cut.minimumJobsIfReordered,0);
  assert.equal(io.helperD2H+io.helperH2D,12292*cut.jobs);
  assert.equal(io.totalBytes,8*190544);
  assert.equal(io.serializedMs,io.totalBytes*8/1e8);
  assert.match(renderDemand(r),/helper batches 3\/4/);
  const none=inspectDemand(fixture([[row(0),row(0)]]),{move:32}).blocks[0].cuts[0];
  assert.equal(none.jobs,0);
  assert.equal(none.byWidth[0].hipStaging.totalBytes,2*190544);
  p.model='mistral-5-nano-mxfp4';
  const n=inspectDemand(p,{move:32});
  assert.equal(n.weightBytes,3342336);
  assert.equal(n.blocks[0].cuts[0].byWidth[0].hipStaging,null);
  assert.match(renderDemand(n),/hypothetical/);
});

test('legacy helper counts remain exact for the recorded cut alone',()=>{
  const p=legacy(fixture());
  p.helper={block:3,firstExpert:480,device:1};
  Object.assign(p.blocks[0],{helperSelections:40,helperRows:5,helperBatches:3});
  const [match,unmeasured]=inspectDemand(p).blocks[0].cuts;
  assert.equal(match.byWidth[0].source,'recorded split');
  assert.deepEqual(match.batches,{lo:3,hi:3});
  assert.equal(unmeasured.byWidth[0].source,'bounds');
});

test('invalid counters and unsupported estimates fail instead of silently treating missing values as zeros',()=>{
  for(const edit of [b=>delete b.batchMinCounts,b=>b.batchPresence[400]++,b=>b.rowMaxCounts[0]++,
    b=>b.batchMinCounts.reverse(),b=>b.batchMaxCounts.fill(0)]){
    const p=fixture();edit(p.blocks[0]);assert.throws(()=>inspectDemand(p));
  }
  for(const options of [{move:1},{move:512},{copyGbps:0},{copyGbps:NaN},{keep:0},{top:65}])
    assert.throws(()=>inspectDemand(fixture(),options));
  assert.throws(()=>inspectDemand({...fixture(),model:'unknown'}));
});
