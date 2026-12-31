import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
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

test('Nano and Flash HIP staging charges all rows, even when no helper ID is selected',()=>{
  const p=fixture(),r=inspectDemand(p,{move:32,copyGbps:100,holdout:fixture()});
  const cut=r.blocks[0].cuts[0],io=cut.byWidth[0].hipStaging;
  assert.equal(r.stability.blocks[0].jsBits,0);
  assert.equal(cut.movedWeightBytes,32*11698176);
  assert.equal(cut.jobs,40);
  assert.equal(cut.jobFraction,.5);
  assert.deepEqual(cut.batchFraction,{lo:.75,hi:.75});
  assert.equal(cut.minimumJobsIfReordered,0);
  assert.equal(io.helperD2H+io.helperH2D,12292*cut.jobs);
  assert.equal(io.totalBytes,8*190544);
  assert.equal(io.serializedMs,io.totalBytes*8/1e8);
  assert.match(renderDemand(r),/jobs 40\/80 \(50.00%\)  helper batches 3\/4 \(75.00%\)/);
  const none=inspectDemand(fixture([[row(0),row(0)]]),{move:32}).blocks[0].cuts[0];
  assert.equal(none.jobs,0);
  assert.equal(none.byWidth[0].hipStaging.totalBytes,2*190544);
  p.model='mistral-5-nano-mxfp4';
  const n=inspectDemand(p,{move:32});
  assert.equal(n.weightBytes,3342336);
  const nc=n.blocks[0].cuts[0],nio=nc.byWidth[0].hipStaging;
  assert.equal(nio.totalBytes,8*95312);
  assert.equal(nio.helperH2D+nio.helperD2H,6148*nc.jobs);
  assert.equal(nc.helperInput.expandedBytes,(768*4+4)*nc.jobs);
  assert.match(renderDemand(n),/same-host Nano HIP/);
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

test('popularity cuts freeze training IDs and score both splits on the same holdout',()=>{
  const train=fixture([[row(490)],[row(490)],[row(30)],[row(40)],[row(50)]]);
  const test=fixture([[row(490),row(490)],[row(50),row(50)],[row(0),row(0)]]);
  const before=structuredClone([train,test]);
  const s=inspectDemand(train,{move:480,holdout:test});
  const {byId,byPopularity,tieAtCut,unobservedInTraining}=s.blocks[0].cuts[0].holdout;
  // Training retains 490..499 and 30..51. B alone would retain all 30 IDs.
  assert.equal(tieAtCut,true);
  assert.equal(unobservedInTraining,472); // only 40 IDs ever appeared
  assert.equal(byId.jobs,40);
  assert.equal(byPopularity.jobs,36);
  assert.equal(byPopularity.jobFraction,.6);
  assert.equal(byPopularity.distinctHelperTouches,18);
  assert.equal(byPopularity.byWidth[0].width,2);
  assert.equal(byPopularity.byWidth[0].hipStaging.helperD2H,36*1536*4);
  assert.equal(byPopularity.byWidth[0].source,'bounds');
  assert.match(renderDemand(s),/Holdout by ID +jobs 40\/60 \(66.67%\)/);
  assert.match(renderDemand(s),/Holdout by popularity +jobs 36\/60 \(60.00%\)/);
  assert.match(renderDemand(s),/JS bits .*chance .*observed minus chance/);
  assert.deepEqual([train,test],before);
  // If B switches to low IDs, the learned ordering can be worse.
  const alternate=inspectDemand(train,{move:480,holdout:fixture([[row(0)]])}).blocks[0].cuts[0].holdout;
  assert.deepEqual([alternate.byId.jobs,alternate.byPopularity.jobs],[0,10]);
});

test('a helper can receive only 5% of the work but participate in 88% of batches',()=>{
  const cold=n=>[...Array.from({length:10-n},(_,i)=>i),...Array.from({length:n},(_,i)=>384+i)];
  const b=fixture(Array.from({length:100},(_,i)=>[cold(i<12?0:i<36?3:2),row(0),row(0),row(0)]));
  const s=inspectDemand(b,{move:128}),[cut]=s.blocks[0].cuts;
  assert.equal(cut.jobFraction,.05);
  assert.deepEqual(cut.batchFraction,{lo:.88,hi:.88});
  assert.equal(cut.helperInput.expandedBytes,200*(6144+4));
  const indexed=88*6144+200*8;
  assert.deepEqual(cut.helperInput.indexedBytes,{lo:indexed,hi:indexed});
  assert.match(renderDemand(s),/jobs 200\/4000 \(5.00%\)  helper batches 88\/100 \(88.00%\)/);
});

test('batch presence distinguishes repeated rows and preserves exact cuts when membership matches',()=>{
  // 4 uses of 100..109 in one batch, 3 uses of 200..209 across three.
  // IDs 0..29 occupy thirty of the 32 owner positions in both rankings.
  const sets=Array.from({length:9},(_,i)=>[row(0),row(10),row(20),row(i<3?200:0)]);
  const a=fixture([...sets,[row(100),row(100),row(100),row(100)]]);
  const test=fixture([[row(200)]]);
  const h=inspectDemand(a,{move:480,holdout:test}).blocks[0].cuts[0].holdout;
  assert.equal(h.byPopularity.jobs,10);
  assert.equal(h.byBatchPresence.jobs,8);
  assert.equal(h.byBatchPresence.distinctHelperTouches,8);
  const old=inspectDemand(legacy(a),{move:32,holdout:test}).blocks[0].cuts[0].holdout;
  assert.equal(old.byBatchPresence,null);
  assert.deepEqual(old.byPopularity,old.byId);
  assert.equal(old.byPopularity.byWidth[0].source,'histograms');
});

test('arbitrary popularity order gives exact products and bounds row, batch and mixed dispatch demand',()=>{
  const train=fixture(Array.from({length:93},(_,i)=>[row((i*37)%503)]));
  const counts=train.blocks[0].activationCounts;
  const ranking=counts.map((_,id)=>id).sort((a,b)=>counts[b]-counts[a]||a-b);
  for(const width of [1,4,16]) {
    const sets=Array.from({length:30},(_,i)=>Array.from({length:width},(_,j)=>row((i*89+j*17)%503)));
    const actual=fixture(sets);
    for(const [p,histograms] of [[actual,true],[legacy(structuredClone(actual)),false]]) {
      const s=inspectDemand(train,{holdout:p});
      for(const c of s.blocks[0].cuts) {
        const helper=new Set(ranking.slice(c.first)),hit=id=>helper.has(id);
        const rows=sets.flat().filter(r=>r.some(hit)).length;
        const batches=sets.filter(batch=>batch.flat().some(hit)).length;
        const mixed=sets.filter(batch=>batch.flat().some(hit)&&!batch.flat().every(hit)).length;
        const touches=sets.reduce((n,batch)=>n+new Set(batch.flat().filter(hit)).size,0);
        const e=c.holdout.byPopularity;
        assert.equal(e.jobs,sets.flat(2).filter(hit).length);
        assert.equal(e.distinctHelperTouches,histograms?touches:null);
        const bytes=rows*6144+e.jobs*8;
        assert.ok(e.helperInput.indexedBytes.lo<=bytes&&bytes<=e.helperInput.indexedBytes.hi);
        for(const [bounds,n] of [[e.rows,rows],[e.batches,batches],[e.mixedBatches,mixed]])
          assert.ok(bounds.lo<=n&&n<=bounds.hi);
      }
    }
  }
});

test('CLI gives a safe reason without echoing private file names or unknown flags',()=>{
  const cli=fileURLToPath(new URL('../tools/expert-inspect.mjs',import.meta.url));
  for(const [arg,expected] of [['--secret-sentinel',/Unknown or invalid option/],
    ['missing-secret-sentinel.json',/Could not read/],[cli,/Invalid private profile JSON/],
    [fileURLToPath(new URL('../package.json',import.meta.url)),/Expected a native/]]){
    const r=spawnSync(process.execPath,[cli,arg],{encoding:'utf8'});
    assert.equal(r.status,1);
    assert.match(r.stderr,expected);
    assert.doesNotMatch(r.stderr,/secret-sentinel|package\.json|ENOENT/);
    assert.ok(!r.stderr.includes(cli));
  }
});

test('CLI refuses a reformatted copy of a legacy snapshot as an independent run',t=>{
  const cli=fileURLToPath(new URL('../tools/expert-inspect.mjs',import.meta.url));
  const dir=mkdtempSync(join(tmpdir(),'moenet-holdout-'));
  t.after(()=>rmSync(dir,{force:true,recursive:true}));
  const a=join(dir,'a.json'),b=join(dir,'b.json');
  writeFileSync(a,JSON.stringify(fixture()));
  writeFileSync(b,JSON.stringify(fixture(),null,2));
  const run=()=>spawnSync(process.execPath,[cli,a,'--holdout',b,'--move','128'],{encoding:'utf8'});
  const copy=run();
  assert.equal(copy.status,1);
  assert.match(copy.stderr,/fresh holdout/);
  assert.ok(!copy.stderr.includes(dir));
  writeFileSync(b,JSON.stringify(fixture([[row(0)]])));
  const distinct=run();
  assert.equal(distinct.status,0);
  assert.match(distinct.stdout,/identity is unavailable/);
});

test('holdout comparison flags unobserved training IDs and validates extrema on both inputs',()=>{
  const p=fixture(),test=fixture([[row(100)]]);
  const h=inspectDemand(p,{holdout:test,move:32}).blocks[0].cuts[0].holdout;
  assert.equal(h.unobservedInTraining,32);
  assert.equal(h.tieAtCut,true);
  assert.equal(inspectDemand(p,{move:32}).blocks[0].cuts[0].holdout,null);
  test.blocks[0].batchPresence[100]=0;
  assert.throws(()=>inspectDemand(p,{holdout:test}));
});

test('counts-only estimates still match complete profiles, and incomplete records cannot drive splits',()=>{
  const a=fixture(),b=fixture([[row(490)],[row(10)]]);
  const reference=inspectDemand(a,{move:32,holdout:b});
  for(const p of [a,b]){
    Object.assign(p,{complete:true,droppedBatches:0});
    delete p.coactivations;
    delete p.blocks[0].routedMs;
    delete p.batches[0].decodeMs;
  }
  const s=inspectDemand(a,{move:32,holdout:b});
  assert.deepEqual([s.complete,s.droppedBatches,s.blocks[0].pairs],[true,0,null]);
  assert.deepEqual(s.blocks[0].cuts,reference.blocks[0].cuts);
  assert.match(renderDemand(s),/Same-row pairs unavailable/);
  assert.throws(()=>inspectDemand({...a,complete:false}),/Incomplete profile/);
  assert.throws(()=>inspectDemand(a,{holdout:{...b,droppedBatches:9}}),/Dropped batches 9/);
});

test('command guards incomplete and repeated runs without disclosing identity fields',t=>{
  const cli=fileURLToPath(new URL('../tools/expert-inspect.mjs',import.meta.url));
  const dir=mkdtempSync(join(tmpdir(),'moenet-independent-'));
  t.after(()=>rmSync(dir,{force:true,recursive:true}));
  const a=join(dir,'private-a.json'),b=join(dir,'private-b.json');
  const meta={run:'d'.repeat(32),modelDigest:'a'.repeat(64),startedAt:1798666261774};
  writeFileSync(a,JSON.stringify({...fixture(),...meta}));
  for(const [edit,message] of [[{updatedAt:1798666263000},/different run/],
    [{run:'b'.repeat(32),modelDigest:'e'.repeat(64)},/Different model digests/],
    [{complete:false,droppedBatches:23},/Dropped batches 23/]]) {
    writeFileSync(b,JSON.stringify({...fixture([[row(0)]]),...meta,...edit}));
    const r=spawnSync(process.execPath,[cli,a,'--holdout',b,'--json'],{encoding:'utf8'});
    assert.equal(r.status,1);
    assert.equal(r.stdout,'');
    assert.match(r.stderr,message);
    assert.doesNotMatch(r.stderr,/private-[ab]|[abcd]{32}|e{64}|179866626/);
    assert.ok(!r.stderr.includes(dir));
  }
});

test('invalid counters and unsupported estimates fail instead of silently treating missing values as zeros',()=>{
  for(const edit of [b=>delete b.batchMinCounts,b=>b.batchPresence[400]++,b=>b.rowMaxCounts[0]++,
    b=>b.batchMinCounts.reverse(),b=>b.batchMaxCounts.fill(0)]){
    const p=fixture();edit(p.blocks[0]);assert.throws(()=>inspectDemand(p));
  }
  for(const options of [{move:1},{move:512},{copyGbps:0},{copyGbps:NaN},{keep:0},{top:65},{holdout:null},{holdout:false}])
    assert.throws(()=>inspectDemand(fixture(),options));
  assert.throws(()=>inspectDemand({...fixture(),model:'unknown'}));
});
