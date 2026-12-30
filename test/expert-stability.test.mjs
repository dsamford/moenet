import test from 'node:test';
import assert from 'node:assert/strict';
import {compareDemand} from '../tools/expert-stability.mjs';

// Every entry describes repeated identical rows in one width bucket.
// Co-activation exports share counters across widths, like the native writer.
function profile(entries=[{}],model='mistral-5-nano-mxfp4',k=10) {
  const ms={mean:1,p50:1,p95:1};
  const batches=new Map(),blocks=[],pairGroups=new Map();
  for(const {block=3,phase='verify',rows=1,count=1,first=0} of entries) {
    batches.set(phase+'/'+rows,{phase,rows,count,rolledBackRows:0,decodeMs:ms});
    const activationCounts=Array(512).fill(0);
    activationCounts.fill(rows*count,first,first+k);
    blocks.push({block,phase,rows,count,routedMs:ms,selections:count*rows*k,distinctExpertSum:count*k,
      activationCounts,helperRows:0,helperBatches:0,helperSelections:0});
    const key=block+'/'+phase;
    if(!pairGroups.has(key)) pairGroups.set(key,{block,phase,pairs:0,hits:new Map()});
    const p=pairGroups.get(key);
    for(let i=first;i<first+k;i++) for(let j=i+1;j<first+k;j++){
      const code=i*512+j;
      p.hits.set(code,(p.hits.get(code)??0)+rows*count);
      p.pairs+=rows*count;
    }
  }
  const coactivations=Array.from(pairGroups.values(),({block,phase,pairs,hits})=>({
    block,phase,pairs,distinctPairs:hits.size,
    top:Array.from(hits,([code,n])=>[Math.floor(code/512),code%512,n])
      .sort((a,b)=>b[2]-a[2]||a[0]-b[0]||a[1]-b[1]).slice(0,64)}));
  return {kind:'moenet-expert-stats-v1',model,backend:'hip',arch:'private-arch',path:'matrix',device:42,
    overlap:true,batches:[...batches.values()],blocks,coactivations,hostname:'private-host',prompt:'private-prompt'};
}

test('independent distributions normalize to zero divergence even at different volumes',()=>{
  const a=profile([{count:128}]),b=profile([{count:512,rows:8}]);
  const r=compareDemand(a,b),[x]=r.blocks;
  assert.deepEqual([r.complete,r.unmatchedA,r.unmatchedB,r.experts,r.topK],[true,0,0,512,10]);
  assert.deepEqual([x.rowsA,x.rowsB,x.selectionsA,x.selectionsB],[128,4096,1280,40960]);
  assert.deepEqual([x.jsBits,x.chanceJsBits,x.excessJsBits,x.overlap,x.retained,x.oracle,x.retention],[0,0,0,1,1,1,1]);
  assert.doesNotMatch(JSON.stringify(r),/private|device|backend|activationCounts|hostname|prompt|arch|mistral|routedMs/);
  assert.match(r.cautions.join(' '),/Cumulative/);
});

test('chance JS preserves complete rows, including rare IDs and unequal window lengths',()=>{
  const a=profile([{count:2}]),b=profile([{first:10,count:2}]);
  const r=compareDemand(a,b);
  assert.equal(r.chanceMethod,'pooled-row-permutation');
  // Two of six equally likely allocations separate the two row types.
  // The others put one of each in both windows, giving identical frequencies.
  const [x]=r.blocks;
  assert.equal(x.jsBits,1);
  assert.ok(Math.abs(x.chanceJsBits-1/3)<1e-12);
  assert.equal(x.excessJsBits,x.jsBits-x.chanceJsBits);
  // With one row on each side, swapping the labels cannot change JS.
  const [single]=compareDemand(profile(),profile([{first:5}])).blocks;
  assert.ok(Math.abs(single.chanceJsBits-.5)<1e-12);
  const equalMix=profile([{rows:1,count:2},{rows:2,first:10}]);
  const [same]=compareDemand(equalMix,structuredClone(equalMix)).blocks;
  assert.equal(same.jsBits,0);
  assert.ok(same.excessJsBits<0); // never clip negative residuals
  const [ab]=compareDemand(equalMix,a).blocks,[ba]=compareDemand(a,equalMix).blocks;
  assert.ok(Math.abs(ab.chanceJsBits-ba.chanceJsBits)<1e-12);
  assert.deepEqual(compareDemand(equalMix,a).blocks[0],ab);
});

test('warn below twenty selections per expert in either run using the actual model geometry',()=>{
  const full=profile([{count:1024}]),short=profile([{count:1023}]);
  assert.equal(compareDemand(full,full).blocks[0].smallSample,false);
  for(const r of [compareDemand(short,full),compareDemand(full,short)]){
    assert.equal(r.blocks[0].smallSample,true);
    assert.match(r.cautions.join(' '),/20 selections per expert/);
    assert.match(r.cautions.join(' '),/hindsight/);
  }
  const small=n=>profile([{count:n}],'synthetic-nano',4);
  assert.equal(compareDemand(small(480),small(479)).blocks[0].smallSample,true);
  assert.equal(compareDemand(small(480),small(480)).blocks[0].smallSample,false);
});

test('large cumulative row counts avoid factorial overflow',()=>{
  const [x]=compareDemand(profile([{count:1_000_000}]),profile([{count:1_000_000,first:10}])).blocks;
  assert.ok(x.chanceJsBits>0&&x.chanceJsBits<1e-5);
});

test('optional run and model identities reject reused windows and incompatible weights without printing IDs',()=>{
  const a=profile(),b=profile([{count:10}]);
  a.run='a'.repeat(32);
  b.run=a.run.toUpperCase();
  assert.throws(()=>compareDemand(a,b),/different run/);
  b.run='b'.repeat(32);
  a.modelDigest='e'.repeat(64);b.modelDigest='f'.repeat(64);
  assert.throws(()=>compareDemand(a,b),/digests/);
  b.modelDigest=a.modelDigest.toUpperCase();
  const result=JSON.stringify(compareDemand(a,b));
  assert.doesNotMatch(result,/[ab]{32}|e{64}|identity is unavailable|digest is unavailable/i);
  const legacy=compareDemand(a,{...b,run:undefined,modelDigest:null});
  assert.match(legacy.cautions.join(' '),/identity is unavailable/);
  assert.match(legacy.cautions.join(' '),/digest is unavailable/);
  for(const invalid of [{run:0},{run:'short'},{run:'x'.repeat(32)},{modelDigest:{}},{modelDigest:''}])
    assert.throws(()=>compareDemand(a,{...b,...invalid}),/Invalid run or model identity/);
  assert.throws(()=>compareDemand(a,{...b,run:undefined,runId:a.run}),/different run/);
  assert.throws(()=>compareDemand(a,{...b,modelDigest:undefined,modelSha256:'f'.repeat(64)}),/digests/);
});

test('no stability claim is made from partial counts in either window',()=>{
  const a=profile(),b=profile([{first:5}]);
  for(const edit of [{complete:false,droppedBatches:0},{droppedBatches:1}]) {
    assert.throws(()=>compareDemand({...a,...edit},b),/Incomplete profile/);
    assert.throws(()=>compareDemand(a,{...b,...edit}),/Incomplete profile/);
  }
  const noPairs={...b,complete:true,droppedBatches:0,coactivations:[]};
  delete noPairs.batches[0].decodeMs;
  delete noPairs.blocks[0].routedMs;
  assert.deepEqual(compareDemand(a,noPairs).blocks,compareDemand(a,b).blocks);
});

test('Jensen-Shannon divergence in bits uses all IDs and no padding in underfilled rankings',()=>{
  const a=profile(),b=profile([{first:10}]);
  const r=compareDemand(a,b,512),[x]=r.blocks;
  assert.deepEqual([x.k,x.shared,x.jsBits,x.overlap,x.retained,x.oracle,x.retention],[10,0,1,0,0,1,0]);
  assert.equal(x.smallSample,true);
  assert.match(r.cautions.join(' '),/Small samples/);
  const partial=profile([{first:5}]);
  const [left]=compareDemand(a,partial,5).blocks;
  const [right]=compareDemand(partial,a,5).blocks;
  assert.ok(Math.abs(left.jsBits-.5)<1e-12);
  assert.equal(right.jsBits,left.jsBits);
  assert.deepEqual([left.tieA,left.tieB,left.shared,left.retained,left.oracle],[true,true,0,0,.5]);
  // Both top-five rankings resolve ties toward lower IDs. In reverse,
  // all five IDs selected from 5..14 are present in the 0..9 distribution.
  assert.deepEqual([right.shared,right.retained,right.oracle,right.retention],[0,.5,.5,1]);
});

test('multi-width demand evaluates the ranking learned from A on B, not the reverse',()=>{
  const a=profile([{rows:2},{rows:1,first:10}]),b=profile([{rows:1},{rows:3,first:10}]);
  const orig=structuredClone(a);
  const [x]=compareDemand(a,b).blocks;
  assert.equal(x.k,10);
  assert.deepEqual([x.usedA,x.usedB,x.covered,x.oracleCovered,x.retained,x.oracle,x.retention],[20,20,10,30,.25,.75,1/3]);
  assert.ok(x.jsBits>0&&x.jsBits<1);
  assert.equal(x.tieA||x.tieB,false);
  assert.equal(compareDemand(b,a).blocks[0].retention,.5);
  assert.deepEqual(a,orig);
});

test('matching uses block and phase, excludes unmatched work, and flags partial coverage',()=>{
  const model='mistral-5-flash-mxfp4';
  const a=profile([{block:4},{phase:'prefill'},{},{phase:'warmup'}],model);
  const b=profile([{phase:'prefill',first:10},{},{block:5}],model);
  const r=compareDemand(a,b);
  assert.deepEqual([r.complete,r.unmatchedA,r.unmatchedB],[false,2,1]);
  assert.deepEqual(r.blocks.map(x=>[x.block,x.phase,x.retained]),[[3,'prefill',0],[3,'verify',1]]);
  assert.match(r.cautions.join(' '),/Only matching/);
});

test('invalid inputs cannot become stability claims or disclose arbitrary values',()=>{
  const a=profile();
  for(const n of [0,1.5,513,-1,'10',NaN,Infinity]) assert.throws(()=>compareDemand(a,a,n),/ranking size/);
  assert.throws(()=>compareDemand(a,profile([{}],'mistral-5-flash-mxfp4')),/same model/);
  assert.throws(()=>compareDemand(a,profile([{block:4}])),/No shared/);
  assert.throws(()=>compareDemand(a,profile([{phase:'prefill'}])),/No shared/);
  const small=profile([{}],'synthetic-nano',4);
  assert.throws(()=>compareDemand(small,profile([{}],'synthetic-nano')),/geometry/);
  assert.throws(()=>compareDemand(small,small,97),/ranking size/);
  a.blocks[0].activationCounts[0]++;
  assert.throws(()=>compareDemand(a,profile()),/Invalid native/);
});
