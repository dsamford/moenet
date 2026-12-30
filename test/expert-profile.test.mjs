import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {writeFileSync,mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {renderProfile,summarizeProfile} from '../tools/expert-profile.mjs';

function sample() {
  const ms={mean:1.5,p50:1,p95:2};
  const profile={kind:'moenet-expert-stats-v1',model:'mistral-5-flash-mxfp4',device:0,arch:'gfx1201',backend:'hip',path:'matrix',
    overlap:true,helper:{block:3,device:1,firstExpert:320},batches:[],blocks:[],coactivations:[],secret:'private-sentinel'};
  for(const [phase,rows] of [['verify',2],['prefill',8],['verify',1]]){
    const activationCounts=Array(512).fill(0),first=phase==='verify'?300:0;
    for(let i=first;i<first+9;i++) activationCounts[i]=rows;
    activationCounts[511]=rows;
    profile.batches.push({phase,rows,count:1,rolledBackRows:Number(rows===1),decodeMs:ms});
    profile.blocks.push({block:3,phase,rows,count:1,selections:rows*10,activationCounts,helperBatches:1,helperSelections:rows,
      helperRows:rows,distinctExpertSum:10,routedMs:ms});
  }
  for(const [phase,rows,lo] of [['verify',3,300],['prefill',8,0]]) {
    const ids=[...Array.from({length:9},(_,i)=>lo+i),511];
    const top=ids.flatMap((id,i)=>ids.slice(i+1).map(other=>[id,other,rows]));
    profile.coactivations.push({block:3,phase,pairs:rows*45,distinctPairs:45,top});
  }
  return profile;
}

// Create exact same-row counts, including the native writer's top-64 limit.
function profileOf(rows) {
  const p=sample(),pairs=new Map(),b=p.blocks[0],shape=p.batches[0];
  b.activationCounts.fill(0);
  let delegated=0;
  for(const row of rows) {
    for(const [i,id] of row.entries()) {
      b.activationCounts[id]++;
      for(const other of row.slice(i+1)){
        const key=id*512+other;
        pairs.set(key,(pairs.get(key)??0)+1);
      }
    }
    if(row.includes(511)) delegated++;
  }
  Object.assign(shape,{rows:1,count:rows.length});
  Object.assign(b,{rows:1,count:rows.length,helperBatches:delegated,helperRows:delegated,helperSelections:delegated,
    selections:rows.length*rows[0].length,distinctExpertSum:rows.length*rows[0].length});
  const top=Array.from(pairs,([code,n])=>[Math.floor(code/512),code%512,n])
    .sort((a,b)=>b[2]-a[2]||a[0]-b[0]||a[1]-b[1]).slice(0,64);
  return {...p,batches:[shape],blocks:[b],coactivations:[{block:3,phase:'verify',
    pairs:rows.length*rows[0].length*(rows[0].length-1)/2,distinctPairs:pairs.size,top}]};
}

test('activation summary combines widths only within a phase and never combines latency quantiles',()=>{
  const report=summarizeProfile(sample(),2),b=report.blocks.find(x=>x.phase==='verify');
  assert.equal(report.batches.length,3);
  assert.equal(report.blocks.length,2);
  assert.deepEqual([b.selections,b.hot,b.unused],[30,10,502]);
  assert.deepEqual(b.mostUsed,[[300,3],[301,3]]);
  assert.deepEqual(b.strongest,[[300,301,3],[300,302,3]]);
  assert.deepEqual(b.widths.map(w=>[w.rows,w.meanDistinct,w.helperSelections,w.routedMs.p95]),[[1,10,1,2],[2,10,2,2]]);
  assert.match(renderProfile(report),/helper GPU 1 .+calls 1\/1/);
  assert.doesNotMatch(JSON.stringify(report),/activationCounts|private-sentinel/);
});

test('reject unmatched phase, shape, pair, timing and selection counts',()=>{
  for(const update of [p=>p.coactivations.pop(),p=>p.blocks.push(p.blocks[0]),p=>p.batches[0].phase='private',
    p=>p.coactivations[0].top[0]=[300,300,1],p=>p.coactivations[0].top[0]=[300,311,1],
    p=>p.blocks[0].activationCounts[0]++,p=>p.blocks[0].routedMs.p95=-1,p=>p.device=-1]){
    const p=sample();
    update(p);
    assert.throws(()=>summarizeProfile(p));
  }
});

test('separate rare selections from unseen IDs and attribute each product to exactly one GPU',()=>{
  const row=[0,1,2,3,4,5,6,7,8,511],rare=[...row.slice(0,8),9,511];
  const report=summarizeProfile(profileOf([...Array(104).fill(row),rare]),64),b=report.blocks[0];
  assert.deepEqual([b.observedRows,b.selections,b.hot,b.cold,b.unused],[105,1050,10,1,501]);
  assert.deepEqual(b.coldest,[[9,1]]);
  assert.deepEqual(b.devices.map(g=>[g.device,g.firstExpert,g.lastExpert,g.selections,g.hot,g.cold,g.unused]),
    [[0,0,319,945,9,1,310],[1,320,511,105,1,0,191]]);
  assert.deepEqual(b.devices[0].coldest,[[9,1]]);
  assert.deepEqual(b.devices[1].coldest,[]);
  assert.deepEqual(b.devices[1].mostUsed,[[511,105]]);
  const c=b.coactivation;
  assert.equal(c.exportedEvents,105*45);
  assert.equal(c.truncated,false);
  assert.deepEqual(c.top.find(p=>p.experts[0]===9&&p.experts[1]===511),
    {experts:[9,511],devices:[0,1],count:1,jaccard:1/105});
  assert.match(renderProfile(report),/Coldest observed  9 × 1/);
  assert.match(renderProfile(report),/9\+511 × 1 \(Jaccard 0\.010, split\)/);
});

test('distinguish native pair truncation from the CLI limit and flag insufficient activation evidence',()=>{
  const rows=[[0,1,2,3,4,5,6,7,8,9],[10,11,12,13,14,15,16,17,18,19]];
  const p=profileOf(rows),report=summarizeProfile(p,1),b=report.blocks[0],c=b.coactivation;
  assert.deepEqual([c.pairs,c.distinctPairs,c.exportedPairs,c.exportedEvents,c.truncated,c.top.length],[90,90,64,64,true,1]);
  assert.deepEqual(b.coldest,[]);
  assert.match(renderProfile(report),/Too few observations/);
  assert.match(renderProfile(report),/Exported pairs 64\/90  events 64\/90  truncated/);
  for(const change of [x=>x.coactivations[0].distinctPairs--,x=>x.coactivations[0].top.pop(),
    x=>x.coactivations[0].top[1]=x.coactivations[0].top[0],x=>x.helper.device=0,
    x=>x.blocks[0].helperSelections++,x=>x.blocks[0].helperRows++,x=>x.blocks[0].helperBatches++]) {
    const copy=structuredClone(p);
    change(copy);
    assert.throws(()=>summarizeProfile(copy));
  }
});

test('only concurrent snapshots with both event intervals expose measured overlap',()=>{
  const p=sample(),b=p.blocks[0];
  b.mainMs={mean:2,p50:1.25,p95:2};
  assert.throws(()=>summarizeProfile(p));
  b.overlapMs={mean:0.6,p50:0.5,p95:0.7};
  const report=summarizeProfile(p);
  assert.deepEqual(report.blocks[0].widths[1].overlapMs,b.overlapMs);
  assert.ok(!Object.hasOwn(report.blocks[0].widths[0],'overlapMs'));
  assert.match(renderProfile(report),/main ms 2\.000.*overlap ms 0\.600/);
  assert.throws(()=>summarizeProfile({...p,overlap:false}));
  b.overlapMs.mean=1.6;
  assert.throws(()=>summarizeProfile(p));
});

test('synthetic checkers use 4 of 96 or 10 of 24, with production shapes unchanged',()=>{
  for(const model of ['synthetic-nano','synthetic-flash']) for(const [k,n] of [[4,96],[10,24]]) {
    const p={...profileOf([Array.from({length:k},(_,i)=>i)]),model,helper:undefined};
    const summary=summarizeProfile(p);
    assert.deepEqual([summary.topK,summary.experts,summary.blocks[0].unused],[k,n,n-k]);
    if(k===4) assert.throws(()=>summarizeProfile({...p,model:'mistral-5-nano-mxfp4'}));
    p.blocks[0].activationCounts[0]=0;
    p.blocks[0].activationCounts[n]=1;
    assert.throws(()=>summarizeProfile(p));
  }
});

test('offline command keeps input files separate and suppresses paths and raw values on errors',t=>{
  const cwd=mkdtempSync(join(tmpdir(),'moenet-private-sentinel-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const cli=fileURLToPath(new URL('../tools/expert-profile.mjs',import.meta.url));
  const run=(...args)=>spawnSync(process.execPath,[cli,...args],{cwd,encoding:'utf8',windowsHide:true});
  const nano={...sample(),model:'mistral-5-nano-mxfp4',backend:'cuda',arch:'sm_120',overlap:false,helper:undefined};
  for(const b of nano.blocks) b.helperSelections=b.helperBatches=b.helperRows=0;
  writeFileSync(join(cwd,'a.json'),JSON.stringify(sample()));
  writeFileSync(join(cwd,'b.json'),JSON.stringify(nano));
  const ok=run('--json','--top','1','a.json','b.json');
  assert.equal(ok.status,0,ok.stderr);
  assert.deepEqual(JSON.parse(ok.stdout).map(p=>[p.backend,p.device,p.blocks[0].strongest.length]),[['hip',0,1],['cuda',0,1]]);
  assert.doesNotMatch(ok.stdout,/private-sentinel/);
  for(const args of [['private-sentinel.json'],['--top','0','a.json']]){
    const bad=run(...args);
    assert.equal(bad.status,1);
    assert.equal(bad.stdout,'');
    assert.doesNotMatch(bad.stderr,/private-sentinel/);
  }
});
