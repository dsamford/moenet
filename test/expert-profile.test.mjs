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
