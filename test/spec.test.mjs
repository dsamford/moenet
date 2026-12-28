import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {validate} from '../runtime/wan/decoder.mjs';
import {validateLayout,placement,selectBanks} from '../runtime/wan/layout.mjs';
import {pinned,config,sequence,compare} from '../runtime/wan/suite.mjs';
import {ledger,profiles,residential} from '../runtime/wan/network.mjs';
import {check} from '../tools/spec-check.mjs';

const trial={promptTokens:5,generatedTokens:6,tokens:[1,2,3,4,5,6],wallMs:7,firstTokenMs:2,
  steps:[{draft:3,accepted:1,committed:2,replay:2},{draft:2,accepted:2,committed:3,replay:0}]};

test('verification tracks corrected token, state replay and bonus separately',()=>{
  const s=validate(trial,3,6);
  assert.equal(s.drafted,5);
  assert.equal(s.acceptance,.6);
  assert.equal(s.committedPerPass,5/3);
  assert.equal(s.replayRows,2);
  for(const change of [{replay:0},{committed:1},{draft:4},{accepted:3}]) {
    const bad=structuredClone(trial);
    Object.assign(bad.steps[0],change);
    assert.throws(()=>validate(bad,3,6),/rollback/);
  }
  assert.throws(()=>validate({...trial,generatedTokens:7},3,7));
  assert.throws(()=>validate({...trial,wallMs:Infinity},3,6));
});

test('first-token end of generation and accepted end token stop before a bonus',()=>{
  const base={...trial,tokens:[7],steps:[],generatedTokens:1};
  assert.equal(validate(base,0,5).passes,0);
  const end={...base,tokens:[7,2],generatedTokens:2,steps:[{draft:2,accepted:1,committed:1,replay:0}]};
  assert.equal(validate(end,2,5).accepted,1);
});

test('every assigned bank receives matching prefill, verification and replay batches',()=>{
  function collect(sizes) {
    const l=ledger([{device:'Vulkan0',blocks:[3]},{device:'Vulkan1',blocks:[5]}],profiles.cable);
    for(const rows of sizes) for(const block of [3,5]) {
      const f={block,rows,upBytes:16+3152*rows,downBytes:16+3072*rows};
      const {upMs,downMs}=l.admit(f);
      l.record(upMs+downMs,1);
    }
    return l.finish(trial);
  }
  const result=collect([5,4,2,3]);
  assert.equal(result.calls,8);
  assert.equal(result.decodeRows,9);
  assert.equal(result.propagationMs,240);
  assert.deepEqual(result.workers.map(w=>w.rows),[14,14]);
  assert.throws(()=>collect([5,4,3]),/replay/);
  assert.throws(()=>collect([5,4,1,3]),/replay/);
});

const distributed=['--dir','nano','--control','local.json','--out','runs.json'];
test('auto places banks across enabled vendors with room for scratch, mixed fails explicitly',()=>{
  const inventory=['amd','nvidia'].map((vendor,i)=>({vendor,id:'Vulkan'+i,freeMiB:12000}));
  const banks=Array(4).fill({bytes:5*2**30});
  assert.deepEqual(selectBanks('auto',banks,inventory),['Vulkan0','Vulkan1','Vulkan0','Vulkan1']);
  inventory[0].freeMiB=512;
  assert.deepEqual(selectBanks('auto',banks,inventory),Array(4).fill('CPU'));
  assert.throws(()=>selectBanks('mixed',banks,inventory));
  assert.deepEqual(selectBanks('Vulkan0,Vulkan0',banks.slice(0,2),[]),['Vulkan0','Vulkan0']);
});

test('bandwidth sweep fixes RTT and return rate, alternates ordering, rejects mixed simulation and internet',()=>{
  const c=config([...distributed,'--up','5,100,8000','--runs','2']);
  assert.deepEqual(c.links.up8000,{upMbps:8000,rttMs:30,downMbps:300});
  assert.deepEqual(sequence(c).map(r=>r.k),[0,8,8,0,0,8,8,0,0,8,8,0]);
  for(const bad of [['--up','8001'],['--up','0'],['--links','missing'],['--widths','17'],
    ['--peers','network.json','--links','fiber'],['--bank-nodes','0,1'],['--workloads','unknown']])
    assert.throws(()=>config([...distributed,...bad]));
  assert.deepEqual(config([...distributed,'--peers','peers.json']).links,{internet:profiles.loopback});
  assert.throws(()=>config(['--model','file','--out','r.json','--widths','8']));
});

test('each physical path charges the slower uplink and downlink at each end',()=>{
  const profile=residential({client:{upMbps:1000,downMbps:200},workers:[
    {rttMs:30,upMbps:10,downMbps:300},{rttMs:60,upMbps:8000,downMbps:8000}]});
  assert.deepEqual(profile.paths,[{rttMs:30,upMbps:300,downMbps:10},{rttMs:60,upMbps:1000,downMbps:200}]);
  const owners=[3,4].map(b=>({device:'CPU',blocks:[b]}));
  assert.throws(()=>ledger(owners.slice(0,1),profile));
  const l=ledger(owners,profile);
  for(const block of [3,4]) {
    const {upMs,downMs}=l.admit({block,rows:1,upBytes:3168,downBytes:3088});
    l.record(upMs+downMs,0);
  }
  const r=l.finish({promptTokens:1,generatedTokens:1,steps:[]});
  assert.equal(r.propagationMs,90);
  const serial=8/1000*(3168*(1/300+1/1000)+3088*(1/10+1/200));
  assert.ok(Math.abs(r.serializationMs-serial)<1e-8);
  assert.throws(()=>residential({...profile,workers:[]}));
});

test('weight limits include all banks placed on the same remote node',()=>{
  const m={version:1,modelSha256:pinned,modelBytes:26760020512,spine:'spine.gguf',spineSha256:pinned,
    spineBytes:12,spineTensors:1044,banks:[3,7].map((b,i)=>({
      blocks:[b],file:'bank-'+i+'.gguf',bytes:9,tensors:2,sha256:pinned}))};
  assert.equal(validateLayout(m,16,pinned),2);
  assert.deepEqual(placement(m,16).weightBytes,[12,9,9]);
  assert.deepEqual(placement(m,18,[1,1]).weightBytes,[12,18]);
  assert.throws(()=>placement(m,16,[1,1]),/Combined/);
  assert.throws(()=>placement(m,16,[1]),/placement/);
  assert.throws(()=>validateLayout(m,10,pinned),/budget/);
  m.banks[1].blocks=[3];
  assert.throws(()=>validateLayout(m,16,pinned));
});

test('comparisons use the median reference and exclude inconsistent or different tokens',()=>{
  const greedy={workload:'copy',promptTokens:4,cap:3,generatedTokens:3,tokenHash:'a',k:0,wallMs:3};
  const other={...greedy,wallMs:5};
  const row={...greedy,k:2,wallMs:2};
  compare([row],[greedy,other]);
  assert.equal(row.speedupVsLocalGreedy,2);
  other.tokenHash='b';
  compare([row],[greedy,other]);
  assert.equal(row.speedupVsLocalGreedy,null);
  assert.equal(row.matchesGreedy,false);
  assert.throws(()=>compare([row],[]));
});

test('recorded full Nano trial has auditable token IDs, byte counts and timings',()=>{
  const load=n=>JSON.parse(readFileSync(new URL('../results/spec-'+n+'.json',import.meta.url),'utf8'));
  const local=load(0),full=load(28);
  assert.equal(check(local,full).length,6);
  full.rows[0].network.upBytes++;
  assert.throws(()=>check(local,full));
  full.rows[0].network.upBytes--;
  full.rows[1].tokens[0]++;
  assert.throws(()=>check(local,full));
});
