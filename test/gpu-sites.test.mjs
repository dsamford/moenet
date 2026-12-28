import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gpuPlan} from '../tools/gpu-plan.mjs';
import {checkInventory,checkLayout,evidence,referenceFor} from '../tools/gpu-sites.mjs';
import {stageFixture} from '../tools/native-long.mjs';
import {chainHello,verifyHello} from '../runtime/wan/chain-protocol.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {launch} from '../runtime/wan/transport.mjs';

const data=async name=>JSON.parse(await readFile(new URL('../results/'+name+'.json',import.meta.url)));
const {layout}=await data('paired-direct');
const owners=layout.banks.map((b,i)=>({blocks:b.blocks,chain:true,compact:true,segment:true,context:1048576,
  strictGpu:true,device:i<2?'Vulkan0':'Vulkan1'}));

test('one million prompt tokens and the full window have distinct verified inputs',async()=>{
  for(const [n,sha] of [[1000000,'b33c7d4f3927993e7710979027bf2245af3ee1dd2181b40067f189e7d3c9e13c'],
    [1048560,'38fb54e1a3f2956faa43dbaeaa310688cfbcee56455f4a58f1a5f5cd9ce1ca10']]) {
    const f=await stageFixture(n);
    assert.equal(createHash('sha256').update(f.inputs.check).digest('hex'),sha);
    assert.equal(f.context,1048576);
    assert.equal(f.promptTokens+f.cap,gpuPlan(n).reservedPositions);
  }
});

test('strict chain does not accept an old worker, CPU, different adapter, or an interop process',()=>{
  const rates=Array(5).fill(1000);
  const hello=chainHello(layout,owners,rates);
  for(const [i,o] of owners.entries()) {
    verifyHello(hello,layout,i,o);
    assert.throws(()=>verifyHello(hello,layout,i,{...o,strictGpu:false}));
    assert.throws(()=>verifyHello(hello,layout,i,{...o,device:'Vulkan2'}));
    assert.throws(()=>launch(o,'',2,{interop:true}));
  }
  for(const patch of [{device:'CPU'},{strictGpu:false}])
    assert.throws(()=>chainHello(layout,[{...owners[0],...patch},...owners.slice(1)],rates));
  const frame=Buffer.alloc(24);
  frame.write('RDY2');
  frame.writeUInt32LE(7,4);
  frame.writeUInt32LE(1048576,8);
  frame.writeBigUInt64LE(2700000000n,16);
  assert.throws(()=>segmentReady(frame,owners[0]));
  frame.write('RDG3');
  assert.equal(segmentReady(frame,owners[0]).cpuProfile,'vulkan-strict-v1');
  assert.throws(()=>segmentReady(frame,{...owners[0],device:'CPU'}));
  assert.throws(()=>segmentReady(frame,{...owners[0],strictGpu:false}));
});

test('preflight rejects device substitutions and insufficient available memory',()=>{
  const plan=gpuPlan();
  for(const site of ['windows','linux']) {
    const cfg={site,windowsDevice:'Vulkan0',linuxDevice:'Vulkan0'};
    const entry={id:'Vulkan0',name:plan.sites[site].gpu,type:'GPU',freeBytes:30*2**30,totalBytes:32*2**30};
    const check=patch=>checkInventory({kind:'moenet-vulkan-info-v1',devices:[{...entry,...patch}]},cfg,plan);
    assert.equal(check({}).id,'Vulkan0');
    for(const patch of [{name:'software'},{type:'IGPU'},{freeBytes:1024},{id:'Vulkan3'}])
      assert.throws(()=>check(patch));
  }
});

test('offline route audit with synthetic eight-row accounting keeps execution separate from parity',async()=>{
  const record=await data('native-stage-16384'),fixture=await stageFixture(16384),plan=gpuPlan(16384);
  const ref=referenceFor(record,fixture);
  assert.throws(()=>referenceFor(record,{...fixture,promptTokens:1000000}));
  const m=structuredClone(layout);
  delete m.devices;
  for(const b of m.banks){delete b.codec;delete b.chain;}
  checkLayout(m);
  m.banks[2].sha256='0'.repeat(64);
  assert.throws(()=>checkLayout(m));
  const row=structuredClone(record.mixed);
  const batches=Array.from({length:2048},(_,i)=>[i*8,8]).concat(row.batches.slice(256));
  for(const step of row.steps) step.replay=0;
  row.network={groupPositions:batches.map(b=>b[0]),groupRows:batches.map(b=>b[1]),
    workers:owners.map(o=>({...o,calls:batches.length}))};
  const check=control=>evidence(row,fixture,plan,owners,control);
  assert.equal(check().localParity,null);
  assert.equal(check(ref).localParity,true);
  row.prefixes[190][2]='b'.repeat(64);
  assert.equal(check(ref).localParity,false);
  row.network.groupPositions[2048]--;
  assert.throws(()=>check(ref));
});
