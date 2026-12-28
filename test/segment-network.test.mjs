import test from 'node:test';
import assert from 'node:assert/strict';
import {header,ledger,maxContext,profiles,residential,routed} from '../runtime/wan/network.mjs';
import {networkCost} from '../runtime/wan/net-cost.mjs';
import {validateNetwork} from '../tools/spec-check.mjs';

const banks=Array.from({length:4},(_,i)=>({
  device:'Vulkan'+(i%2),blocks:routed.slice(7*i,7*i+7),segment:true
}));
const layout={version:2,segments:true,banks,devices:banks.map(w=>w.device)};
function frame(block,position,rows,seq=1,extended=position>=65536) {
  const b=Buffer.alloc(16);
  b.write(extended?'MSG2':'MSG1');
  b.writeUInt32LE(seq,4);
  b.writeUInt32LE(block,8);
  b.writeUInt32LE(extended?position*64+rows-1:position*65536+rows,12);
  return header(b,1);
}
function sweep(l,position,rows) {
  for(const [i,w] of banks.entries()) {
    const {worker,upMs,downMs}=l.admit(frame(w.blocks[0],position,rows));
    assert.equal(worker,i);
    l.record(upMs+downMs,1);
  }
}

test('MSG1 bounds span starts, sequence, context window and symmetric frame sizes',()=>{
  assert.deepEqual(frame(29,960,64),{segment:true,block:29,position:960,rows:64,
    upBytes:2359312,downBytes:2359312});
  assert.equal(frame(3,1023,1).upBytes,36880);
  assert.equal(frame(3,65535,64).position,65535);
  for(const args of [[4,0,1],[37,0,1],[3,0,0],[3,0,65],[3,0,1,2]])
    assert.throws(()=>frame(...args));
});

test('MSG2 is canonical only from position 65536 and accepts every width through the final token',()=>{
  assert.equal(maxContext,1048576);
  for(let rows=1;rows<=64;rows++) {
    for(const position of [65535,65536,maxContext-rows]) {
      const bytes=16+36864*rows;
      assert.deepEqual(frame(3,position,rows),{block:3,rows,upBytes:bytes,downBytes:bytes,segment:true,position});
    }
    assert.throws(()=>frame(3,65535,rows,1,true));
    assert.throws(()=>frame(3,maxContext-rows+1,rows));
  }
  assert.throws(()=>frame(3,0,1,1,true));
  assert.throws(()=>frame(4,65536,1));
  assert.throws(()=>frame(3,65536,1,2));
  assert.throws(()=>frame(3,2**26-1,64)); // All packed bits set.
});

test('four serial link charges include eight headers and four full trunk transfers each way',()=>{
  assert.deepEqual(networkCost(profiles.gig8,banks),{fixedUs:48000,rowUs:295});
  assert.deepEqual(networkCost(profiles.fiber,banks),{fixedUs:48001,rowUs:2359});
  assert.deepEqual(networkCost(profiles.cable,banks),{fixedUs:120022,rowUs:51118});
  const profile=residential({client:{upMbps:1000,downMbps:1000},workers:banks.map((_,i)=>
    ({rttMs:i+1,upMbps:100*(i+1),downMbps:2000}))});
  const reciprocal=4/1000+1/100+1/200+1/300+1/400;
  assert.deepEqual(networkCost(profile,banks),{
    fixedUs:Math.round(10000+8*16*reciprocal),rowUs:Math.round(8*36864*reciprocal)});
});

test('span ownership and every RPC in a sweep agree on protocol and position',()=>{
  assert.throws(()=>ledger(banks.slice(1),profiles.gig8));
  assert.throws(()=>ledger([...banks].reverse(),profiles.gig8));
  assert.throws(()=>ledger([{...banks[0],segment:false},...banks.slice(1)],profiles.gig8));
  const l=ledger(banks,profiles.loopback);
  assert.throws(()=>l.admit({...frame(3,0,1),segment:false}));
  assert.throws(()=>l.admit({...frame(3,0,1),upBytes:3168}));
  assert.throws(()=>l.admit(frame(12,0,1)));
  l.admit(frame(3,0,1)); l.record(0,1);
  assert.throws(()=>l.admit(frame(12,1,1)));
  assert.throws(()=>l.admit(frame(12,0,2)));
  assert.throws(()=>l.finish({promptTokens:1,generatedTokens:1}));
});

function trace(replay=0,positions=replay?[0,64,65,65,67]:[0,64,65,67]) {
  const l=ledger(banks,profiles.fiber);
  const steps=[{draft:3,accepted:1,committed:2,replay,ms:160},
    {draft:1,accepted:1,committed:2,replay:0,ms:90}];
  const row={promptTokens:65,generatedTokens:5,k:3,link:'fiber',passes:replay?3:2,
    steps,firstTokenMs:300,wallMs:600};
  const widths=replay?[64,1,4,2,2]:[64,1,4,2];
  widths.forEach((n,i)=>sweep(l,positions[i],n));
  row.network=l.finish(row);
  return row;
}
const report={count:28,layout,links:{fiber:profiles.fiber}};

test('ledger and timing replay retain positions when a speculative pass crosses 65536',()=>{
  const l=ledger(banks,profiles.loopback);
  const row={promptTokens:65535,generatedTokens:4,k:3,link:'loopback',passes:2,
    steps:[{draft:2,accepted:0,committed:1,replay:0,ms:5},
      {draft:1,accepted:1,committed:2,replay:0,ms:5}],firstTokenMs:4100,wallMs:4110};
  for(let p=0;p<row.promptTokens;p+=64) sweep(l,p,Math.min(64,row.promptTokens-p));
  sweep(l,65535,3);
  sweep(l,65536,2);
  row.network=l.finish(row);
  assert.deepEqual(row.network.groupPositions.slice(-3),[65472,65535,65536]);
  validateNetwork({...report,links:{loopback:profiles.loopback}},row);
});

test('segment trace counts true wire calls and executed blocks across prefill and rollback',()=>{
  for(const replay of [0,2]) {
    const row=trace(replay),net=row.network;
    const groups=replay?5:4;
    assert.deepEqual(net.groupPositions,replay?[0,64,65,65,67]:[0,64,65,67]);
    assert.equal(net.expertCalls,28*groups);
    assert.equal(net.calls,4*groups);
    assert.equal(net.prefillCalls,8);
    assert.equal(net.decodeCalls,4*(groups-2));
    assert.equal(net.siteRows,4*(71+replay));
    assert.equal(net.upBytes,16*net.calls+36864*net.siteRows);
    assert.equal(net.downBytes,net.upBytes);
    assert.equal(net.propagationMs,48*groups);
    assert.ok(net.workers.every(w=>w.calls===groups&&w.rows===71+replay&&w.blocks.length===7));
    validateNetwork(report,JSON.parse(JSON.stringify(row)));
  }
  assert.throws(()=>trace(0,[0,63,65,67]),/prefill position/);
  assert.throws(()=>trace(0,[0,64,65,69]),/rollback/);
  assert.throws(()=>trace(2,[0,64,65,67,67]),/rollback/);
});

test('saved segment reports independently reject altered counts, positions and timing',()=>{
  for(const change of [
    n=>n.groupPositions[1]--, n=>n.groupPositions[3]++, n=>n.groupPositions[4]++,
    n=>n.calls*=7, n=>n.expertCalls--, n=>n.siteRows++, n=>n.upBytes++, n=>n.downBytes--,
    n=>n.workers[3].calls++, n=>n.workers[0].rows++, n=>n.workers[2].blocks.reverse(),
    n=>delete n.workers[1].segment, n=>delete n.groupTimings, n=>delete n.groupPositions,
    n=>{ n.groupTimings[3].shapedMs--; n.groupTimings[4].shapedMs++; }
  ]) {
    const row=structuredClone(trace(2));
    change(row.network);
    assert.throws(()=>validateNetwork(report,row));
  }
});

test('surge adds 20 ms to four RPCs per affected pass, excluding both prefill batches',()=>{
  const profile={...profiles.surge,prefillGroups:2},l=ledger(banks,profile);
  sweep(l,0,64);
  sweep(l,64,1);
  for(let i=0;i<16;i++) sweep(l,65+i,1);
  const row={promptTokens:65,generatedTokens:17,k:0,link:'surge',passes:16,firstTokenMs:160,wallMs:3000,
    steps:Array.from({length:16},()=>({draft:0,committed:1,replay:0,ms:150}))};
  row.network=l.finish(row);
  assert.equal(row.network.propagationMs,18*4*12+8*4*20);
  validateNetwork({...report,links:{surge:profiles.surge}},row);
});
