import test from 'node:test';
import assert from 'node:assert/strict';
import {ledger,profiles,residential} from '../runtime/wan/network.mjs';
import {checkTiming} from '../tools/group-timing.mjs';

// Interleave two banks over three blocks. A 65-token prompt requires two
// groups. Reject two positions in the first verification batch.
function fixture({profile=profiles.latency,replay=false,early=false}={}) {
  const l=ledger([{device:'CPU',blocks:[3,5]},{device:'CPU',blocks:[4]}],profile);
  const steps=early?[]:[
    {draft:3,accepted:1,committed:2,replay:replay?2:0,ms:replay?220:120},
    {draft:1,accepted:1,committed:2,replay:0,ms:130}
  ];
  if(!replay) steps.forEach((s,i)=>{s.targetUs=103000+i*5000;});
  const row={k:replay?3:'online',promptTokens:65,generatedTokens:early?1:5,steps,
    firstTokenMs:210,wallMs:early?210:replay?560:460};
  const batches=early?[64,1]:replay?[64,1,4,2,2]:[64,1,4,2];
  for(const [i,rows] of batches.entries()) {
    for(const block of [3,4,5]) {
      const {upMs,downMs}=l.admit({block,rows,upBytes:16+3152*rows,downBytes:16+3072*rows});
      l.record(upMs+downMs,i+1);
    }
  }
  row.network=l.finish(row);
  return row;
}

test('each graph pass accumulates all callbacks in one ordered timing record',()=>{
  const row=fixture();
  assert.deepEqual(row.network.groupRows,[64,1,4,2]);
  assert.deepEqual(row.network.groupTimings,[3,6,9,12].map(serviceMs=>({shapedMs:90,serviceMs})));
  assert.equal(row.network.serviceMs,30);
  assert.equal(row.network.shapedMs,360);
  checkTiming(row);
});

test('online distributed rows require timings, older traces and local runs remain readable',()=>{
  const row=fixture();
  delete row.network.groupTimings;
  assert.throws(()=>checkTiming(row),/group timings/);
  checkTiming({...row,k:'net'});
  checkTiming({...row,network:undefined});
});

test('prefill timing covers the entire prompt even when the first token ends generation',()=>{
  const row=fixture({early:true});
  checkTiming(row);
  row.firstTokenMs=188; // Both halves fit separately but the sum is 189 ms.
  assert.throws(()=>checkTiming(row),/Prefill/);
});

test('coordinator, target, step and request clocks bound the same work',()=>{
  const row=fixture();
  // Move time between groups while preserving every global total.
  row.network.groupTimings[1].serviceMs-=5;
  row.network.groupTimings[2].serviceMs+=5;
  assert.throws(()=>checkTiming(row),/exceeds target/);
  for(const t of [undefined,0,-1,103000.5,NaN,Infinity]) {
    const bad=fixture();
    bad.steps[0].targetUs=t;
    assert.throws(()=>checkTiming(bad),/target timer/);
  }
  const slow=fixture();
  slow.steps[0].targetUs=121000;
  assert.throws(()=>checkTiming(slow),/step time/);
  assert.throws(()=>checkTiming({...fixture(),wallMs:420}),/request time/);
});

test('group durations reconcile with coordinator and worker totals independently',()=>{
  for(const change of [
    n=>n.groupTimings.pop(),
    n=>n.groupTimings.push({shapedMs:0,serviceMs:0}),
    n=>n.groupRows[2]--,
    n=>n.groupTimings[0].shapedMs=Infinity,
    n=>n.groupTimings[2].serviceMs=-1,
    n=>n.groupTimings[2].serviceMs++,
    n=>n.groupTimings[2].shapedMs++,
    n=>n.workers[0].serviceMs++,
    n=>n.serviceMs++,
    n=>n.shapedMs++
  ]) {
    const row=fixture();
    change(row.network);
    assert.throws(()=>checkTiming(row));
  }
});

test('each residential group pays its own path delays and full evaluated width',()=>{
  const profile=residential({client:{upMbps:1000,downMbps:200},workers:[
    {rttMs:1,downMbps:1000,upMbps:100},{rttMs:5,downMbps:1000,upMbps:50}
  ]});
  const row=fixture({profile});
  checkTiming(row);
  const g=row.network.groupTimings;
  g[2].shapedMs-=0.5;
  g[3].shapedMs+=0.5;
  assert.throws(()=>checkTiming(row),/link delays/);
});

test('unshaped connections retain service time and cannot claim simulated delay',()=>{
  const row=fixture({profile:profiles.loopback});
  checkTiming(row);
  row.network.groupTimings[0].shapedMs++;
  row.network.shapedMs++;
  assert.throws(()=>checkTiming(row),/unshaped/);
});

test('checkpoint replay and its verifier both consume time in the same step',()=>{
  const row=fixture({replay:true});
  checkTiming(row);
  row.steps[0].ms=110;
  assert.throws(()=>checkTiming(row),/step time/);
});
