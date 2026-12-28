import test from 'node:test';
import assert from 'node:assert/strict';
import {assign,cost,extraRttMs,ledger,profiles} from '../runtime/wan/network.mjs';
import {networkCost} from '../runtime/wan/net-cost.mjs';
import {checkTiming} from '../tools/group-timing.mjs';

const banks=assign(['CPU','CPU','CPU','CPU']);
const blocks=banks.flatMap(b=>b.blocks).sort((a,b)=>a-b);
const frame=(block,rows)=>({block,rows,upBytes:16+3152*rows,downBytes:16+3072*rows});
const close=(actual,expected)=>assert.ok(Math.abs(actual-expected)<1e-8,`${actual} vs ${expected}`);

// Use the exact waits returned to the two transport shaping calls. No clocks
// or sockets are needed to exercise the ledger.
function trace({prompt=3,passes=16,profile=profiles.surge,prefill}={}) {
  const l=ledger(banks,profile,prefill);
  const steps=Array.from({length:passes},(_,i)=>({
    draft:i%3+1,committed:1,replay:0,targetUs:1100000,ms:1200
  }));
  const row={k:'responsive',promptTokens:prompt,generatedTokens:passes+1,steps,
    firstTokenMs:450*Math.ceil(prompt/64)};
  row.wallMs=row.firstTokenMs+1200*passes;
  const waits=[];
  function sweep(rows) {
    const group=[];
    for(const block of blocks) {
      const f=frame(block,rows);
      const {upMs,downMs}=l.admit(f);
      group.push({upMs,downMs,...f});
      l.record(upMs+downMs,1);
    }
    waits.push(group);
  }
  for(let left=prompt;left>0;left-=64) sweep(Math.min(left,64));
  for(const step of steps) sweep(step.draft+1);
  row.network=l.finish(row);
  return {row,waits};
}

test('surge leaves the initial link prices and per-row serialization unchanged',()=>{
  assert.deepEqual(networkCost(profiles.surge,banks),networkCost(profiles.gig8,banks));
  for(const rows of [1,4,64])
    assert.deepEqual(cost(profiles.surge,frame(3,rows)),cost(profiles.gig8,frame(3,rows)));
  const surge=trace().row.network;
  const steady=trace({profile:profiles.gig8}).row.network;
  assert.equal(surge.serializationMs,steady.serializationMs);
  assert.equal(surge.propagationMs-steady.propagationMs,4480);
  close(surge.shapedMs-steady.shapedMs,4480);
  assert.equal(extraRttMs(profiles.gig8,8),0);
});

test('all 28 blocks get ten additional milliseconds per direction on passes 7 through 14',()=>{
  const {row,waits}=trace();
  // One prefill followed by 16 decode passes.
  const halves=[6,6,6,6,6,6,6,16,16,16,16,16,16,16,16,6,6];
  assert.equal(waits.length,halves.length);
  for(const [i,group] of waits.entries()) {
    assert.equal(group.length,28);
    assert.equal(extraRttMs(profiles.surge,i+1),2*halves[i]-12);
    for(const f of group) {
      close(f.upMs,halves[i]+f.upBytes/1e6);
      close(f.downMs,halves[i]+f.downBytes/1e6);
    }
  }
  checkTiming(row);
});

test('early termination charges only observed passes and each request starts fresh',()=>{
  for(const [passes,affected] of [[0,0],[6,0],[7,1],[10,4],[14,8],[15,8],[1,0]]) {
    const {row}=trace({passes});
    assert.equal(row.network.propagationMs,28*(12*(1+passes)+20*affected));
    checkTiming(row);
  }
});

test('explicit prefill count handles a final prefill batch as short as one token',()=>{
  const profile={...profiles.surge,prefillGroups:3};
  const {row}=trace({prompt:129,profile});
  assert.deepEqual(row.network.groupRows.slice(0,3),[64,64,1]);
  assert.equal(extraRttMs(profile,9),0);
  assert.equal(extraRttMs(profile,10),20);
  assert.equal(extraRttMs(profile,17),20);
  assert.equal(extraRttMs(profile,18),0);
  const explicit=trace({prompt:129,prefill:3}).row;
  assert.deepEqual(row.network.groupTimings,explicit.network.groupTimings);
  checkTiming(row);
  assert.throws(()=>trace({prompt:129}),/prefill group count/);
  assert.throws(()=>trace({prefill:0}),/Invalid group count/);
});

test('unchanged global totals cannot conceal a missing delay on a surge pass',()=>{
  const {row}=trace();
  const g=row.network.groupTimings;
  g[7].shapedMs-=20;
  g[6].shapedMs+=20;
  assert.throws(()=>checkTiming(row),/configured link delays/);
});

test('both timing-driven modes require per-pass evidence even on steady links',()=>{
  for(const k of ['online','responsive']) {
    const {row}=trace({profile:profiles.gig8});
    row.k=k;
    checkTiming(row);
    row.steps[0].targetUs=200000;
    assert.throws(()=>checkTiming(row),/exceeds target/);
    delete row.network.groupTimings;
    assert.throws(()=>checkTiming(row),/group timings/);
  }
});
