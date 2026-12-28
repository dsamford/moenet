import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {compareCompact,weightReport,wireStats,sensitivity} from '../tools/compact.mjs';
import {check} from '../tools/spec-check.mjs';
import {profiles,residential} from '../runtime/wan/network.mjs';

const read=file=>JSON.parse(readFileSync(new URL(file,import.meta.url)));
const local=read('../results/compact-local.json');
const base=read('../results/compact-base.json');
const compact=read('../results/compact-raw.json');
const wire=read('../results/compact-wire.json');

test('three matched live segment runs preserve local greedy logits and recovery',()=>{
  const summary=compareCompact(local,base,compact,wire);
  assert.equal(summary.length,14);
  assert.deepEqual(local.inputs,read('../tools/responsive-prompts.json'));
  assert.equal(local.rows.length,8);
  assert.deepEqual(base.links,{residential:residential(read('../tools/residential.json')),
    cable:profiles.cable,gig8:profiles.gig8,surge:profiles.surge});
  for(const report of [base,compact,wire]) {
    assert.equal(report.count,28);
    assert.equal(report.rows.length,16);
    assert.equal(report.placement,'simulated');
    assert.deepEqual(report.recovery.network.groupPositions,[0,35,36,38,41,45]);
    assert.deepEqual(report.recovery.steps.slice(0,4).map(s=>s.trimmed),[3,2,1,0]);
    for(const r of report.rows) {
      assert.equal(r.cap,64);
      assert.equal(r.k,'responsive');
      assert.equal(r.generatedTokens,r.workload==='inventory'?28:64);
      assert.ok(r.matchesLogits&&r.matchesGreedy);
      assert.equal(r.network.calls,4*(1+r.passes));
      assert.equal(r.network.expertCalls,28*(1+r.passes));
      assert.equal(r.replayRows,0);
      if(report===wire) {
        const stats=wireStats(r,true);
        assert.ok(stats.actual<stats.raw&&stats.prefill<stats.rawPrefill);
        assert.ok(stats.linkSavedMs>0&&stats.client>0&&stats.workers>0);
        assert.equal(r.network.wireBytes.length,r.network.calls);
      } else assert.equal(r.network.wireBytes,undefined);
    }
  }
});

test('compact file assignment eliminates the four replicated spine copies',()=>{
  const weights=weightReport(base,wire);
  assert.deepEqual(weights.map(w=>w.newTensors),[118,225,225,240,240]);
  assert.equal(weights.reduce((n,w)=>n+w.oldTensors,0),1048+4*992);
  assert.equal(weights.reduce((n,w)=>n+w.newTensors,0),1048);
  assert.ok(weights.every(w=>w.savedBytes>0&&w.newGiB<7));
  assert.equal(wire.decoderTensorBytes,compact.decoderTensorBytes);
  assert.ok(wire.decoderTensorBytes<base.decoderTensorBytes);
  assert.deepEqual(wire.layout.allocation.weightBytes,weights.map(w=>w.newBytes+w.headBytes));
});

test('compact comparison rejects missing traffic, incorrect sizes and inconsistent files',()=>{
  for(const mutate of [
    m=>m.layout.banks[0].tensors++,
    m=>m.layout.banks[1].codec='raw',
    m=>m.rows[0].network.wireBytes.pop(),
    m=>m.rows[0].network.wireBytes[0][0]++,
    m=>m.rows[0].network.wireBytes[0][1]=0,
    m=>m.rows[0].logitHashes[2]='a'.repeat(64),
    m=>m.rows[0].network.groupPositions[2]++
  ]) {
    const corrupt=structuredClone(wire);
    mutate(corrupt);
    assert.throws(()=>check(local,corrupt));
  }
  const altered=structuredClone(wire);
  altered.layout.banks[0].sha256='aa'.repeat(32);
  assert.throws(()=>compareCompact(local,base,compact,altered),/Weight files/);
  const bad=structuredClone(wire.rows[0]);
  bad.network.peerCodecMs=bad.wallMs;
  assert.throws(()=>wireStats(bad,true),/worker codec/);
  assert.throws(()=>compareCompact(local,base,compact,compact));
});
test('link sensitivity subtracts both codec clocks and only reprices observed application bytes',()=>{
  const links=sensitivity(wire);
  const codecMs=wire.rows.reduce((sum,r)=>sum+r.network.coordinatorCodecMs+r.network.peerCodecMs,0)/wire.rows.length;
  assert.equal(links.at(-1).upMbps,8000);
  for(const [i,x] of links.entries()) {
    assert.ok(x.uploadMs>0&&x.downloadMs>0);
    assert.ok(Math.abs(codecMs-x.codecMs)<1e-6);
    assert.equal(x.netSavingMs,x.uploadMs+x.downloadMs-x.codecMs);
    if(i>0) assert.ok(x.netSavingMs<links[i-1].netSavingMs);
  }
});
test('compressed full-size prefill and second batch preserve logits after recovery',()=>{
  const reference=read('../results/segments-prefill-local.json');
  const run=read('../results/compact-prefill.json');
  assert.equal(check(reference,run).length,1);
  const [row]=run.rows;
  assert.equal(row.generatedTokens,32);
  assert.deepEqual(row.network.groupRows.slice(0,2),[64,45]);
  assert.deepEqual(row.network.groupPositions.slice(0,3),[0,64,109]);
  assert.deepEqual(run.recovery.network.groupPositions,[0,64,109,110,112,115,119]);
  assert.equal(row.network.expertCalls,336);
  const stats=wireStats(row,true);
  assert.equal(stats.fallbacks,0);
  assert.ok(stats.prefill<stats.rawPrefill);
});
