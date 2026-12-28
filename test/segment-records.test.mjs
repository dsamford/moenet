import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {compareSegments,linkSweep} from '../tools/segments.mjs';
import {check} from '../tools/spec-check.mjs';
import {profiles,residential,routed} from '../runtime/wan/network.mjs';

const read=file=>JSON.parse(readFileSync(new URL(file,import.meta.url)));
const local=read('../results/segments-local.json');
const bank=read('../results/segments-bank.json');
const spans=read('../results/segments-wan.json');

test('split prefill retains positions through both batches and the forced rollback probe',()=>{
  const l=read('../results/segments-prefill-local.json');
  const w=read('../results/segments-prefill-wan.json');
  assert.deepEqual(l.inputs,read('../tools/segments-prefill.json'));
  assert.equal(check(l,l).length,2);
  assert.equal(check(l,w).length,1);
  const [r]=w.rows;
  assert.equal(r.generatedTokens,32);
  assert.deepEqual(r.network.groupRows.slice(0,2),[64,45]);
  assert.deepEqual(r.network.groupPositions.slice(0,3),[0,64,109]);
  assert.equal(r.network.calls,56);
  assert.equal(r.network.expertCalls,392);
  assert.equal(r.network.propagationMs,56*12+6*4*20);
  assert.deepEqual(w.recovery.network.groupPositions,[0,64,109,110,112,115,119]);
});

test('responsive comparison covers all prompts with 28 routed layers on each path',()=>{
  const summary=compareSegments(local,bank,spans);
  assert.equal(summary.length,10);
  assert.equal(local.rows.length,8);
  assert.deepEqual(local.inputs,read('../tools/responsive-prompts.json'));
  assert.deepEqual(bank.links,{residential:residential(read('../tools/residential.json')),
    cable:profiles.cable,gig8:profiles.gig8,surge:profiles.surge});
  for(const report of [bank,spans]) {
    assert.equal(report.rows.length,16);
    assert.equal(report.placement,'simulated');
    assert.equal(report.count,28);
    const n=report===bank?28:4;
    for(const r of report.rows) {
      assert.equal(r.k,'responsive');
      assert.equal(r.cap,64);
      assert.equal(r.generatedTokens,r.workload==='inventory'?28:64);
      assert.equal(r.network.calls,n*(1+r.passes));
      assert.equal(r.network.decodeCalls,n*r.passes);
      assert.ok(r.matchesGreedy&&r.matchesLogits&&r.replayRows===0);
      if(report===spans) {
        assert.equal(r.network.expertCalls,7*r.network.calls);
        assert.deepEqual(r.network.workers.flatMap(w=>w.blocks),routed);
        assert.equal(r.network.upBytes,r.network.downBytes);
        assert.equal(r.network.groupPositions[0],0);
        for(const [i,s] of r.steps.slice(0,-1).entries()) {
          const end=r.network.groupPositions[i+1]+r.network.groupRows[i+1];
          assert.equal(end-r.network.groupPositions[i+2],s.trimmed);
        }
      }
      if(r.link==='surge') {
        const delayed=Math.max(0,Math.min(r.passes,14)-6);
        assert.equal(r.network.propagationMs,12*r.network.calls+20*n*delayed);
      }
    }
    assert.deepEqual(report.recovery.steps.slice(0,4).map(s=>s.trimmed),[3,2,1,0]);
  }
  assert.deepEqual(spans.recovery.network.groupPositions,[0,35,36,38,41,45]);
  for(const g of summary.filter(x=>x.mode==='segments')) {
    const b=summary.find(x=>x.mode==='bank'&&x.link===g.link);
    assert.equal(g.tokens,220);
    assert.equal(g.expertCalls,g.sweeps*28);
    assert.equal(g.totalRpcs,g.sweeps*4);
    assert.equal(g.vsBank,b.seconds/g.seconds);
    assert.ok(g.totalRpcs<b.totalRpcs&&g.meanWireMB>b.meanWireMB);
  }
});

test('the fixed-batch sensitivity estimate reproduces the real cable delay budget',()=>{
  const sweep=linkSweep(bank);
  const cable=sweep.find(r=>r.upMbps===25);
  const actual=bank.rows.filter(r=>r.link==='cable').reduce((t,r)=>
    t+r.network.propagationMs+r.network.serializationMs,0)/4000;
  assert.ok(Math.abs(cable.bankS-actual)<1e-6);
  assert.ok(sweep.every((r,i)=>!i||sweep[i-1].rttBreakEvenMs>r.rttBreakEvenMs));
  assert.equal(sweep.at(-1).upMbps,8000);
});

test('segment evidence rejects skipped RPCs, invalid state positions and damaged corrections',()=>{
  const original=spans.rows.find(r=>r.link==='surge'&&r.steps.some(s=>s.trimmed>0));
  for(const corrupt of [
    r=>r.network.groupPositions[2]++,
    r=>r.network.expertCalls-=7,
    r=>r.network.calls--,
    r=>r.network.workers[2].blocks.reverse(),
    r=>r.network.groupTimings[7].shapedMs-=80,
    r=>r.network.downBytes-=4,
    r=>r.cost.fixedUs*=7,
    r=>r.steps.find(s=>s.trimmed).trimmed=0,
    r=>r.logitHashes[1]='0'.repeat(64)
  ]) {
    const row=structuredClone(original);
    corrupt(row);
    assert.throws(()=>check(local,{...spans,rows:spans.rows.map(x=>x===original?row:x)}));
  }
  assert.throws(()=>compareSegments(local,bank,{...spans,rows:spans.rows.slice(1)}),/Incomplete/);
  assert.throws(()=>compareSegments(local,bank,bank));
});
