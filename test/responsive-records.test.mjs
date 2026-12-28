import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {check} from '../tools/spec-check.mjs';
import {summarize} from '../tools/adaptive-summary.mjs';
import {auditTrace,depthReport,responseReport} from '../tools/response.mjs';
import {profiles,residential} from '../runtime/wan/network.mjs';
import {calibration,responsivePolicy,responsiveQuote} from '../runtime/wan/online-cost.mjs';

const read=file=>JSON.parse(readFileSync(new URL(file,import.meta.url)));
const local=read('../results/responsive-local.json');
const wan=read('../results/responsive-wan.json');

test('five MTP controls cover every prompt and path with identical verified greedy outputs',()=>{
  assert.deepEqual(local.inputs,read('../tools/responsive-prompts.json'));
  assert.equal(local.rows.length,24);
  assert.equal(wan.rows.length,60);
  assert.equal(wan.policy.calibration,calibration);
  assert.equal(wan.policy.responsive,responsivePolicy);
  assert.equal(wan.placement,'simulated');
  assert.equal(wan.count,28);
  assert.deepEqual(wan.layout.banks.map(x=>x.blocks.length),[7,7,7,7]);
  assert.deepEqual(wan.links,{residential:residential(read('../tools/residential.json')),
    gig8:profiles.gig8,surge:profiles.surge});
  assert.equal(summarize(local,wan).length,21);
  for(const r of [...local.rows,...wan.rows]) {
    assert.equal(r.cap,64);
    assert.equal(r.generatedTokens,r.workload==='inventory'?28:64);
    assert.equal(r.stop,r.workload==='inventory'?'eog':'cap');
    assert.ok(r.matchesGreedy&&r.matchesLogits&&r.logitHashes.length===r.generatedTokens);
    assert.equal(r.replayRows,0);
    if(r.network) assert.equal(r.network.calls,28*(Math.ceil(r.promptTokens/64)+r.passes));
    if(r.k==='responsive') {
      assert.deepEqual(r.steps[0].quote,responsiveQuote(r.cost,[]));
      assert.ok(r.steps.some(s=>s.quote.baseUs!==r.steps[0].quote.baseUs));
      assert.ok(r.steps.every(s=>s.quote.samples<=12));
    }
    if(r.link==='surge') {
      const delayed=Math.max(0,Math.min(r.passes,14)-6);
      assert.equal(r.network.propagationMs,12*r.network.calls+560*delayed);
    }
  }
  for(const report of [local,wan]) {
    assert.deepEqual(report.recovery.steps.slice(0,4).map(s=>s.trimmed),[3,2,1,0]);
    assert.deepEqual(report.recovery.steps.slice(0,4).map(s=>s.accepted),[0,1,2,3]);
  }
});

test('paired response uses all available traces with no lookahead',()=>{
  const rows=responseReport(local,wan);
  const find=(k,pass)=>rows.find(x=>x.k===k&&x.pass===pass);
  for(const k of ['online','responsive']) {
    for(const x of rows.filter(x=>x.k===k)) {
      assert.equal(x.traces,wan.rows.filter(r=>r.link==='surge'&&['online','responsive'].includes(r.k)&&r.steps.length>=x.pass).length);
      assert.equal(x.addedMs,x.pass>=7&&x.pass<=14?560:0);
      if(x.pass<=7) assert.equal(x.forecastDeltaMs,0);
      if(x.pass<=9) assert.equal(x.traces,8);
      if(x.pass===17) assert.equal(x.traces,6);
    }
    assert.ok(find(k,9).forecastMaeMs>0);
  }
  const depth=depthReport(local,wan);
  assert.equal(depth.length,8);
  for(const g of depth) {
    assert.equal(g.requests,4);
    assert.ok(g.forecastMaeMs>0&&g.otherOnSameStepsMaeMs>0);
    assert.ok(g.deeperVsStaticPrice+g.shallowerVsStaticPrice<=g.steps);
    if(g.link!=='surge') assert.equal(g.deeperVsNoSurge+g.shallowerVsNoSurge,0);
  }
  const traces=wan.rows.filter(x=>x.link==='surge'&&x.k==='responsive').flatMap(r=>auditTrace(r));
  assert.deepEqual(traces.filter(x=>x.change===1).map(x=>x.pass),[9,9,9,9]);
  assert.deepEqual(traces.filter(x=>x.change===-1).map(x=>x.pass),[17,17,17]);
  assert.ok(depth.filter(g=>g.link!=='surge').every(g=>g.resetsUp+g.resetsDown===0));
  assert.equal(find('responsive',9).resetsUp,8);
  assert.equal(find('responsive',17).resetsDown,6);
  for(const k of ['online','responsive']) {
    const paired=rows.filter(x=>x.k===k);
    const steps=paired.reduce((s,x)=>s+x.traces,0);
    assert.equal(steps,177);
    const mae=paired.reduce((s,x)=>s+x.traces*x.forecastMaeMs,0)/steps;
    assert.equal(mae.toFixed(1),k==='responsive'?'115.2':'256.9');
  }
  assert.ok(depth.some(x=>x.k==='responsive'&&(x.deeperVsStaticPrice||x.shallowerVsStaticPrice)));
});

test('checks reject future price changes, inconsistent clocks, missing delays and post-rollback divergence',()=>{
  const source=wan.rows.find(r=>r.link==='surge'&&r.k==='responsive'&&r.workload==='physics'&&r.steps.some(s=>s.trimmed));
  for(const corrupt of [
    r=>r.steps[3].quote.tokenUs++,
    r=>r.steps[8].quote.change+=1,
    r=>r.steps.at(-1).quote.samples=42,
    r=>r.firstTokenMs=String(r.firstTokenMs),
    r=>r.wallMs=r.firstTokenMs+1,
    r=>r.syncMs=r.wallMs-r.draftMs-1,
    r=>r.network.propagationMs-=4480,
    r=>r.network.groupTimings[Math.ceil(r.promptTokens/64)+6].shapedMs-=560,
    r=>{
      const after=r.steps.findIndex(s=>s.trimmed>0)+1;
      const emitted=1+r.steps.slice(0,after).reduce((n,s)=>n+s.committed,0);
      r.logitHashes[emitted]='0'.repeat(64);
    },
  ]) {
    const row=structuredClone(source);
    corrupt(row);
    assert.throws(()=>check(local,{...wan,rows:wan.rows.map(x=>x===source?row:x)}));
  }
});
