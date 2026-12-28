// A paired comparison of responsive MTP with two placements.
// Reject incompatible controls, partial sweeps or changes in target evidence.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {check} from './spec-check.mjs';
import {pool} from './adaptive-summary.mjs';
import {profiles} from '../runtime/wan/network.mjs';

export function sharedPrefix(row,seen) {
  let emitted=1;
  for(const step of row.steps) {
    for(const [j,id] of step.proposals.entries()) {
      const key=[row.workload,emitted,j].join('/');
      const pair=[id,step.gaps[j]];
      if(seen.has(key)) assert.deepEqual(pair,seen.get(key),'Head mismatch at '+key);
      else seen.set(key,pair);
    }
    emitted+=step.committed;
  }
}

export function compareSegments(local,bank,spans) {
  const reports=[local,bank,spans];
  for(const report of reports) check(local,report);
  assert.equal(bank.count,28);
  assert.equal(spans.count,28);
  assert.equal(bank.layout.version,1);
  assert.equal(spans.layout.version,2);
  assert.equal(bank.layout.spineSha256,spans.layout.spineSha256);
  assert.deepEqual(bank.layout.devices,spans.layout.devices);
  assert.deepEqual(bank.layout.allocation.bankNodes,spans.layout.allocation.bankNodes);
  assert.equal(bank.layout.banks.length,4);
  assert.ok(bank.layout.banks.every(b=>b.blocks.length===7));
  assert.equal(bank.placement,spans.placement);
  assert.deepEqual(bank.links,spans.links);
  assert.deepEqual(local.links,{local:profiles.loopback});
  assert.ok(local.policy?.responsive);
  const {cap}=local.rows[0],runs=Math.max(...local.rows.map(r=>r.repeat));
  assert.ok(Number.isInteger(runs)&&runs>=1&&runs<=20);
  const tasks=Object.keys(local.inputs);
  const observed=new Map(),groups=[];
  for(const report of reports) {
    const {estimate,...policy}=report.policy;
    assert.deepEqual(policy,local.policy);
    if(report!==local) assert.deepEqual(estimate,bank.policy.estimate);
    assert.deepEqual(report.inputs,local.inputs);
    assert.ok(report.recovery,'Include --probe-recovery in every trial');
    assert.equal(report.recovery.workload,local.recovery.workload);
    assert.deepEqual(report.recovery.steps.map(({ms,...s})=>s),local.recovery.steps.map(({ms,...s})=>s));
    const widths=report===local?[0,'responsive']:['responsive'];
    const links=Object.keys(report.links);
    assert.ok(links.length>0&&report.rows.length===links.length*widths.length*tasks.length*runs,
      'Incomplete paired trial');
    for(const r of report.rows) {
      assert.ok(widths.includes(r.k)&&r.cap===cap&&Number.isInteger(r.repeat)&&r.repeat>=1&&r.repeat<=runs);
      assert.equal(r.replayRows,0);
      assert.ok(r.logitHashes&&r.matchesLogits&&r.matchesGreedy);
      if(r.k==='responsive') sharedPrefix(r,observed);
    }
    for(const link of links) for(const k of widths) {
      const rows=report.rows.filter(r=>r.link===link&&r.k===k);
      const group=pool(link,k,rows);
      const mode=report===local?(k===0?'greedy':'local'):report===bank?'bank':'segments';
      const control=groups.find(g=>g.link===link&&g.mode==='bank');
      const sum=f=>rows.reduce((s,r)=>s+f(r),0);
      const totalRpcs=sum(r=>r.network?.calls??0);
      const expertCalls=sum(r=>r.network?.expertCalls??r.network?.calls??0);
      const sweeps=sum(r=>Math.ceil(r.promptTokens/64)+r.passes);
      if(report!==local) {
        assert.equal(totalRpcs,(report===bank?28:4)*sweeps);
        assert.equal(expertCalls,28*sweeps);
      }
      const wins=report===spans?sum(r=>Number(r.wallMs<bank.rows.find(x=>
        x.workload===r.workload&&x.link===r.link&&x.repeat===r.repeat).wallMs)):null;
      groups.push({mode,...group,sweeps,totalRpcs,expertCalls,
        meanWireMB:(group.upBytes+group.downBytes)/1e6,
        serviceSeconds:sum(r=>r.network?.serviceMs??0)/rows.length/1000,
        unshapedSeconds:group.seconds-group.shapedSeconds,
        vsBank:control?control.seconds/group.seconds:null,wins,
        vsGreedy:(groups[0]?.seconds??group.seconds)/group.seconds,
        vsLocal:groups[1]?groups[1].seconds/group.seconds:null});
    }
  }
  return groups;
}

// Reprice the SAME bank batches under uniform residential links. Varying
// acceptance, host load, local work and remote service are outside this bound.
export function linkSweep(bank) {
  const rows=bank.rows.filter(r=>r.link==='cable');
  assert.ok(rows.length,'Link sweep requires cable control traces');
  const mean=f=>rows.reduce((sum,r)=>sum+f(r),0)/rows.length;
  const groups=mean(r=>r.network.groupRows.length);
  const evalRows=mean(r=>r.network.groupRows.reduce((n,x)=>n+x,0));
  const bytes=per=>4*(groups*16+per*evalRows);
  const bankUp=mean(r=>r.network.upBytes),bankDown=mean(r=>r.network.downBytes);
  const spanUp=bytes(36864),spanDown=spanUp;
  const downMbps=300,rttMs=30;
  return [5,10,25,50,100,300,1000,8000].map(upMbps=>{
    const serial=(up,down)=>8e-6*(up/upMbps+down/downMbps);
    const bankS=groups*28*rttMs/1000+serial(bankUp,bankDown);
    const segmentS=groups*4*rttMs/1000+serial(spanUp,spanDown);
    const rttBreakEvenMs=1000*(serial(spanUp,spanDown)-serial(bankUp,bankDown))/(24*groups);
    return {upMbps,downMbps,rttMs,groups,evalRows,bankS,segmentS,savedS:bankS-segmentS,rttBreakEvenMs};
  });
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [base,legacy,segments,mode,...rest]=process.argv.slice(2);
  if(!segments||rest.length||mode&&mode!=='--links') throw Error('Expected LOCAL.json BANK.json SEGMENTS.json [--links]');
  const reports=await Promise.all([base,legacy,segments].map(async p=>JSON.parse(await readFile(p,'utf8'))));
  const summary=compareSegments(...reports);
  const rows=mode?linkSweep(reports[1]):summary;
  console.log(Object.keys(rows[0]).join(','));
  for(const g of rows) console.log(Object.values(g).map(x=>typeof x==='number'?+x.toFixed(6):x).join(','));
}
