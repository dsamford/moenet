// Verify both placement and measured evidence before producing paired statistics.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {check,validateNetwork} from './spec-check.mjs';
import {order} from './paired-run.mjs';
import {cpuProfile} from '../runtime/wan/native-profile.mjs';
import {measuredPaths} from './paired-paths.mjs';
import {residential,profiles,segmentRowBytes,routed} from '../runtime/wan/network.mjs';
import {validateLayout,placement} from '../runtime/wan/layout.mjs';
import {networkCost} from '../runtime/wan/net-cost.mjs';
import {validate} from '../runtime/wan/decoder.mjs';
import {pinned} from '../runtime/wan/suite.mjs';

export function traffic(net,direct) {
  const groups=net.groupRows.length;
  const one=net.groupRows.reduce((s,n)=>s+16+n*segmentRowBytes,0);
  assert.equal(net.expertCalls,28*groups);
  assert.equal(net.calls,(direct?1:4)*groups);
  assert.equal(net.upBytes,(direct?1:4)*one);
  assert.equal(net.downBytes,net.upBytes);
  assert.equal(net.peerBytes??0,direct?3*one:0);
  assert.equal(net.telemetryBytes??0,direct?160*groups:0);
  // Windows C,W0,W2 and Linux W1,W3. The direct chain drops three
  // Windows-local transfers, but both routes cross the VM four times.
  return {groups,calls:net.calls,transfers:(direct?5:8)*groups,
    coordinatorBytes:net.upBytes+net.downBytes,residualBytes:one*(direct?5:8),
    crossOsBytes:4*one,diagnosticBytes:net.telemetryBytes??0};
}

const total=(xs,key)=>xs.reduce((a,x)=>a+x[key],0);
const mean=(xs,key)=>total(xs,key)/xs.length;
function median(xs) {
  const a=xs.slice().sort((a,b)=>a-b);
  return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2;
}

export function audit(local,compact,direct,events,links,diagnostic=false) {
  check(local,local);
  const ref=local.rows.find(r=>r.k===0);
  assert.deepEqual(Object.keys(local.inputs),[ref.workload]);
  assert.ok(ref.promptTokens+ref.cap<=(local.context??4096));
  if(ref.workload==='handover') {
    assert.ok(ref.promptTokens>=2000);
    assert.ok(ref.text.trim().startsWith('ORCHID, LANTERN, COPPER'));
  }
  const runs=compact.rows.length;
  assert.ok(runs>=2&&runs%2===0);
  assert.deepEqual(events.map(e=>[e.mode,e.step]),order(runs,!diagnostic));
  const estimate=residential(measuredPaths(links.sessions));
  const rows=[];
  const engine=compact.deployment.roles[1].compute;
  if(diagnostic) assert.equal(engine,'native');
  else if(engine==='native') assert.equal(local.cpuProfile,cpuProfile);
  else assert.equal(engine,'interop');
  for(const [mode,r] of Object.entries({compact,direct})) {
    const isDirect=mode==='direct',m=r.layout;
    const {deployment:d}=r;
    if(!diagnostic) {
      check(local,r);
      assert.ok(r.recovery);
    }
    assert.equal(r.kind,local.kind);
    assert.equal(r.context,local.context??4096);
    assert.equal(r.cpuProfile,local.cpuProfile);
    assert.equal(r.placement,'internet');
    assert.equal(r.warmups.length,1);
    assert.equal(r.warmups[0].task,ref.workload);
    if(diagnostic) assert.equal(r.recovery,undefined);
    assert.equal(r.threads,local.threads);
    assert.equal(r.modelSha256,pinned);
    assert.deepEqual(r.inputs,local.inputs);
    assert.deepEqual(r.drafter,local.drafter);
    assert.equal(m.version,isDirect?4:3);
    assert.equal(validateLayout(m,m.weightBudget,pinned),28);
    assert.deepEqual(m.allocation,placement(m,m.weightBudget,[1,2,1,2],r.drafter.bytes));
    assert.equal(r.count,28);
    assert.equal(r.rows.length,runs);
    assert.deepEqual(r.links,{internet:profiles.loopback});
    assert.deepEqual(r.policy.estimate,estimate);
    assert.deepEqual(d.roles.map(x=>x.index),[0,1,2,3]);
    assert.deepEqual(d.roles.map(x=>x.platform),['win32','linux','win32','linux']);
    assert.deepEqual(d.roles.map(x=>x.compute),['windows',engine,'windows',engine]);
    assert.deepEqual(d.roles.flatMap(x=>x.blocks),routed);
    assert.equal(d.coordinator,'Windows');
    assert.equal(d.network,'WSL2 NAT');
    assert.equal(d.mode,mode);
    assert.equal(!!d.diagnostic,diagnostic);
    assert.equal(d.shaped,false);
    assert.ok(m.banks.every(b=>b.segment&&!b.codec));
    for(const [i,row] of r.rows.entries()) {
      assert.equal(row.k,'responsive');
      assert.equal(row.method,'responsive');
      assert.equal(row.link,'internet');
      assert.deepEqual(row.eog,ref.eog);
      assert.equal(row.repeat,i+1);
      assert.equal(row.promptTokens,ref.promptTokens);
      assert.equal(row.workload,ref.workload);
      assert.equal(row.cap,ref.cap);
      const {baseUs,extraUs}=r.policy;
      assert.deepEqual(row.cost,{...networkCost(estimate,m.banks),baseUs,extraUs});
      for(const [field,value] of Object.entries(validate(row,row.k,row.cap))) assert.equal(row[field],value);
      validateNetwork(r,row);
      assert.equal(row.network.shapedMs,0);
      const matchedTokens=row.tokens.filter((t,j)=>t===ref.tokens[j]).length;
      const matchedLogits=row.logitHashes.filter((h,j)=>h===ref.logitHashes[j]).length;
      const sameLength=row.generatedTokens===ref.generatedTokens;
      const commonPrefix=row.tokens.findIndex((v,j)=>v!==ref.tokens[j]);
      assert.equal(row.matchesGreedy,sameLength&&matchedTokens===ref.generatedTokens);
      assert.equal(row.matchesLogits,sameLength&&matchedLogits===ref.generatedTokens);
      const firstDiff=row.logitHashes.findIndex((h,j)=>h!==ref.logitHashes[j]);
      assert.equal(row.firstLogitDifference,row.matchesLogits?null:firstDiff===-1?row.generatedTokens:firstDiff);
      if(!row.matchesGreedy||!row.matchesLogits) assert.equal(row.speedupVsLocalGreedy,null);
      if(row.matchesGreedy) {
        assert.equal(row.text,ref.text);
        assert.equal(row.stop,ref.stop);
      }
      const details=traffic(row.network,isDirect);
      rows.push({mode,repeat:i+1,engine,order:(i%2===0)!==isDirect?1:2,
        prompt:row.promptTokens,tokens:row.generatedTokens,matchedTokens,matchedLogits,
        prefixTokens:commonPrefix<0?row.generatedTokens:commonPrefix,
        seconds:row.wallMs/1000,first:row.firstTokenMs/1000,decode:(row.wallMs-row.firstTokenMs)/1000,
        drafted:row.drafted,accepted:row.accepted,trimmed:row.trimmed,passes:row.passes,...details});
    }
  }
  let last=0;
  for(const e of events) {
    const report=e.mode==='direct'?direct:compact;
    const row=e.step==='probe'?report.recovery:e.step==='warmup'?report.warmups[0]:report.rows[e.step-1];
    assert.equal(e.tokenHash,row.tokenHash);
    assert.equal(e.wallMs,row.wallMs);
    assert.ok(Date.parse(e.started)>=last,'Pair phases overlap');
    last=Date.parse(e.finished);
    assert.ok(last-Date.parse(e.started)+3>=e.wallMs,'Pair event shorter than native timer');
  }
  const pairs=[];
  for(let i=0;i<runs;i++) {
    const c=rows[i],d=rows[i+runs];
    pairs.push({repeat:i+1,first:c.order===1?'compact':'direct',compactSeconds:c.seconds,directSeconds:d.seconds,
      savedSeconds:c.seconds-d.seconds,firstSaved:c.first-d.first,decodeSaved:c.decode-d.decode,
      speedup:c.seconds/d.seconds,crossOsSavedBytes:c.crossOsBytes-d.crossOsBytes,
      residualSavedBytes:c.residualBytes-d.residualBytes});
  }
  const summary=['compact','direct'].map(mode=>{
    const subset=rows.filter(x=>x.mode===mode);
    const avg=k=>mean(subset,k);
    return {mode,engine,runs,meanSeconds:avg('seconds'),medianSeconds:median(subset.map(x=>x.seconds)),
      first:avg('first'),decode:avg('decode'),tps:avg('tokens')/avg('seconds'),
      residualMB:avg('residualBytes')/1e6,coordinatorMB:avg('coordinatorBytes')/1e6,
      crossOsMB:avg('crossOsBytes')/1e6,diagnosticBytes:avg('diagnosticBytes'),
      transfers:avg('transfers'),calls:avg('calls'),accepted:total(subset,'accepted'),
      drafted:total(subset,'drafted'),trimmed:total(subset,'trimmed'),tokens:total(subset,'tokens'),
      matchedTokens:total(subset,'matchedTokens'),matchedLogits:total(subset,'matchedLogits')};
  });
  return {summary,rows,pairs};
}
export function csv(records) {
  return [Object.keys(records[0]).join(','),...records.map(r=>Object.values(r)
    .map(x=>typeof x==='number'?+x.toFixed(6):x).join(','))].join('\n');
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const [prefix='results/paired',table='summary',input='results/paired',flag]=process.argv.slice(2);
  const controls=input==='--diagnostic'?'results/paired':input;
  if(!['summary','rows','pairs'].includes(table)||(flag&&flag!=='--diagnostic')) throw Error('Invalid paired report option');
  const load=async file=>JSON.parse(await readFile(file+'.json'));
  const rows=await Promise.all([controls+'-local',prefix+'-compact',prefix+'-direct',prefix+'-order',controls+'-links'].map(load));
  const result=audit(...rows,input==='--diagnostic'||flag==='--diagnostic');
  console.log(csv(result[table]));
}
