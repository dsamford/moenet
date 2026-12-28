// Recompute coverage, transfer budgets and comparisons from saved runs. No GGUF required.
import assert from 'node:assert/strict';
import {contextSize} from '../runtime/wan/context.mjs';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {publicPrompts,validate,mtp,methodFor,validateRecovery,usesCost} from '../runtime/wan/decoder.mjs';
import {calibration,responsivePolicy} from '../runtime/wan/online-cost.mjs';
import {checkTiming,wirePair} from './group-timing.mjs';
import {checkRoute} from './route-check.mjs';
import {validateLayout,placement} from '../runtime/wan/layout.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {cost,residential,profiles,extraRttMs,routed} from '../runtime/wan/network.mjs';
import {networkCost,defaults} from '../runtime/wan/net-cost.mjs';

export function validateNetwork(report,row) {
  const {layout:m,count}=report, net=row.network;
  if(m.version===4||m.banks.some(b=>b.codec==='adaptive')) return checkRoute(report,row);
  // Derive wire counts from the manifest and decoder, independently of
  // recorded RPCs. A segment traverses seven expert blocks in one call.
  const segments=m.version===2||m.version===3;
  assert.equal(m.segments===true,segments);
  const compressed=m.banks.some(b=>b.codec!==undefined);
  if(compressed) assert.ok(segments&&m.banks.every(b=>b.codec==='exp-zstd'),'Invalid segment codec');
  if(segments) {
    assert.equal(count,28);
    assert.equal(m.banks.length,4);
    for(const [i,b] of m.banks.entries()) assert.deepEqual(b.blocks,routed.slice(7*i,7*i+7));
  }
  const n=segments?4:count,upRow=segments?36864:3152,downRow=segments?36864:3072;
  const prefillGroups=Math.ceil(row.promptTokens/64),profile=report.links[row.link];
  if(row.link==='surge') assert.deepEqual(profile,profiles.surge);
  assert.deepEqual(net.profile,profile.surge&&prefillGroups>1?{...profile,prefillGroups}:profile);
  const batches=[];
  for(let t=row.promptTokens;t>0;t-=64) batches.push(Math.min(t,64));
  assert.equal(net.prefillCalls,batches.length*n);
  let decodeRows=0;
  for(const step of row.steps) {
    batches.push(step.draft+1);
    if(step.replay) batches.push(step.replay);
    decodeRows+=step.draft+1+step.replay;
  }
  assert.deepEqual(net.groupRows,batches);
  if(segments) {
    assert.equal(net.expertCalls,count*batches.length);
    assert.ok(Array.isArray(net.groupPositions),'Missing segment positions');
  }
  assert.equal(net.decodeRows,decodeRows);
  assert.equal(net.targetPasses,row.passes);
  assert.equal(net.decodeCalls,n*row.passes);
  assert.equal(net.calls,n*batches.length);
  const rows=row.promptTokens+decodeRows;
  assert.equal(net.siteRows,rows*n);
  if(compressed) assert.ok(Array.isArray(net.wireBytes)&&net.wireBytes.length===net.calls,
    'Incomplete compressed wire trace');
  else assert.equal(net.wireBytes,undefined,'Unexpected compressed wire trace');
  assert.equal(net.workers.length,m.banks.length);
  let serial=0,propagation=0,upload=0,download=0;
  if(net.profile.paths) assert.deepEqual(net.profile,residential(net.profile));
  for(const [i,w] of net.workers.entries()) {
    assert.deepEqual(w.blocks,m.banks[i].blocks);
    assert.equal(w.device,m.devices[i]);
    assert.equal(m.banks[i].segment===true,segments);
    assert.equal(w.segment===true,segments);
    assert.equal(w.codec,m.banks[i].codec,'Worker codec differs from manifest');
    const callsPerSweep=segments?1:w.blocks.length;
    assert.equal(w.calls,batches.length*callsPerSweep);
    assert.equal(w.rows,rows*callsPerSweep);
    const path=net.profile.paths?.[i]??net.profile;
    let upBytes=0,downBytes=0;
    if(compressed) {
      // The same worker occupies slot i in each ordered sweep. Charge its
      // own path even when different routes have equal aggregate bytes.
      for(const [group,width] of batches.entries()) {
        const [up,down]=wirePair(net,group*n+i,width);
        upBytes+=up;
        downBytes+=down;
      }
    } else {
      upBytes=w.calls*16+w.rows*upRow;
      downBytes=w.calls*16+w.rows*downRow;
    }
    upload+=upBytes;
    download+=downBytes;
    serial+=cost(path,{upBytes,downBytes}).serialMs;
    propagation+=w.calls*path.rttMs;
  }
  assert.equal(net.upBytes,upload);
  assert.equal(net.downBytes,download);
  propagation+=n*batches.reduce((sum,_,i)=>sum+extraRttMs(net.profile,i+1,prefillGroups),0);
  assert.ok(Math.abs(net.serializationMs-serial)<1e-4);
  assert.ok(Math.abs(net.propagationMs-propagation)<1e-4);
  assert.ok(net.shapedMs+1e-4>=net.propagationMs+serial);
  assert.ok(row.wallMs+1>=net.shapedMs+net.serviceMs);
  checkTiming(row);
}

function median(xs) {
  const t=xs.map(x=>x.wallMs).sort((a,b)=>a-b);
  return (t[Math.floor((t.length-1)/2)]+t[Math.floor(t.length/2)])/2;
}

export function check(local,report) {
  assert.equal(local.placement,'local');
  assert.equal(local.cpuProfile,report.cpuProfile,'Mismatched decoder arithmetic profiles');
  assert.equal(contextSize(report.context),contextSize(local.context),'Mismatched context capacities');
  for(const row of [...report.rows,...(report.recovery?[report.recovery]:[])])
    assert.ok(row.promptTokens+row.cap<=contextSize(report.context),'Exceeded configured context');
  assert.equal(local.modelSha256,pinned);
  assert.equal(report.modelSha256,pinned);
  assert.equal(report.kind,'moenet-spec-v1');
  assert.equal(report.recoveryError,undefined,'Recovery probe failed');
  assert.deepEqual(report.drafter,local.drafter);
  if(report.rows.some(r=>usesCost(r.k))) {
    assert.equal(report.policy?.version,defaults.version);
    assert.equal(report.policy.calibration,report.rows.some(r=>r.k==='online')?calibration:undefined);
    assert.equal(report.policy.responsive,report.rows.some(r=>r.k==='responsive')?responsivePolicy:undefined);
    assert.ok(report.drafter);
    if(report.placement==='internet') {
      assert.deepEqual(report.policy.estimate,residential(report.policy.estimate));
      assert.deepEqual(report.links,{internet:profiles.loopback});
    } else assert.equal(report.policy.estimate,undefined);
  } else assert.equal(report.policy,undefined);
  if(report.drafter) {
    const head=report.drafter;
    assert.deepEqual(head,{...mtp,type:'nano-mtp',cpuMath:'reference',tensorBytes:3511277568});
  }
  assert.equal(report.threads,local.threads);
  publicPrompts(report.inputs);
  publicPrompts(local.inputs);
  assert.ok(report.rows.length>0);
  if(report.placement==='local') {
    assert.equal(report.count,0);
  } else {
    assert.ok(['simulated','internet'].includes(report.placement));
    const m=report.layout;
    assert.equal(validateLayout(m,m.weightBudget,pinned),report.count);
    assert.ok(report.decoderTensorBytes<m.spineBytes && m.spineBytes<local.decoderTensorBytes);
    if(report.drafter) assert.ok(m.allocation,'Missing local head allocation');
    if(m.allocation) assert.deepEqual(m.allocation,placement(m,m.weightBudget,m.allocation.bankNodes,report.drafter?.bytes));
  }
  if(report.recovery) {
    const p=report.recovery;
    const greedy=local.rows.find(r=>r.workload===p.workload&&r.k===0);
    assert.ok(report.drafter&&greedy&&report.inputs[p.workload]===local.inputs[p.workload]);
    for(const [field,value] of Object.entries(validate(p,'probe',14))) assert.equal(p[field],value,field);
    validateRecovery(greedy,p);
    assert.deepEqual(p.eog,greedy.eog);
    if(report.count) validateNetwork({...report,links:{probe:profiles.loopback}},{...p,link:'probe'});
    else assert.equal(p.network,undefined);
  }
  const seen=new Set();
  return report.rows.map(row=>{
    const {workload:w,k,link,cap,repeat}=row;
    const key=JSON.stringify([w,k,link,cap,repeat]);
    assert.ok(!seen.has(key),'Duplicate result');
    seen.add(key);
    assert.ok(Object.hasOwn(report.inputs,w));
    assert.equal(report.inputs[w],local.inputs[w]);
    assert.ok(k!=='probe'&&Object.hasOwn(report.links,link));
    assert.equal(row.method,report.drafter?methodFor(k):undefined);
    if(usesCost(k)) {
      const {baseUs,extraUs,estimate}=report.policy;
      const rates=networkCost(estimate??report.links[link],report.count?report.layout.banks:[]);
      assert.deepEqual(row.cost,{...rates,baseUs,extraUs},'Network policy inputs do not match path costs');
    }
    for(const [field,value] of Object.entries(validate(row,k,cap))) assert.equal(row[field],value,field);
    const refs=(width)=>local.rows.filter(r=>r.workload===w&&r.k===width&&r.cap===cap);
    const greedy=refs(0);
    assert.ok(greedy.length>0);
    for(const ref of greedy) {
      assert.equal(row.promptTokens,ref.promptTokens);
      assert.deepEqual(row.tokens,ref.tokens,'Generated token mismatch');
      if(ref.logitHashes||row.logitHashes) {
        assert.equal(row.text,ref.text,'Detokenized output mismatch');
        assert.deepEqual(row.eog,ref.eog);
        assert.equal(row.stop,ref.stop);
        assert.deepEqual(row.logitHashes,ref.logitHashes,'Target logits differ from greedy');
        assert.equal(row.matchesLogits,true);
        assert.equal(row.firstLogitDifference,null);
      }
    }
    assert.equal(row.matchesGreedy,true);
    if(row.logitHashes) assert.equal(row.speedupVsLocalGreedy,median(greedy)/row.wallMs);
    if(report.count) validateNetwork(report,row);
    else assert.equal(row.network,undefined);
    const fmt=n=>n.toFixed(3),net=row.network;
    const paired=report.rows.filter(r=>r.workload===w&&r.k===0&&r.cap===cap&&r.link===link);
    const nodes=report.layout?.allocation?.weightBytes.length??(1+(report.layout?.banks.length??0));
    return [report.count,nodes,w,link,k,repeat,fmt(row.wallMs/1000),fmt(row.firstTokenMs/1000),fmt(row.tps),
      row.accepted+'/'+row.drafted,row.passes,net?.calls??0,net?.upBytes??0,net?.downBytes??0,
      fmt((net?.propagationMs??0)/1000),fmt((net?.serializationMs??0)/1000),
      fmt(median(greedy)/row.wallMs),refs(k).length?fmt(median(refs(k))/row.wallMs):'',
      paired.length?fmt(median(paired)/row.wallMs):'',
      ...(report.drafter?[row.method,row.drafted,row.accepted,row.trimmed,fmt(row.draftMs),fmt(row.syncMs)]:[])];
  });
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const files=process.argv.slice(2);
  if(!files.length) throw Error('Use spec-check.mjs LOCAL.json [DISTRIBUTED.json ...]');
  const reports=await Promise.all(files.map(async f=>JSON.parse(await readFile(f,'utf8'))));
  const records=reports.flatMap(report=>check(reports[0],report));
  console.log('blocks,logical_nodes,prompt,link,k,repeat,seconds,first_s,tps,accepted,passes,calls,upload_B,download_B,rtt_s,serial_s,vs_local_greedy,vs_local_same_k,vs_same_link_greedy'+
    (reports[0].drafter?',method,drafted_n,accepted_n,trimmed_n,draft_ms,sync_ms':''));
  for(const row of records) console.log(row.join(','));
}
