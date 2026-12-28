// Compare the same responsive controller and four worker boundaries.
// Check the evidence before computing speeds or estimating saved link time.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {check} from './spec-check.mjs';
import {pool} from './adaptive-summary.mjs';
import {sharedPrefix} from './segments.mjs';
import {profiles,cost,segmentRowBytes} from '../runtime/wan/network.mjs';
import {codec} from '../runtime/wan/residual.mjs';

function shardRecords(report) {
  const m=report.layout;
  return [{file:m.spine,sha256:m.spineSha256,bytes:m.spineBytes,tensors:m.spineTensors},
    ...m.banks.map(({file,sha256,bytes,tensors})=>({file,sha256,bytes,tensors}))];
}

export function weightReport(base,compact) {
  assert.equal(base.layout.version,2);
  assert.equal(compact.layout.version,3);
  const old=shardRecords(base),current=shardRecords(compact);
  assert.equal(current.reduce((n,x)=>n+x.tensors,0),1048);
  assert.equal(new Set(current.map(x=>x.sha256)).size,5);
  assert.ok(current[0].bytes>compact.decoderTensorBytes);
  return current.map((x,i)=>{
    assert.ok(x.bytes<old[i].bytes);
    const head=i===0?base.drafter.bytes:0;
    return {role:i?'worker-'+(i-1):'coordinator',oldTensors:old[i].tensors,newTensors:x.tensors,
      oldBytes:old[i].bytes,newBytes:x.bytes,headBytes:head,oldGiB:(old[i].bytes+head)/2**30,
      newGiB:(x.bytes+head)/2**30,savedBytes:old[i].bytes-x.bytes};
  });
}

// Keep positions, depths and worker paths fixed at the recorded values.
// Only application serialization is repriced. RTT does not depend on bytes.
export function wireStats(row,compressed) {
  const net=row.network;
  let raw=0,rawSerialMs=0,fallbacks=0,prefill=0,rawPrefill=0;
  const first=Math.ceil(row.promptTokens/64);
  for(const [i,n] of net.groupRows.entries()) {
    const size=16+n*segmentRowBytes;
    for(const [j] of net.workers.entries()) {
      raw+=2*size;
      const path=net.profile.paths?.[j]??net.profile;
      rawSerialMs+=cost(path,{upBytes:size,downBytes:size}).serialMs;
      const pair=compressed?net.wireBytes[4*i+j]:[size,size];
      if(compressed) fallbacks+=pair.filter(len=>len===size+8).length;
      if(i<first) {rawPrefill+=2*size;prefill+=pair[0]+pair[1];}
    }
  }
  const actual=net.upBytes+net.downBytes;
  assert.equal(raw,2*(16*net.calls+segmentRowBytes*net.siteRows));
  const {coordinatorCodecMs:client,peerCodecMs:workers}=net;
  if(compressed) {
    assert.ok(Number.isFinite(client)&&client>0&&client+net.shapedMs+net.serviceMs<=row.wallMs+1,
      'Invalid coordinator codec timer');
    if(workers!==undefined) assert.ok(Number.isFinite(workers)&&workers>0&&workers<=net.serviceMs,
      'Invalid worker codec timer');
  } else {
    assert.equal(client,undefined);
    assert.equal(workers,undefined);
    assert.equal(raw,actual);
    assert.ok(Math.abs(rawSerialMs-net.serializationMs)<1e-4);
  }
  return {raw,actual,rawPrefill,prefill,fallbacks,client,workers,
    linkSavedMs:compressed?rawSerialMs-net.serializationMs:0};
}

function aggregate(mode,link,k,rows,groups) {
  const g=pool(link,k,rows),local=link==='local',compressed=mode==='compressed';
  const stats=local?[]:rows.map(r=>wireStats(r,compressed));
  const sum=key=>stats.reduce((n,x)=>n+x[key],0);
  const mean=key=>sum(key)/rows.length;
  const saving=(raw,wire)=>raw?100*(1-wire/raw):null;
  const base=groups.find(x=>x.mode==='original'&&x.link===link);
  const raw=groups.find(x=>x.mode==='compact'&&x.link===link);
  return {mode,...g,wireMB:mean('actual')/1e6,rawSameRowsMB:mean('raw')/1e6,
    byteSavingPct:saving(sum('raw'),sum('actual')),
    prefillSavingPct:saving(sum('rawPrefill'),sum('prefill')),
    decodeSavingPct:saving(sum('raw')-sum('rawPrefill'),sum('actual')-sum('prefill')),
    fallbackFrames:sum('fallbacks'),linkSavedMs:mean('linkSavedMs'),
    coordinatorCodecMs:compressed?mean('client'):null,
    peerCodecMs:compressed&&stats.every(s=>s.workers!==undefined)?mean('workers'):null,
    vsOriginal:base?base.seconds/g.seconds:null,vsCompact:raw?raw.seconds/g.seconds:null,
    vsLocal:groups[1]?groups[1].seconds/g.seconds:null};
}

// Hold each recorded row count and compressed length fixed. Both layouts
// have four serial calls per sweep, so RTT cancels from the difference.
export function sensitivity(wire) {
  const n=wire.rows.length;
  assert.ok(n&&wire.placement==='simulated','Use lab peer clocks');
  let upload=0,download=0,timer=0;
  for(const row of wire.rows) {
    const s=wireStats(row,true);
    upload+=s.raw/2-row.network.upBytes;
    download+=s.raw/2-row.network.downBytes;
    timer+=s.client+s.workers;
  }
  const codecMs=timer/n;
  return [5,10,25,50,100,300,1000,8000].map(upMbps=>{
    const downMbps=Math.max(300,upMbps);
    const uploadMs=8*upload/(n*upMbps*1000);
    const downloadMs=8*download/(n*downMbps*1000);
    return {upMbps,downMbps,uploadMs,downloadMs,codecMs,netSavingMs:uploadMs+downloadMs-codecMs};
  });
}

export function compareCompact(local,base,compact,wire) {
  const groups=[],seen=new Map();
  assert.deepEqual(local.links,{local:profiles.loopback});
  assert.equal(base.layout.version,2);
  assert.equal(compact.layout.version,3);
  assert.equal(wire.layout.version,3);
  assert.deepEqual(shardRecords(compact),shardRecords(wire),'Weight files differ between codec controls');
  assert.ok(local.policy?.responsive);
  const {cap}=local.rows[0],runs=Math.max(...local.rows.map(x=>x.repeat));
  assert.ok(Number.isInteger(runs)&&runs>=1&&runs<=20);
  for(const [mode,report] of Object.entries({local,original:base,compact,compressed:wire})) {
    check(local,report);
    const {estimate,...policy}=report.policy;
    assert.deepEqual(policy,local.policy);
    assert.deepEqual(report.inputs,local.inputs);
    assert.ok(report.recovery,'Include forced recovery in every configuration');
    assert.equal(report.recovery.workload,local.recovery.workload);
    const decisions=r=>r.recovery.steps.map(({ms,...s})=>s);
    assert.deepEqual(decisions(report),decisions(local));
    if(report!==local) {
      assert.equal(report.count,28);
      assert.equal(report.placement,base.placement);
      assert.deepEqual(report.links,base.links);
      assert.deepEqual(estimate,base.policy.estimate);
      assert.deepEqual(report.layout.devices,base.layout.devices);
      assert.deepEqual(report.layout.allocation.bankNodes,base.layout.allocation.bankNodes);
      assert.ok(report.layout.banks.every(b=>b.codec===(report===wire?codec:undefined)));
      if(report===wire&&report.placement==='simulated')
        assert.ok(report.rows.every(r=>Number.isFinite(r.network.peerCodecMs)));
      wireStats(report.recovery,report===wire);
    }
    const widths=report===local?[0,'responsive']:['responsive'],links=Object.keys(report.links);
    assert.ok(links.length&&report.rows.length===Object.keys(local.inputs).length*widths.length*links.length*runs,
      'Incomplete compact comparison');
    for(const r of report.rows) {
      assert.ok(widths.includes(r.k)&&r.cap===cap&&Number.isInteger(r.repeat)&&r.repeat>=1&&r.repeat<=runs);
      assert.ok(r.matchesGreedy&&r.matchesLogits&&r.logitHashes&&r.replayRows===0);
      if(r.k==='responsive') sharedPrefix(r,seen);
    }
    for(const link of links) for(const k of widths) {
      const rows=report.rows.filter(r=>r.link===link&&r.k===k);
      groups.push(aggregate(k===0?'greedy':mode,link,k,rows,groups));
    }
  }
  assert.equal(compact.decoderTensorBytes,wire.decoderTensorBytes);
  assert.ok(compact.decoderTensorBytes<base.decoderTensorBytes);
  weightReport(base,compact);
  return groups;
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [local,base,compact,wire,mode,...rest]=process.argv.slice(2);
  if(!wire||rest.length||mode&&!['--weights','--links'].includes(mode))
    throw Error('Expected LOCAL.json ORIGINAL.json COMPACT.json COMPRESSED.json [--weights | --links]');
  const reports=await Promise.all([local,base,compact,wire].map(async p=>JSON.parse(await readFile(p,'utf8'))));
  const summary=compareCompact(...reports);
  const rows=mode==='--weights'?weightReport(reports[1],reports[2]):mode==='--links'?sensitivity(reports[3]):summary;
  console.log(Object.keys(rows[0]).join(','));
  for(const row of rows) console.log(Object.values(row).map(x=>typeof x==='number'?+x.toFixed(6):x).join(','));
}
