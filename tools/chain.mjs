// Run the general parity and timing audit before pooling the factorial
// experiment. The link-only decomposition freezes the measured row trace.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {check} from './spec-check.mjs';
import {sharedPrefix} from './segments.mjs';
import {pool} from './adaptive-summary.mjs';
import {routeEdges} from '../runtime/wan/route.mjs';
import {profiles,extraRttMs,segmentRowBytes} from '../runtime/wan/network.mjs';

const cases={base:[3,undefined],fixed:[3,'exp-zstd'],adaptive:[3,'adaptive'],
  direct:[4,undefined],both:[4,'adaptive']};
const sum=(xs,fn)=>xs.reduce((n,x)=>n+fn(x),0);
const wireMs=(mbps,size)=>mbps===null?0:size*8/(mbps*1000);

export function details(row,mode) {
  const net=row.network;
  if(!net) return null;
  const [version,codec]=cases[mode],chain=version===4;
  const edges=routeEdges(net.profile,chain),hub=routeEdges(net.profile,false);
  const links=edges.map(edge=>({...edge,frames:0,attempts:0,compressed:0,rawBytes:0,
    bytes:0,rawSerialMs:0,serialMs:0,propagationMs:0,codecMs:codec==='exp-zstd'?null:0}));
  let hubMs=0;
  for(const [g,rows] of net.groupRows.entries()) {
    const raw=16+rows*segmentRowBytes;
    const extra=extraRttMs(net.profile,g+1)/2;
    hubMs+=sum(hub,e=>e.delayMs+extra+wireMs(e.mbps,raw));
    for(const [i,link] of links.entries()) {
      const [bytes,enc,dec]=net.hops?.[g*links.length+i]??
        [net.wireBytes?.[4*g+(i>>1)][i%2]??raw,0,0];
      link.frames++;
      if(codec==='exp-zstd'||enc>0) link.attempts++;
      if(bytes<(codec==='exp-zstd'?raw+8:raw)) link.compressed++;
      link.rawBytes+=raw;
      link.bytes+=bytes;
      link.rawSerialMs+=wireMs(link.mbps,raw);
      link.serialMs+=wireMs(link.mbps,bytes);
      link.propagationMs+=link.delayMs+extra;
      if(link.codecMs!==null) link.codecMs+=(enc+dec)/1e6;
    }
  }
  const total=k=>sum(links,x=>x[k]);
  const rawBytes=total('rawBytes'),bytes=total('bytes'),rawSerialMs=total('rawSerialMs');
  const codecMs=codec==='exp-zstd'?net.coordinatorCodecMs+net.peerCodecMs:total('codecMs');
  assert.ok(Number.isFinite(codecMs)&&codecMs>=0);
  if(codec==='exp-zstd') {
    assert.ok(net.coordinatorCodecMs>0&&net.peerCodecMs>0&&net.peerCodecMs<=net.serviceMs);
    assert.ok(net.coordinatorCodecMs+net.shapedMs+net.serviceMs<=row.wallMs+1);
  }
  assert.equal(bytes,net.upBytes+net.downBytes+(net.peerBytes??0));
  assert.ok(Math.abs(total('serialMs')-net.serializationMs)<1e-4);
  assert.ok(Math.abs(total('propagationMs')-net.propagationMs)<1e-4);
  const routeSavedMs=hubMs-net.propagationMs-rawSerialMs;
  const wireSavedMs=rawSerialMs-net.serializationMs;
  return {links,bytes,rawBytes,codecMs,routeSavedMs,wireSavedMs,
    costSavedMs:routeSavedMs+wireSavedMs-codecMs,
    frames:total('frames'),attempts:total('attempts'),compressed:total('compressed')};
}

function aggregate(mode,link,k,rows,groups) {
  const g=pool(link,k,rows);
  const stats=rows.map(r=>details(r,mode)).filter(Boolean);
  const total=key=>sum(stats,s=>s[key]);
  const avg=key=>total(key)/rows.length;
  const passes=sum(rows,r=>r.network?.groupRows.length??0);
  const chain=cases[mode]?.[0]===4;
  const vs=key=>{
    const ref=groups.find(x=>x.link===link&&x.mode===key);
    return ref?ref.seconds/g.seconds:null;
  };
  return {mode,...g,passesWithPrefill:passes,transfers:total('frames'),attempts:total('attempts'),
    compressed:total('compressed'),totalMB:avg('bytes')/1e6,coordinatorMB:(g.upBytes+g.downBytes)/1e6,
    peerMB:sum(rows,r=>r.network?.peerBytes??0)/rows.length/1e6,
    rawSameRowsMB:avg('rawBytes')/1e6,codecMs:avg('codecMs'),routingSavedMs:avg('routeSavedMs'),
    serializationSavedMs:avg('wireSavedMs'),netSavedMs:avg('costSavedMs'),
    extraPeerRttMs:chain?2*total('costSavedMs')/(3*passes):null,
    vsBase:vs('base'),vsFixed:vs('fixed'),vsDirect:vs('direct'),vsLocal:groups[1]?groups[1].seconds/g.seconds:null};
}

function deployment(m) {
  return [m.spineSha256,m.spineBytes,...m.banks.flatMap(b=>[b.sha256,b.bytes])];
}

export function compareRoutes(local,base,fixed,adaptive,direct,both) {
  const groups=[],requests=[],edges=[],seen=new Map();
  assert.deepEqual(local.links,{local:profiles.loopback});
  assert.ok(local.policy?.responsive);
  const {cap}=local.rows[0],runs=Math.max(...local.rows.map(x=>x.repeat));
  assert.ok(Number.isInteger(runs)&&runs>=1&&runs<=20);
  for(const [mode,report] of Object.entries({local,base,fixed,adaptive,direct,both})) {
    check(local,report);
    assert.deepEqual(report.inputs,local.inputs);
    assert.deepEqual(report.policy,local.policy);
    assert.ok(report.recovery,'Include the recovery probe');
    assert.equal(report.recovery.workload,local.recovery.workload);
    const decisions=r=>r.recovery.steps.map(({ms,...s})=>s);
    assert.deepEqual(decisions(report),decisions(local));
    if(report!==local) {
      const [version,codec]=cases[mode],m=report.layout;
      assert.equal(report.placement,'simulated');
      assert.equal(report.count,28);
      assert.equal(m.version,version);
      assert.ok(m.banks.every(b=>b.codec===codec),'Wrong codec control');
      assert.deepEqual(report.links,base.links);
      assert.deepEqual(m.devices,base.layout.devices);
      assert.deepEqual(m.allocation.bankNodes,base.layout.allocation.bankNodes);
      const ref=version===3?base:direct;
      assert.deepEqual(deployment(m),deployment(ref.layout),'Weight files differ between codec controls');
      assert.equal(report.decoderTensorBytes,ref.decoderTensorBytes);
      details(report.recovery,mode);
    }
    const widths=report===local?[0,'responsive']:['responsive'],links=Object.keys(report.links);
    assert.ok(links.length&&report.rows.length===Object.keys(local.inputs).length*widths.length*links.length*runs,
      'Incomplete route comparison');
    for(const r of report.rows) {
      assert.ok(widths.includes(r.k)&&r.cap===cap&&Number.isInteger(r.repeat)&&r.repeat>=1&&r.repeat<=runs);
      assert.ok(r.matchesGreedy&&r.matchesLogits&&r.logitHashes&&r.replayRows===0);
      if(r.k==='responsive') sharedPrefix(r,seen);
      const ids={mode:r.k===0?'greedy':mode,workload:r.workload,link:r.link,repeat:r.repeat};
      const s=details(r,mode),net=r.network;
      requests.push({...ids,tokens:r.generatedTokens,wallMs:r.wallMs,firstTokenMs:r.firstTokenMs,tps:r.tps,
        passes:r.passes,drafted:r.drafted,accepted:r.accepted,trimmed:r.trimmed,calls:net?.calls??0,
        expertCalls:net?.expertCalls??0,transfers:s?.frames??0,attempts:s?.attempts??0,compressed:s?.compressed??0,
        upBytes:net?.upBytes??0,downBytes:net?.downBytes??0,peerBytes:net?.peerBytes??0,totalBytes:s?.bytes??0,
        shapedMs:net?.shapedMs??0,codecMs:s?.codecMs??0,costSavedMs:s?.costSavedMs??0});
      for(const edge of s?.links??[]) edges.push({...ids,...edge});
    }
    for(const link of links) for(const k of widths) {
      const rows=report.rows.filter(r=>r.link===link&&r.k===k);
      groups.push(aggregate(k===0?'greedy':mode,link,k,rows,groups));
    }
  }
  assert.ok(direct.decoderTensorBytes<base.decoderTensorBytes);
  assert.deepEqual(deployment(direct.layout).slice(4),deployment(base.layout).slice(4),
    'Only the spine and first worker change between v3 and v4');
  return {groups,requests,edges};
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [local,base,fixed,adaptive,direct,both,mode,...rest]=process.argv.slice(2);
  if(!both||rest.length||mode&&!['--requests','--edges'].includes(mode))
    throw Error('Expected LOCAL BASE FIXED ADAPTIVE DIRECT BOTH [--requests | --edges]');
  const reports=await Promise.all([local,base,fixed,adaptive,direct,both].map(async p=>JSON.parse(await readFile(p,'utf8'))));
  const result=compareRoutes(...reports),rows=result[mode?.slice(2)??'groups'];
  console.log(Object.keys(rows[0]).join(','));
  for(const row of rows) console.log(Object.values(row).map(x=>typeof x==='number'?+x.toFixed(6):x).join(','));
}
