import assert from 'node:assert/strict';
import {checkTiming} from './group-timing.mjs';
import {extraRttMs,profiles,residential,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {routeEdges} from '../runtime/wan/route.mjs';
import {compressionPolicy} from '../runtime/wan/adaptive-wire.mjs';

export function checkRoute(report,row) {
  const {layout:m,count}=report,net=row.network,chain=m.version===4,adaptive=m.banks[0].codec==='adaptive';
  const external=report.placement==='internet';
  assert.ok(external?chain:report.placement==='simulated');
  assert.ok(m.compact&&m.segments&&(chain||m.version===3&&adaptive));
  assert.equal(m.chain===true,chain);
  assert.equal(count,28);
  assert.equal(m.banks.length,4);
  const prefill=Math.ceil(row.promptTokens/64),profile=report.links[row.link];
  if(row.link==='surge') assert.deepEqual(profile,profiles.surge);
  if(profile.paths) assert.deepEqual(profile,residential(profile));
  assert.deepEqual(net.profile,profile.surge&&prefill>1?{...profile,prefillGroups:prefill}:profile);
  const edges=routeEdges(profile,chain);
  const estimated=external?routeEdges(report.policy.estimate,true):edges;
  if(external) assert.deepEqual(profile,profiles.loopback);
  assert.deepEqual(net.edges,edges,'Unexpected directed links');
  const n=chain?1:4,passes=prefill+row.passes;
  assert.equal(net.telemetryBytes,external?passes*160:undefined);
  assert.equal(net.prefillCalls,n*prefill);
  assert.equal(net.decodeCalls,n*row.passes);
  assert.equal(net.targetPasses,row.passes);
  assert.equal(net.calls,n*passes);
  assert.equal(net.expertCalls,count*passes);
  assert.equal(net.groupRows.length,passes);
  const rows=net.groupRows.reduce((a,b)=>a+b,0);
  assert.equal(net.decodeRows,rows-row.promptTokens);
  assert.equal(net.siteRows,n*rows);
  assert.equal(net.workers.length,4);
  for(const [i,w] of net.workers.entries()) {
    const b=m.banks[i];
    assert.equal(b.chain===true,chain);
    assert.equal(b.codec,adaptive?'adaptive':undefined);
    assert.equal(b.segment,true);
    assert.deepEqual(b.blocks,routed.slice(7*i,7*i+7));
    assert.deepEqual(w.blocks,b.blocks);
    assert.equal(w.device,m.devices[i]);
    assert.equal(w.segment,true);
    assert.equal(w.codec,b.codec);
    assert.equal(w.calls,passes);
    assert.equal(w.rows,rows);
  }
  assert.equal(net.wireBytes,undefined);
  assert.equal(net.hops.length,passes*edges.length);
  const policies=edges.map(()=>compressionPolicy());
  const totals={propagationMs:0,serializationMs:0,codecMs:0,upBytes:0,peerBytes:0,downBytes:0};
  const minimums=[];
  for(const [g,width] of net.groupRows.entries()) {
    const raw=16+width*segmentRowBytes;
    let floor=0,codecMs=0;
    for(const [j,{from,to,delayMs,mbps}] of edges.entries()) {
      const entry=net.hops[g*edges.length+j];
      assert.ok(Array.isArray(entry)&&entry.length===3&&entry.every(x=>Number.isSafeInteger(x)&&x>=0),
        'Invalid directed frame trace');
      const [bytes,encodeNs,decodeNs]=entry;
      const attempt=adaptive&&policies[j].choose(estimated[j].mbps,raw);
      assert.equal(encodeNs>0,attempt,'Noncausal codec choice');
      assert.ok(bytes===raw||attempt&&bytes>24+width*segmentRowBytes*3/4&&bytes<raw,'Invalid frame size');
      assert.equal(decodeNs>0,bytes<raw,'Inconsistent raw fallback');
      policies[j].observe(raw,bytes,encodeNs);
      const propagation=delayMs+extraRttMs(profile,g+1,prefill)/2;
      const transfer=mbps===null?0:bytes*8/(mbps*1000);
      floor+=propagation+transfer;
      totals.propagationMs+=propagation;
      totals.serializationMs+=transfer;
      totals[from===-1?'upBytes':to===-1?'downBytes':'peerBytes']+=bytes;
      codecMs+=(encodeNs+decodeNs)/1e6;
    }
    totals.codecMs+=codecMs;
    minimums.push({floor,codecMs});
  }
  for(const [k,v] of Object.entries(totals)) assert.ok(Number.isFinite(net[k])&&Math.abs(net[k]-v)<1e-5,k);
  checkTiming(row,minimums);
}
