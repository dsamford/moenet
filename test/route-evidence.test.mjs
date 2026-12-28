import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {check} from '../tools/spec-check.mjs';
import {checkRoute} from '../tools/route-check.mjs';
import {compareRoutes,details} from '../tools/chain.mjs';

const load=mode=>JSON.parse(readFileSync(new URL('../results/chain-'+mode+'.json',import.meta.url)));
const local=load('local'),both=load('both');

test('direct adaptive evidence checks all 28 layers, rollback positions and local fingerprints',()=>{
  check(local,both);
  assert.equal(both.rows.length,16);
  assert.equal(both.rows.reduce((n,r)=>n+r.generatedTokens,0),880);
  assert.ok(both.rows.some(r=>r.trimmed>0));
  for(const row of both.rows) {
    const s=details(row,'both'),net=row.network;
    assert.equal(s.frames,net.calls*5);
    assert.equal(net.calls,row.passes+Math.ceil(row.promptTokens/64));
    assert.equal(net.expertCalls,28*net.calls);
    assert.ok(net.peerBytes>0);
    if(row.link==='gig8'||row.link==='surge') {
      assert.equal(s.attempts,0);
      assert.equal(net.codecMs,0);
      assert.equal(s.rawBytes,s.bytes);
    } else assert.ok(s.compressed>0&&s.bytes<s.rawBytes);
  }
});

test('offline validation rejects altered peer paths, skipped receipts, false bypasses and misplaced rollbacks',()=>{
  const row=both.rows.find(r=>r.link==='residential');
  for(const edit of [
    n=>n.edges[1].to=3,n=>n.edges[1].mbps=8000,n=>n.expertCalls--,n=>n.workers[1].calls--,
    n=>n.peerBytes=0,n=>n.groupPositions[1]++,n=>n.groupTimings[1].shapedMs=0,
    n=>n.hops.shift(),n=>n.hops.find(([,ns])=>ns>0)[1]=0,n=>n.hops[0][0]++,
    n=>n.hops[0][1]=1,n=>n.hops[0][2]++,n=>n.codecMs=0,n=>n.groupRows[1]++
  ]) {
    const bad=structuredClone(row);
    edit(bad.network);
    assert.throws(()=>checkRoute(both,bad));
  }
  const corrupt=structuredClone(both);
  corrupt.rows[1].logitHashes[0]='a'.repeat(64);
  assert.throws(()=>check(local,corrupt));
});

test('standalone worker CLIs check multi-batch prefill and separate diagnostic traffic',()=>{
  const reference=JSON.parse(readFileSync(new URL('../results/segments-prefill-local.json',import.meta.url)));
  const remote=load('loopback');
  check(reference,remote);
  assert.equal(remote.layout.loopbackPeers,true);
  assert.equal(remote.rows.length,1);
  const net=remote.rows[0].network;
  assert.deepEqual(net.groupRows.slice(0,2),[64,45]);
  assert.deepEqual(net.groupPositions.slice(0,3),[0,64,109]);
  assert.equal(net.shapedMs,0);
  assert.equal(net.telemetryBytes,net.calls*160);
  assert.equal(remote.rows[0].generatedTokens,32);
  assert.ok(remote.recovery);
});

test('all codec and topology controls require the same model, prompts and matched local baselines',()=>{
  const reports=[local,load('base'),load('fixed'),load('adaptive'),load('direct'),both];
  const {groups,requests,edges}=compareRoutes(...reports);
  assert.equal(groups.length,22);
  assert.equal(requests.length,88);
  assert.equal(edges.length,(3*8+2*5)*16);
  const parity=requests.filter(r=>r.link!=='local');
  assert.equal(parity.reduce((s,r)=>s+r.tokens,0),4400);
  for(const r of parity) {
    const direct=['direct','both'].includes(r.mode);
    assert.equal(r.totalBytes,r.upBytes+r.downBytes+r.peerBytes);
    assert.equal(r.transfers,(direct?5:8)*(r.passes+1));
    assert.equal(r.peerBytes>0,direct);
  }
  const bad=structuredClone(both);
  bad.layout.banks[3].sha256='a'.repeat(64);
  assert.throws(()=>compareRoutes(...reports.slice(0,5),bad),/Weight files/);
  const incomplete=structuredClone(both);
  incomplete.rows.pop();
  assert.throws(()=>compareRoutes(...reports.slice(0,5),incomplete),/Incomplete/);
});
