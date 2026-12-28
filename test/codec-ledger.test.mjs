import test from 'node:test';
import assert from 'node:assert/strict';
import {header,ledger,profiles,residential,routed} from '../runtime/wan/network.mjs';
import {validateNetwork} from '../tools/spec-check.mjs';

const banks=Array.from({length:4},(_,i)=>({
  device:'CPU',segment:true,blocks:routed.slice(7*i,7*i+7),codec:'exp-zstd'
}));
const paths=residential({client:{upMbps:100,downMbps:500},workers:banks.map((_,i)=>
  ({upMbps:12*(i+1),downMbps:32*(i+1),rttMs:6+i}))});
function frame(i=0,position=0,rows=1) {
  const h=Buffer.alloc(16);
  h.write('MSG1');
  h.writeUInt32LE(1,4);
  h.writeUInt32LE(banks[i].blocks[0],8);
  h.writeUInt32LE(position*65536+rows,12);
  return Object.freeze(header(h,1));
}

// Include minimum and raw fallback payloads. Independent directional and
// per-worker sizes make misplaced charges visible on asymmetric links.
function fixture(profile=paths,version=3) {
  const layout={version,segments:true,banks,devices:banks.map(w=>w.device)};
  const link=profile.surge?'surge':'test';
  const report={layout,count:28,links:{[link]:profile}};
  const l=ledger(banks,profile.surge?{...profile,prefillGroups:2}:profile);
  const steps=Array.from({length:8},(_,i)=>({draft:i===0?2:0,committed:1,replay:0,ms:10000}));
  const row={promptTokens:65,generatedTokens:9,k:2,link,passes:steps.length,steps,
    firstTokenMs:100000,wallMs:200000};
  const pairs=[];
  let totalSerial=0,totalRtt=0;
  const widths=[64,1,3,1,1,1,1,1,1,1];
  for(const [g,rows] of widths.entries()) {
    const position=g?63+g:0;
    for(let i=0;i<4;i++) {
      const up=24+(i===0?27648*rows+1:(29000+i*1000)*rows+g);
      const down=24+(i===3?36864*rows:(34000-i*1000)*rows-g);
      const path=profile.paths?.[i]??profile;
      const rtt=path.rttMs+(profile.surge&&g>=8?20:0);
      const upload=path.upMbps?up*8/(path.upMbps*1000):0;
      const download=path.downMbps?down*8/(path.downMbps*1000):0;
      const {worker,upMs}=l.admit(frame(i,position,rows),up);
      assert.equal(worker,i);
      assert.ok(Math.abs(upMs-rtt/2-upload)<1e-8);
      const downMs=l.reply(down);
      assert.ok(Math.abs(downMs-rtt/2-download)<1e-8);
      l.record(upMs+downMs,1);
      totalSerial+=upload+download;
      totalRtt+=rtt;
      pairs.push([up,down]);
    }
  }
  row.network=JSON.parse(JSON.stringify(l.finish(row)));
  return {report,row,pairs,totalSerial,totalRtt};
}

test('compressed ledger meters actual bytes, asymmetric paths, rollback and surge on v2 and v3',()=>{
  for(const version of [2,3]) for(const profile of [paths,profiles.surge,profiles.loopback]) {
    const {row,report,pairs,totalSerial,totalRtt}=fixture(profile,version);
    const net=row.network;
    assert.deepEqual(net.wireBytes,pairs);
    assert.equal(net.calls,40);
    assert.equal(net.expertCalls,280);
    assert.equal(net.siteRows,4*75);
    assert.ok(net.workers.every(w=>w.codec==='exp-zstd'&&w.calls===10));
    assert.equal(net.upBytes,pairs.reduce((total,p)=>total+p[0],0));
    assert.equal(net.downBytes,pairs.reduce((total,p)=>total+p[1],0));
    assert.ok(Math.abs(net.serializationMs-totalSerial)<1e-7);
    assert.equal(net.propagationMs,totalRtt);
    assert.ok(Math.abs(net.shapedMs-totalSerial-totalRtt)<1e-7);
    validateNetwork(report,row);
  }
});

test('compressed RPCs require exactly one valid length in each direction before accounting',()=>{
  const l=ledger(banks,profiles.cable);
  const invalid=[undefined,null,0,24+27648,24+36864+1,30000.25,NaN,Infinity,'31000'];
  for(const n of invalid) assert.throws(()=>l.admit(frame(),n),/wire size/);
  assert.throws(()=>l.reply(30000));
  const {upMs}=l.admit(frame(),30000);
  assert.throws(()=>l.record(1000,0),/reply/);
  for(const n of invalid) assert.throws(()=>l.reply(n),/wire size/);
  const downMs=l.reply(35000);
  assert.throws(()=>l.reply(35000));
  assert.throws(()=>l.record(upMs+downMs-.1,0),/timer/);
  l.record(upMs+downMs,0);
  assert.throws(()=>l.reply(35000));
  assert.throws(()=>l.record(1000,0));
});

test('raw, unknown and partially enabled codecs cannot claim compressed wire evidence',()=>{
  const raw=banks.map(({codec,...w})=>w);
  assert.throws(()=>ledger([raw[0],...banks.slice(1)],paths));
  assert.throws(()=>ledger(banks.map(w=>({...w,codec:'other'})),paths));
  assert.throws(()=>ledger(banks.map(w=>({...w,segment:false})),paths));
  const l=ledger(raw,profiles.loopback);
  assert.throws(()=>l.admit(frame(),30000));
  for(let i=0;i<4;i++) {
    const {upMs,downMs}=l.admit(frame(i));
    assert.throws(()=>l.reply(30000));
    l.record(upMs+downMs,0);
  }
  const row={promptTokens:1,generatedTokens:1,link:'test',steps:[],passes:0,firstTokenMs:1,wallMs:1};
  row.network=l.finish(row);
  const report={layout:{version:3,segments:true,banks:raw,devices:raw.map(w=>w.device)},
    count:28,links:{test:profiles.loopback}};
  validateNetwork(report,row);
  row.network.wireBytes=[];
  assert.throws(()=>validateNetwork(report,row));
});

test('saved trace rejects inconsistent codecs, invalid pairs, altered path and group charges',()=>{
  const template=fixture();
  for(const change of [
    (n,r)=>delete r.layout.banks[1].codec,
    n=>delete n.workers[0].codec,
    n=>delete n.wireBytes,
    n=>n.wireBytes.pop(),
    n=>n.wireBytes[0].push(1),
    n=>n.wireBytes[0][0]--,
    n=>n.wireBytes[3][1]++,
    n=>n.wireBytes[5][0]+=.5,
    n=>n.upBytes++,
    n=>n.downBytes--,
    n=>n.serializationMs++,
    n=>n.propagationMs++,
    // Same overall bytes, charged to workers with different bandwidth.
    n=>{[n.wireBytes[4],n.wireBytes[5]]=[n.wireBytes[5],n.wireBytes[4]];},
    // Same totals on each path. The first affected group is now too short.
    n=>{n.wireBytes[5][1]+=1024; n.wireBytes[13][1]-=1024;},
    n=>{n.groupTimings[2].shapedMs--; n.groupTimings[3].shapedMs++;}
  ]) {
    const {report,row}=structuredClone(template);
    change(row.network,report);
    assert.throws(()=>validateNetwork(report,row));
  }
});
