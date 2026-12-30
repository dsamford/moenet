// Real frame codecs, pipes, controller and worker lanes. The stage arithmetic
// is synthetic, so every host's contribution is visible in the final reply.
import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {readFileSync} from 'node:fs';
import {limit} from '../runtime/wan/peer.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {frames,reportFrame} from '../runtime/wan/run-report.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {flashSession,serveFlashHop} from '../runtime/wan/flash-chain.mjs';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';

const deadline=5000,beat=reportFrame(frames.beat);
const batches=[[0,8],[8,8],[16,3],[19,4],[20,4],[22,4]];
const bytes=(format,tail=false)=>batches.reduce((n,[,rows])=>n+flashCodec.wireSize(rows,tail,format),0);
function frame(seq,pos,rows,tail=false,value=seq) {
  const b=Buffer.alloc(flashCodec.wireSize(rows,tail,'float32'));
  b.write('MSG1');
  b.writeUInt32LE(seq,4);
  b.writeUInt32LE(3,8);
  b.writeUInt32LE(pos*65536+rows,12);
  new Float32Array(b.buffer,16).fill(value);
  return b;
}

function pair(t) {
  const sockets=duplexPair({allowHalfOpen:true});
  for(const [i,socket] of sockets.entries()) {
    socket.on('error',()=>{});
    // A duplexPair does not propagate an abrupt close like a TCP socket.
    socket.once('close',()=>sockets[1-i].destroy());
    t.after(()=>socket.destroy());
  }
  return sockets;
}

const plan=planFlashDistributed(JSON.parse(readFileSync(new URL('../examples/flash-workers.json',import.meta.url))));
const session=flashSession(plan,{epoch:2,manifestSha256:'ab'.repeat(32),rows:8,pipeline:3,relay:true});
const formats=['float32','bf16','int8','float32','bf16'];
function fixture(t,edges) {
  assert.equal(session.sites.length,5);
  const [decoder,pipe]=pair(t),links=[{relays:[]}],history=new Map();
  for(let i=1;i<session.sites.length;i++) {
    const [socket,up]=pair(t);
    links.push({up,readUp:reader(up,true)});
    links[0].relays.push({socket,read:reader(socket,true),format:formats[i]});
  }
  // Edge i connects worker i to i+1. Edge codecs need not match either
  // worker's connection to the coordinator.
  for(const [i,format] of edges) {
    const [tx,rx]=pair(t);
    Object.assign(links[0].relays[i-1],{direct:true,directFormat:format});
    links[i].after={socket:tx,read:reader(tx,true),format};
    links[i+1].before={socket:rx,read:reader(rx,true),format};
  }
  const stages=session.sites.map(s=>s.cards.map(({id,first,last})=>{
    const seen=[];
    history.set(id,seen);
    return {id,async forward(data,{seq,pos,rows}) {
      seen.push([pos,rows]);
      assert.equal(seq,seen.length);
      assert.ok(Math.abs(data.readFloatLE(16)-(seq+first-1))<0.001);
      return frame(seq,pos,rows,last===36,seq+last);
    }};
  }));
  const start=()=>links.map((link,i)=>serveFlashHop({...session,format:formats[i]},i,link,stages[i],{pipe:i?undefined:pipe,timeout:deadline}));
  return {decoder,links,history,stages,start};
}

for(const [name,edges] of [
  ['fully direct',[[1,'float32'],[2,'int8'],[3,'bf16']]],
  ['relayed middle',[[1,'int8'],[3,'float32']]],
  ['direct middle',[[2,'bf16']]],
  ['relay fallback',[]]
]) test('Flash '+name+' preserves prefill, rejected drafts, tail replies and wire counters',async t=>{
  const {decoder,links,history,start}=fixture(t,edges);
  const workers=start(),read=reader(decoder,true);
  for(const [i] of edges) {
    links[i].after.socket.write(beat);
    links[i+1].before.socket.write(beat);
  }
  const replies=(async()=>{
    decoder.end(Buffer.concat(batches.map(([pos,n],i)=>frame(i+1,pos,n))));
    for(const [i,[pos,n]] of batches.entries()) {
      const expected=frame(i+1,pos,n,true,i+1+36);
      const got=await read(expected.length);
      assert.ok(got.subarray(0,16).equals(expected.subarray(0,16)));
      for(const at of [16,got.length-4]) assert.ok(Math.abs(got.readFloatLE(at)-expected.readFloatLE(at))<0.001);
    }
  })();
  const results=await limit(Promise.all([...workers,replies]),deadline);
  for(const seen of history.values()) assert.deepEqual(seen,batches);
  const controller=results[0].wire;
  let totalOut=0,totalIn=0;
  for(const [j,peer] of controller.peers.entries()) {
    const i=j+1,{wire,frames:count}=results[i],{before,after}=links[i];
    const up=before?0:bytes(formats[i]),down=after?0:bytes(formats[i],i===4);
    totalOut+=up;
    totalIn+=down;
    assert.equal(count,batches.length);
    assert.equal(peer.sentBytes,up);
    assert.equal(peer.receivedBytes,down);
    assert.equal(Boolean(peer.direct),Boolean(after));
    assert.equal(peer.directFormat,after?.format);
    assert.deepEqual(wire.upstream,{sentBytes:down,receivedBytes:up});
    assert.equal(wire.sentBytes,down+(after?bytes(after.format):0));
    assert.equal(wire.receivedBytes,up+(before?bytes(before.format):0));
    if(before) assert.deepEqual(wire.direct.before,{site:i-1,format:before.format,sentBytes:0,receivedBytes:bytes(before.format)});
    if(after) assert.deepEqual(wire.direct.after,{site:i+1,format:after.format,sentBytes:bytes(after.format),receivedBytes:0});
    if(!before&&!after) assert.equal(wire.direct,undefined);
  }
  assert.equal(controller.sentBytes,totalOut);
  assert.equal(controller.receivedBytes,totalIn);
});

test('Flash direct link loss aborts all spokes without replaying the interrupted batch',async t=>{
  const {decoder,links,history,stages,start}=fixture(t,[[1,'int8'],[2,'int8'],[3,'int8']]);
  const sender=stages[2].at(-1),forward=sender.forward;
  sender.forward=async(...args)=>{
    const out=await forward(...args);
    links[2].after.socket.destroy();
    return out;
  };
  const done=Promise.allSettled(start());
  decoder.write(frame(1,0,1));
  const results=await limit(done,deadline/2);
  assert.ok(results.every(r=>r.status==='rejected'));
  assert.equal(history.get(sender.id).length,1);
  assert.equal(history.get(stages[3][0].id).length,0);
});

test('a middle worker blocked on its predecessor still obeys coordinator release',async t=>{
  const {links,stages}=fixture(t,[[1,'bf16'],[2,'int8']]);
  const release=Promise.withResolvers();
  links[2].readUp=()=>release.promise;
  const result=serveFlashHop(session,2,links[2],stages[2],{timeout:deadline});
  release.reject(Error('Coordinator released worker'));
  await assert.rejects(limit(result,deadline/2),/Coordinator released worker/);
  for(const peer of [links[2].before,links[2].after]) assert.equal(peer.socket.destroyed,true);
});

test('direct edges cannot bypass the coordinator at either end',async t=>{
  const {links,stages}=fixture(t,[[2,'int8']]);
  links[1].before=links[3].before;
  links[4].after=links[2].after;
  for(const i of [1,4])
    await assert.rejects(serveFlashHop(session,i,links[i],stages[i]),/Incorrect direct Flash endpoints/);
});

test('Flash rejects a mismatched direct format and an inconsistent controller drain',async t=>{
  for(const failure of ['format','drain']) await t.test(failure,async t=>{
    const {decoder,links,start}=fixture(t,[[1,'bf16']]);
    if(failure==='format') links[2].before.format='int8';
    else {
      const read=links[2].readUp;
      links[2].readUp=async n=>{
        const b=await read(n);
        assert.equal(b.toString('ascii',0,4),'FLE1');
        b.writeUInt32LE(2,4);
        return b;
      };
    }
    const done=Promise.allSettled(start());
    decoder.resume();
    decoder.end(frame(1,0,1));
    const results=await limit(done,deadline/2);
    assert.equal(results[0].status,'rejected');
    assert.match(results[2].reason.message,failure==='format'?/request format/:/frame count/);
  });
});
