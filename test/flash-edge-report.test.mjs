import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {setTimeout as delay} from 'node:timers/promises';
import {reader} from '../runtime/wan/transport.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {frames,reportFrame} from '../runtime/wan/run-report.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {measureFlashEdge} from '../runtime/wan/flash-edge-report.mjs';

function pair(t,format='int8') {
  const sockets=duplexPair({allowHalfOpen:true});
  return sockets.map((socket,i)=>{
    socket.on('error',()=>{});
    socket.once('close',()=>sockets[1-i].destroy());
    t.after(()=>socket.destroy());
    return {socket,read:reader(socket,true),format};
  });
}
const both=(a,b,rows,end=false)=>limit(Promise.all([
  measureFlashEdge(a,{outgoing:true,rows,end}),
  measureFlashEdge(b,{outgoing:false,rows,end})
]),4000);

for(const [rows,format] of [[8,'int8'],[8,'bf16'],[16,'float32']])
  test('active Flash peer measurements preserve framing and direction at '+rows+' rows '+format,async t=>{
    const [a,b]=pair(t,format),bytes=flashCodec.wireSize(rows,false,format);
    const counts=[[],[]];
    for(const [i,peer] of [a,b].entries()) {
      const write=peer.socket.write.bind(peer.socket);
      t.mock.method(peer.socket,'write',function(buf,...args) {
        counts[i].push(buf.length);
        // Simulate a sign of life before every probe, including the summary.
        write(reportFrame(frames.beat));
        return write(buf,...args);
      });
    }
    const read=b.read;
    b.read=async n=>{
      const buf=await read(n);
      if(n===bytes) await delay(4);
      return buf;
    };
    const [tx,rx]=await both(a,b,rows);
    assert.equal(tx.rttMs.start.n,5);
    assert.ok(tx.upMbps>0&&tx.downMbps>0&&tx.rttMs.start.p50>=0);
    assert.equal(tx.batchBytes,bytes);
    assert.deepEqual(rx,{...tx,upMbps:tx.downMbps,downMbps:tx.upMbps});
    for(const sizes of counts) assert.equal(sizes.filter(n=>n===16+bytes).length,2);
    for(const sizes of counts) sizes.length=0;
    const [end,other]=await both(a,b,rows,true);
    assert.deepEqual(other,{...end,upMbps:end.downMbps,downMbps:end.upMbps});
    assert.equal(end.rttMs.end.n,3);
    assert.equal(end.batchBytes,bytes);
    for(const sizes of counts) assert.equal(sizes.filter(n=>n===16+bytes).length,2);
    t.mock.reset();
    const next=Buffer.alloc(16);
    next.write('MSG1');
    await limit(Promise.all([send(a.socket,next),b.read(16).then(buf=>assert.deepEqual(buf,next))]),1000);
  });

test('absent edge sends nothing, and a silent or lost peer cannot hang the route',async t=>{
  assert.equal(await measureFlashEdge(undefined,{outgoing:false,rows:8}),undefined);
  const [a]=pair(t);
  await assert.rejects(limit(measureFlashEdge(a,{outgoing:false,rows:8,timeout:30}),1000),/deadline/);
  assert.ok(a.socket.destroyed);
  const [b,c]=pair(t);
  const probe=measureFlashEdge(b,{outgoing:false,rows:8,end:true});
  c.socket.end();
  await assert.rejects(limit(probe,1000),/EOF|closed|lost/i);
  assert.ok(b.socket.destroyed);
});

test('Flash edge rejects mismatched phases, malformed sizes and nonfinite measurements',async t=>{
  const [a,b]=pair(t);
  await assert.rejects(limit(Promise.all([
    measureFlashEdge(a,{outgoing:true,rows:8}),
    measureFlashEdge(b,{outgoing:false,rows:8,end:true})
  ]),1000),/Unexpected Flash edge probe/);
  const [c,d]=pair(t);
  const header=Buffer.alloc(16);
  header.write('FEP1');
  header.writeUInt32LE(1,8);
  header.writeUInt32LE(0xffffffff,12);
  await assert.rejects(limit(Promise.all([
    send(c.socket,header),measureFlashEdge(d,{outgoing:false,rows:8})
  ]),1000),/Unexpected Flash edge probe/);
  const [e,f]=pair(t);
  const write=e.socket.write.bind(e.socket);
  t.mock.method(e.socket,'write',function(buf,...args) {
    if(buf.toString('ascii',0,4)==='FER1') buf.writeDoubleLE(NaN,16);
    return write(buf,...args);
  });
  await assert.rejects(both(e,f,8),/Invalid Flash edge measurements/);
});
