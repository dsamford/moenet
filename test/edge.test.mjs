import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {openEdge} from '../runtime/wan/edge.mjs';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {reader} from '../runtime/wan/transport.mjs';

async function fixture(t,duplex) {
  let lab;
  try {lab=await labTls(2,duplex);}
  catch(e) {if(e.message==='Loopback TLS fixtures require OpenSSL 3') return t.skip(e.message); throw e;}
  t.after(lab.close);
  return [{...lab.client,name:lab.clientName},...lab.workers];
}

test('persistent directed TLS 1.3 edges carry repeated binary frames around a three-peer route',async t=>{
  const peers=await fixture(t,true);
  if(!peers) return;
  const links=[];
  for(const [i,sender] of peers.entries()) {
    const receiver=peers[(i+1)%peers.length];
    const {tx,rx,close}=await openEdge(sender,receiver);
    t.after(close);
    for(const [socket,local] of [[tx,sender],[rx,receiver]]) {
      assert.equal(socket.remoteAddress,'127.0.0.1');
      assert.equal(socket.authorized,true);
      assert.equal(socket.getProtocol(),'TLSv1.3');
      assert.equal(socket.alpnProtocol,'moenet-edge/1');
      assert.equal(socket.getCertificate().subjectaltname,'DNS:'+local.name);
    }
    assert.equal(tx.localPort,rx.remotePort);
    links.push({tx,rx,read:reader(rx),close});
  }
  for(const frame of [Buffer.from([0,255,17]),Buffer.alloc(181005,0x93),Buffer.from('end')]) {
    let next=frame;
    for(const {tx,read} of links) {
      const [,received]=await limit(Promise.all([send(tx,next),read(frame.length)]),3000);
      next=received;
    }
    assert.deepEqual(next,frame);
  }
  const [{tx,rx}]=links;
  const disconnected=once(rx,'close');
  tx.destroy();
  await limit(disconnected,3000);
  for(const link of links) {
    await Promise.all([link.close(),link.close()]);
    assert.ok(link.tx.destroyed && link.rx.destroyed);
  }
});

test('both edge directions check the intended identity even within one lab CA',async t=>{
  const peers=await fixture(t,true);
  if(!peers) return;
  const [client,a,b]=peers;
  await assert.rejects(openEdge({...b,name:a.name},client),/certificate or protocol mismatch/i);
  await assert.rejects(openEdge(client,{...b,name:a.name}),/certificate|altnames/i);
  await assert.rejects(openEdge(a,a),/Distinct/);
  await assert.rejects(openEdge({...client,plaintextLoopback:true},a),/mutual TLS/);
  await assert.rejects(openEdge({...client,key:undefined},a),/Missing peer TLS/);
  await assert.rejects(openEdge(a,{...b,key:a.key}),/key/i);
});

test('ordinary lab certificates keep their original client and server roles',async t=>{
  const peers=await fixture(t);
  if(!peers) return;
  const [client,a,b]=peers;
  const edge=await openEdge(client,a);
  await edge.close();
  await assert.rejects(openEdge(a,b));
  await assert.rejects(openEdge(a,client));
});
