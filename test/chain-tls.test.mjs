import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {X509Certificate} from 'node:crypto';
import {once} from 'node:events';
import * as net from 'node:net';
import * as tls from 'node:tls';
import {setTimeout as delay} from 'node:timers/promises';
import {dialChain,listenChain} from '../runtime/wan/chain-tls.mjs';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {endpoint,limit,send} from '../runtime/wan/peer.mjs';
import {reader} from '../runtime/wan/transport.mjs';

const host='127.0.0.1';

test('chain links require a named peer and an explicit TLS listener',async()=>{
  for(const connect of [listenChain,dialChain]) {
    await assert.rejects(connect({host,port:1,plaintextLoopback:true}),/mutual TLS/);
    await assert.rejects(connect({host,port:1}),/DNS/);
  }
  await assert.rejects(listenChain({port:0,clientName:'client.example'}),/explicit IP/);
});

test('one operator-configured chain hop over loopback',async t=>{
  let lab;
  try {lab=await labTls(2,true);}
  catch(e) {if(e.message==='Loopback TLS fixtures require OpenSSL 3') return t.skip(e.message); throw e;}
  t.after(lab.close);
  const [a,b]=lab.workers;
  const incoming={...b,host,port:0,clientName:a.name,timeoutMs:3000};
  const outgoing=port=>({...a,host,port,servername:b.name,timeoutMs:3000});
  async function listen(t,changes={}) {
    const listener=await listenChain({...incoming,...changes});
    t.after(listener.close);
    return listener;
  }

  await t.test('optional certificate pins bind both sides in addition to the DNS name',async t=>{
    const pin=site=>new X509Certificate(readFileSync(site.cert)).fingerprint256.replaceAll(':','').toLowerCase();
    const server=await listen(t,{peerSha256:pin(a)});
    const tx=await dialChain({...outgoing(server.port),peerSha256:pin(b)});
    t.after(()=>tx.destroy());
    assert.ok((await server.accept()).authorized);
    const wrong=await listen(t,{peerSha256:pin(b)});
    const client=await dialChain(outgoing(wrong.port));
    t.after(()=>client.destroy());
    await assert.rejects(wrong.accept(),/Wrong chain peer/);
    const other=await listen(t);
    await assert.rejects(dialChain({...outgoing(other.port),peerSha256:pin(a)}),/Wrong chain peer/);
  });

  await t.test('a late accept preserves traffic and the stream remains usable',async t=>{
    const server=await listen(t);
    const tx=await dialChain(outgoing(server.port));
    t.after(()=>tx.destroy());
    const frame=Buffer.alloc(78645,171);
    await send(tx,frame);
    await delay(30);
    const rx=await server.accept();
    for(const socket of [tx,rx]) {
      assert.ok(socket.authorized);
      assert.equal(socket.getProtocol(),'TLSv1.3');
      assert.equal(socket.alpnProtocol,'moenet-chain/1');
      assert.equal(socket.remoteAddress,host);
    }
    assert.equal(tx.localPort,rx.remotePort);
    await assert.rejects(server.accept(),/claimed/);
    const read=reader(rx);
    assert.deepEqual(await limit(read(frame.length),3000),frame);
    await send(tx,Buffer.from('next'));
    assert.equal((await limit(read(4),3000)).toString(),'next');
    await Promise.all([server.close(),server.close()]);
    assert.ok(rx.destroyed);
  });

  await t.test('an invalid client SAN is retained for a late accept',async t=>{
    const server=await listen(t,{clientName:lab.clientName});
    // TLS 1.3 clients can finish their handshake before the server checks
    // their certificate. Only accept() establishes the inbound identity.
    const tx=await dialChain(outgoing(server.port));
    t.after(()=>tx.destroy());
    await delay(30);
    await assert.rejects(server.accept(),/certificate or protocol/);
  });

  await t.test('a different server under the same CA is rejected',async t=>{
    const server=await listen(t);
    await assert.rejects(dialChain({...outgoing(server.port),servername:a.name}),/certificate|altnames/i);
    await assert.rejects(server.accept());
  });

  await t.test('a bank connection cannot be substituted for a chain link',async t=>{
    const server=await listen(t);
    const ep=endpoint(outgoing(server.port),false);
    const socket=tls.connect({...ep.credentials,host,port:server.port,servername:b.name});
    socket.on('error',()=>{});
    t.after(()=>socket.destroy());
    await assert.rejects(server.accept());
  });

  await t.test('passive waiting has no deadline and close releases blocked accept',async t=>{
    const server=await listen(t,{timeoutMs:30});
    const waiting=assert.rejects(server.accept(),/listener closed/);
    await delay(80);
    await server.close();
    await waiting;
    await assert.rejects(dialChain(outgoing(server.port)),/refused/i);
  });

  await t.test('a TCP connection that never starts TLS times out and releases the port',async t=>{
    const server=await listen(t,{timeoutMs:100});
    const socket=net.connect({host,port:server.port});
    socket.on('error',()=>{});
    t.after(()=>socket.destroy());
    await assert.rejects(server.accept(),/handshake timeout|deadline/i);
    await limit(server.close(),3000);
    await listen(t,{port:server.port});
  });

  await t.test('a failed bind and closing mid-handshake leave no listening or pending connection',async t=>{
    const server=await listen(t);
    await assert.rejects(listen(t,{port:server.port}),/EADDRINUSE/);
    const socket=net.connect({host,port:server.port});
    socket.on('error',()=>{});
    t.after(()=>socket.destroy());
    await once(socket,'connect');
    const waiting=assert.rejects(server.accept(),/listener closed/);
    await limit(server.close(),3000);
    await waiting;
  });

  await t.test('strangers before the expected peer are refused without ending a patient listener',async t=>{
    const refused=[];
    const patient=async(t,changes={})=>{
      const listener=await listenChain({...incoming,...changes},{onRefused:e=>refused.push(e.code??e.message)});
      t.after(listener.close);
      return listener;
    };
    const plain=async port=>{
      const socket=net.connect({host,port});
      socket.on('error',()=>{});
      t.after(()=>socket.destroy());
      await once(socket,'connect');
      return socket;
    };
    const server=await patient(t,{timeoutMs:200});
    const accepted=server.accept();
    // A port scan, bytes that aren't TLS, a silent connection and a wrong name.
    (await plain(server.port)).destroy();
    (await plain(server.port)).write('GET / HTTP/1.1\r\n\r\n');
    const silent=await plain(server.port);
    await limit(once(silent,'close'),3000);
    const wrong=await dialChain({...outgoing(server.port),...lab.client}).catch(e=>e);
    if(!(wrong instanceof Error)) await limit(once(wrong.resume(),'close'),3000);
    assert.ok(refused.length>=3,refused.join(', '));
    const open=await plain(server.port),closed=once(open,'close');
    const tx=await dialChain(outgoing(server.port));
    t.after(()=>tx.destroy());
    const rx=await limit(accepted,3000);
    assert.equal(rx.remotePort,tx.localPort);
    // The port closes and the other open handshake is dropped.
    await limit(closed,3000);
    await assert.rejects(dialChain(outgoing(server.port)),/refused/i);
    // The winning socket must outlive the initial 200 ms handshake deadline.
    await delay(300);
    await send(tx,Buffer.from('next'));
    assert.equal((await limit(reader(rx)(4),3000)).toString(),'next');

    // Closing ends the wait and drops open handshakes.
    const second=await patient(t);
    await plain(second.port);
    const waiting=assert.rejects(second.accept(),/listener closed/);
    await limit(second.close(),3000);
    await waiting;
    // A peer that proved its identity and then left is an error for a late accept.
    const third=await patient(t);
    const left=await dialChain(outgoing(third.port));
    await delay(50);
    left.destroy();
    await delay(50);
    await assert.rejects(limit(third.accept(),3000),/connection closed/);
  });

  await t.test('outbound connection to a stalled handshake times out',async t=>{
    const server=net.createServer(socket=>{socket.on('error',()=>{});socket.resume();});
    server.listen({host,port:0,exclusive:true});
    await once(server,'listening');
    t.after(()=>new Promise(resolve=>server.close(()=>resolve())));
    await assert.rejects(dialChain({...outgoing(server.address().port),timeoutMs:100}),/deadline/);
  });
});
