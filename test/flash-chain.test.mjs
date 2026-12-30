import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {readFileSync} from 'node:fs';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {dialChain,listenChain} from '../runtime/wan/chain-tls.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {flashSession,flashHandshake,flashCursor,serveFlashHop} from '../runtime/wan/flash-chain.mjs';
import {flashAlpn} from '../runtime/wan/flash-enrolled.mjs';

const options={epoch:4,manifestSha256:'1a'.repeat(32),rows:8,pipeline:2};
const timeout=15000,host='127.0.0.1';
let plan;
function route(changes={}) {
  plan??=planFlashDistributed(JSON.parse(readFileSync(new URL('../examples/flash-workers.json',import.meta.url))));
  return flashSession(plan,{...options,...changes});
}
function header(seq,pos,rows,wide=pos>=65536) {
  const h=Buffer.alloc(16);
  h.write(wide?'MSG2':'MSG1');
  h.writeUInt32LE(seq,4);
  h.writeUInt32LE(3,8);
  h.writeUInt32LE(wide?pos*64+rows-1:pos*65536+rows,12);
  return h;
}
function frame(seq,pos,rows,tail=false,value=seq) {
  const b=Buffer.alloc(flashCodec.wireSize(rows,tail,'float32'));
  header(seq,pos,rows).copy(b);
  new Float32Array(b.buffer,16).fill(value);
  return b;
}
function pipePair(t) {
  // The decoder signals end of input before reading its final reply.
  // Keep the default autoDestroy to catch an iterator destroying the
  // writable side at EOF with replies still in flight.
  const pair=duplexPair({allowHalfOpen:true});
  for(const socket of pair) {
    socket.on('error',()=>{});
    t.after(()=>{socket.destroy();});
  }
  return pair;
}

test('Flash route binds a complete expert map, manifest, epoch and valid pipeline',()=>{
  const s=route();
  assert.equal(s.sites.length,5);
  assert.equal(s.sites.flatMap(x=>x.cards).length,11);
  assert.deepEqual(s.ranges[5],[['lab/Vulkan3',0,384],['lab/Vulkan6',384,128]]);
  assert.equal(s.ranges.length,36);
  assert.equal(s.fingerprint,route().fingerprint);
  for(const x of [{epoch:5},{manifestSha256:'b2'.repeat(32)},{format:'int8'},{pipeline:3}])
    assert.notEqual(s.fingerprint,route(x).fingerprint);
  for(const x of [{epoch:0},{manifestSha256:'bad'},{pipeline:1},{pipeline:17},{rows:9}])
    assert.throws(()=>route(x));
  for(const change of [p=>p.expertMoves[0].to='worker-b/Vulkan0',p=>p.expertMoves[0].firstExpert--,
    p=>p.devices[1].spareBytes=-1,p=>p.devices[3].firstLayer++,p=>p.mtp=false]) {
    const p=structuredClone(plan);change(p);
    assert.throws(()=>flashSession(p,options));
  }
});

test('an enrolled relay binds the route, protocol and destination ordinal before computation',async t=>{
  const s=route({relay:true});
  assert.notEqual(s.fingerprint,route().fingerprint);
  const [down,up]=pipePair(t);
  for(const socket of [down,up]) Object.assign(socket,{authorized:true,alpnProtocol:flashAlpn,getProtocol:()=>'TLSv1.3'});
  await assert.rejects(flashHandshake(s,0,null,down,timeout),/endpoints/);
  await assert.rejects(flashHandshake(s,0,null,{...down,alpnProtocol:'moenet-chain/1'},timeout,undefined,1),/TLS/);
  const worker=flashHandshake(s,2,up,null,timeout,undefined,2);
  // Send a valid first-site challenge to the second site.
  const hello=Buffer.concat([Buffer.from('FLH2'),Buffer.from([1]),Buffer.from(s.fingerprint,'hex'),Buffer.alloc(16)]);
  down.write(hello);
  await assert.rejects(worker,/mismatch/);
});

test('equal-format relay links forward the exact packed residual across four workers',async t=>{
  const s=route({relay:true,format:'int8'}),[decoder,pipe]=pipePair(t);
  const input=frame(1,0,1),packed=flashCodec.packFrame(input,1,false,'int8');
  // A legal but non-maximal INT8 block. Re-encoding would change its bytes.
  const answer=Buffer.from(packed);
  answer.fill(32,16,48);
  const end=Buffer.alloc(16);
  end.write('FLE1');end.writeUInt32LE(1,4);
  const peers=s.sites.slice(1).map((_,i)=>{
    const [remote,socket]=pipePair(t),read=reader(remote,true);
    const work=(async()=>{
      assert.deepEqual(await read(packed.length),i?answer:packed);
      remote.write(i===s.sites.length-2?flashCodec.packFrame(frame(1,0,1,true),1,true,'int8'):answer);
      assert.deepEqual(await read(16),end);
      remote.write(end);
    })();
    return {work,link:{socket,read:reader(socket,true),format:'int8'}};
  });
  const stages=[{id:s.sites[0].cards[0].id,forward:async frame=>frame}];
  const response=reader(decoder,true)(flashCodec.wireSize(1,true,'float32'));
  decoder.end(input);
  const [result,output]=await limit(Promise.all([
    serveFlashHop(s,0,{relays:peers.map(p=>p.link)},stages,{pipe,timeout}),response,...peers.map(p=>p.work)
  ]),timeout);
  assert.equal(result.wire.peers.length,4);
  assert.ok(Math.abs(output.readFloatLE(16)-1)<0.001);
});

test('Flash cursor enforces ordered verification windows and canonical 1M framing',()=>{
  const s=route(),step=flashCursor(s);
  assert.deepEqual(step(header(1,0,8)),{seq:1,pos:0,rows:8});
  step(header(2,8,4));
  const wrong=header(3,9,4);wrong.writeUInt32LE(2,8);
  for(const bad of [wrong,header(2,9,4),header(4,9,4),header(3,13,4),header(3,8,4),header(3,7,4),
    header(3,9,0),header(3,9,9),header(3,9,4,true),Buffer.alloc(15)]) assert.throws(()=>step(bad));
  assert.deepEqual(step(header(3,9,4)),{seq:3,pos:9,rows:4});
  const tight=flashCursor({...s,rollback:3});
  tight(header(1,0,8));
  assert.throws(()=>tight(header(2,4,4)));
  tight(header(2,5,4));
  const full=flashCursor(s);
  for(let pos=0;pos<s.context;pos+=8) full(header(pos/8+1,pos,8));
  assert.throws(()=>full(header(s.context/8+1,s.context,1)));
});

async function edges(t,lab,n) {
  const up=[],down=[];
  for(let i=1;i<n;i++) {
    const a=lab.workers[i-1],b=lab.workers[i];
    const server=await listenChain({...b,host,port:0,clientName:a.name,timeoutMs:timeout});
    t.after(server.close);
    const socket=await dialChain({...a,host,port:server.port,servername:b.name,timeoutMs:timeout});
    down[i-1]=socket;
    t.after(()=>{socket.destroy();});
    up[i]=await server.accept();
  }
  return {up,down};
}

test('Flash sites use mutual TLS on loopback and ordered per-card lanes',async t=>{
  let lab;
  try {lab=await labTls(5,true);}
  catch(e) {if(e.message==='Loopback TLS fixtures require OpenSSL 3') return t.skip(e.message);throw e;}
  t.after(lab.close);
  await t.test('route tampering aborts before any inference',async t=>{
    const s=route(),changed=route({epoch:s.epoch+1});
    const {up,down}=await edges(t,lab,s.sites.length);
    const attempts=await Promise.allSettled(s.sites.map((_,i)=>
      flashHandshake(i===2?changed:s,i,up[i],down[i],timeout)));
    assert.ok(attempts.every(r=>r.status==='rejected'));
    assert.match(attempts[2].reason.message,/mismatch/);
  });
  const twoSites=planFlashDistributed(JSON.parse(readFileSync(new URL('../examples/flash-lab.json',import.meta.url))));
  const routes=['float32','bf16','int8'].flatMap(format=>[route({format}),flashSession(twoSites,{...options,format})]);
  for(const s of routes) await t.test(s.sites.length+' sites, '+s.format+' prefill, rejection, tail and drain',async t=>{
    const {format}=s,{up,down}=await edges(t,lab,s.sites.length);
    if(s.sites.length===2) assert.deepEqual(s.sites.map(site=>site.cards.length),[1,10]);
    const links=await Promise.all(s.sites.map((_,i)=>flashHandshake(s,i,up[i],down[i],timeout)));
    const [decoder,pipe]=pipePair(t);
    const batches=[[1,0,8],[2,8,4],[3,9,4],[4,13,1]];
    const second=Promise.withResolvers(),history=[];
    const stages=s.sites.map(site=>site.cards.map(card=>{
      const seen=[];
      history.push(seen);
      return {id:card.id,async forward(b,{seq,pos,rows}) {
        seen.push(seq);
        if(card.first===1&&seq===2) second.resolve();
        if(card.last===36&&seq===1) {
          // The next request may start, but no third frame can pass the
          // coordinator before this reply when pipeline depth is two.
          await limit(second.promise,timeout);
          assert.deepEqual(history[0],[1,2]);
        }
        assert.ok(b.subarray(0,16).equals(header(seq,pos,rows)));
        assert.ok(Math.abs(b.readFloatLE(16)-(seq+card.first-1))<0.001);
        return frame(seq,pos,rows,card.last===36,seq+card.last);
      }};
    }));
    const work=links.map((link,i)=>serveFlashHop(s,i,link,stages[i],{pipe:i?undefined:pipe,timeout}));
    const read=reader(decoder,true);
    const output=(async()=>{
      decoder.end(Buffer.concat(batches.map(args=>frame(...args))));
      for(const [seq,pos,rows] of batches) {
        const raw=await limit(read(flashCodec.wireSize(rows,true,'float32')),timeout);
        assert.ok(raw.subarray(0,16).equals(header(seq,pos,rows)));
        for(const offset of [16,raw.length-4]) assert.ok(Math.abs(raw.readFloatLE(offset)-seq-36)<0.001);
      }
    })();
    const results=await Promise.all([...work,output]);
    for(const seen of history) assert.deepEqual(seen,[1,2,3,4]);
    const bytes=(tail,kind)=>batches.reduce((sum,[,,rows])=>sum+flashCodec.wireSize(rows,tail,kind),0);
    const forward=bytes(false,format),back=bytes(true,format);
    for(const [i,r] of results.slice(0,-1).entries()) {
      const last=i===s.sites.length-1;
      assert.equal(r.frames,batches.length);
      assert.equal(r.received,(i?forward:bytes(false,'float32'))+(last?0:back));
      assert.equal(r.sent,(last?0:forward)+(i?back:bytes(true,'float32')));
      assert.deepEqual(r.wire,{
        sentBytes:(last?0:forward)+(i?back:0),
        receivedBytes:(i?forward:0)+(last?0:back),
        upstream:{sentBytes:i?back:0,receivedBytes:i?forward:0},
        downstream:{sentBytes:last?0:forward,receivedBytes:last?0:back}
      });
    }
  });
});

test('invalid TLS, stage order, damaged payload and incomplete drain fail closed',async t=>{
  const s=route();
  await assert.rejects(flashHandshake(s,0,null,{},timeout),/TLS/);
  const id=s.sites[0].cards[0].id;
  async function bad(input,stage,pattern) {
    const [decoder,pipe]=pipePair(t);
    decoder.end(input);
    await assert.rejects(serveFlashHop(s,0,{},[stage],{pipe,timeout}),pattern);
  }
  const pass={id,forward:async b=>b};
  await bad(Buffer.alloc(0),pass,/Empty/);
  await bad(frame(1,0,1),{...pass,id:'wrong'},/stage order/);
  await bad(frame(1,0,1).subarray(0,100),pass,/EOF/);
  await bad(frame(1,0,1,false,NaN),pass,/Nonfinite/);
  await bad(frame(1,0,1),{id,forward:async()=>frame(2,0,1,true)},/reply|sequence/);
  await bad(frame(1,0,1),{id,forward:async b=>{
    b.writeUInt32LE(2,4);
    return b.subarray(0,flashCodec.wireSize(1,true,'float32'));
  }},/reply|sequence/);
  await bad(frame(1,0,1),{id,forward:async()=>frame(1,0,1,true,Infinity)},/Nonfinite/);
  const [decoder,pipe]=pipePair(t),[remote,down]=pipePair(t);
  decoder.resume();remote.resume();
  const answer=frame(1,0,1,true);
  const replies=[answer.subarray(0,16),answer.subarray(16),Buffer.alloc(16)];
  decoder.end(frame(1,0,1));
  await assert.rejects(serveFlashHop(s,0,{down,readDown:async()=>replies.shift()},[pass],{pipe,timeout}),/drain/);
});
