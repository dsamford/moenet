import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair,PassThrough} from 'node:stream';
import {primeFlash,waitFlashPeers} from '../tools/flash-peer-links.mjs';
import {flashDesk} from '../runtime/wan/flash-enrolled.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {reader} from '../runtime/wan/transport.mjs';

const fingerprint='a'.repeat(64),log=()=>{};
test('Flash enrollment negotiates startup probes independently of direct links and only with shared reports',async t=>{
  const id='worker',site='lab',session={fingerprint,sites:[{id:'coordinator'},{id:site}]};
  for(const [offer,report,enabled,expected] of [
    [1,1,true,true],[undefined,1,true,false],[true,1,true,false],[1,undefined,true,false],[1,1,false,false]
  ]) {
    const socket=new PassThrough(),ready=Promise.withResolvers();
    t.after(()=>socket.destroy());
    let reply;
    const desk=flashDesk({put:(_,response)=>{reply=response;},prove(){},busy(){},classify:()=>({class:'internet'}),
      get:(_,timeout)=>timeout?{ready:true}:{id,site,fingerprint,version:1,report,startupProbe:offer},
      reports:()=>enabled?{}:undefined,log:msg=>{if(msg.includes('is ready')) ready.resolve();}});
    const worker=desk.worker(socket);
    await ready.promise;
    assert.equal(reply.startupProbe,expected?1:undefined);
    assert.equal(desk.pick(session,{}).path.startupProbe,expected);
    socket.destroy();
    await worker;
  }
});

test('strict startup blocks legacy placement and unmeasured sessions before inference',async()=>{
  for(const msg of [{offer:1},{version:2,report:1},{version:2,startupProbe:1}]) {
    let reply;
    const desk=flashDesk({requireStartupProbe:true,log,reports:()=>true,prove(){},get:()=>msg,
      put:(_,value)=>{reply=value;},offer:()=>assert.fail(),run:()=>assert.fail()});
    await desk.worker({});
    assert.equal(reply.offered,false);
    assert.equal(reply.accepted,false);
    assert.match(reply.reason,/bandwidth/);
  }
});

function pair(t) {
  const sockets=duplexPair();
  for(const [i,socket] of sockets.entries()) {
    socket.on('error',()=>{});
    socket.once('close',()=>sockets[1-i].destroy());
    t.after(()=>socket.destroy());
  }
  return sockets;
}

// In-memory enrolled and peer streams. Run the broker, route confirmations
// and probes with the real readers and writers. No listener or GPU required.
async function mesh(t,{count=4,legacy,unshared,noMesh,refuse,corrupt}={}) {
  const hosts=Array.from({length:count},(_,i)=>'2001:db8::'+(i+1));
  const sites=Array.from({length:count+1},(_,i)=>({id:'site'+i,cards:[{first:i,last:i}]}));
  const session={fingerprint,sites,relay:true,rows:8,format:{wan:'int8',lan:'float32'}};
  const sockets=new Map(),traffic=[],paths=[],waiting=[];
  const group=hosts.map((host,i)=>{
    const [socket,worker]=pair(t),id=String(i+1).repeat(16);
    socket.remoteAddress=host;
    const shared=i!==unshared,startupProbe=shared&&i!==legacy,mesh=i!==noMesh;
    const path={socket:worker,read:reader(worker,true),shared,startupProbe:startupProbe&&i!==refuse,waitMs:5000};
    paths.push(path);
    waiting.push(waitFlashPeers(path,session,i+1,{id,mesh,address6:()=>host,observe:()=>assert.fail('unexpected IPv4'),
      async meet({address}) {
        const j=hosts.indexOf(address.host),key=[i,j].sort().join('-');
        if(!sockets.has(key)) sockets.set(key,pair(t));
        const peer=sockets.get(key)[i<j?0:1],write=peer.write.bind(peer);
        t.mock.method(peer,'write',function(data,...args) {
          const tag=data.toString('latin1',0,4);
          traffic.push({from:i,to:j,tag,bytes:data.length});
          if(i===corrupt&&tag==='FER1') data.writeDoubleLE(0,48);
          return write(data,...args);
        });
        return {socket:peer,read:reader(peer,true),rttMs:3,setupTimes:i<j?[1,2,3,4,5]:undefined,
          async warm(){},close(){peer.destroy();},get lost(){return peer.destroyed;}};
      }},log));
    return {id,site:sites[i+1].id,fingerprint,socket,peerLinks:true,mesh,
      path:{socket,read:reader(socket,true),shared,startupProbe,link:{rttMs:3}}};
  });
  const activate=await primeFlash(group,session,log);
  assert.deepEqual(traffic,[],'no probes while the mesh is idle');
  const [hops]=await limit(Promise.all([activate(),...waiting]),4000);
  return {paths,traffic,hops,sockets,group};
}

test('active direct startup probes use the approved frame size and alternate disjoint pairs',async t=>{
  const {paths,traffic,hops,sockets}=await mesh(t);
  assert.deepEqual(hops.map(h=>h.mode),['direct','direct','direct']);
  assert.equal(sockets.size,6);
  assert.ok(traffic.every(e=>Math.abs(e.from-e.to)===1),'standby sockets stay idle');
  const middle=traffic.findIndex(e=>e.from===1&&e.tag==='FEP1');
  assert.deepEqual(traffic.slice(0,middle).filter(e=>e.tag==='FER1').map(e=>e.from).sort(),[0,2]);
  const bytes=flashCodec.wireSize(8,false,'int8');
  for(const i of [0,1,2]) {
    const tx=paths[i].peers.after,rx=paths[i+1].peers.before;
    assert.equal(tx.startup.rttMs.start.n,5);
    assert.ok(tx.startup.upMbps>0&&tx.startup.downMbps>0);
    assert.equal(tx.startup.batchBytes,bytes);
    assert.deepEqual(rx.startup,{...tx.startup,upMbps:tx.startup.downMbps,downMbps:tx.startup.upMbps});
    for(const [from,to] of [[i,i+1],[i+1,i]])
      assert.equal(traffic.filter(e=>e.from===from&&e.to===to&&e.bytes===16+bytes).length,2);
    const header=Buffer.alloc(16);
    header.write('MSG1');
    const [,next]=await limit(Promise.all([send(tx.socket,header),rx.read(16)]),1000);
    assert.deepEqual(next,header);
  }
});

test('a mixed mesh probes only pairs with both capabilities, shared reports and mesh consent',async t=>{
  const {paths,hops,traffic}=await mesh(t,{count:5,legacy:0,unshared:3,noMesh:4});
  assert.ok(hops.every(h=>h.mode==='direct'));
  assert.equal(paths[0].peers.after.start.n,5);
  assert.equal(paths[0].peers.after.measure,true);
  assert.equal(paths[0].peers.after.startup,undefined);
  assert.equal(paths[1].peers.before.startup,undefined);
  assert.ok(paths[1].peers.after.startup&&paths[2].peers.before.startup);
  assert.equal(paths[2].peers.after.measure,false);
  assert.equal(paths[4].peers.before.measure,false);
  assert.deepEqual(traffic.filter(e=>e.tag==='FER1').map(e=>[e.from,e.to]),[[1,2]]);
});

for(const [reason,options] of [['unnegotiated request',{refuse:0}],['invalid second-round result',{corrupt:1}]])
  test('a Flash '+reason+' discards every candidate before the enrolled handshake',async t=>{
    const {paths,hops,traffic,sockets,group}=await mesh(t,{count:3,...options});
    assert.deepEqual(hops.map(h=>h.mode),['relay','relay']);
    assert.ok(paths.every(path=>!path.peers&&!path.standby.length));
    assert.ok([...sockets.values()].flat().every(socket=>socket.destroyed));
    assert.equal(traffic.filter(e=>e.tag==='FER1').length,options.refuse===0?0:2);
    const hello=Buffer.alloc(53);
    hello.write('FLH2');
    for(const [i,path] of paths.entries()) {
      const [,next]=await limit(Promise.all([send(group[i].socket,hello),path.read(53)]),1000);
      assert.deepEqual(next,hello);
    }
  });
