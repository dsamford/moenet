import test from 'node:test';
import assert from 'node:assert/strict';
import {X509Certificate} from 'node:crypto';
import {once} from 'node:events';
import {connect as plain,createServer} from 'node:net';
import {connect as tls} from 'node:tls';
import {setTimeout as pause} from 'node:timers/promises';
import {dialPeer,isPublic6,listenPeers,meetPeer,newPeerSession,publicAddress6,peerAddress,readPeerCertificate,temporaryIdentity} from '../runtime/wan/peer-link.mjs';
import {send} from '../runtime/wan/peer.mjs';
import {PeerSite,introduceMachines} from '../tools/gpu-peer-links.mjs';

const [a,b,c]=['a','b','c'].map(x=>x.repeat(16)),host='127.0.0.1';
async function freePort() {
  const s=createServer().listen(0,host);
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(r=>s.close(r));
  return port;
}
const refused=port=>new Promise(resolve=>{
  const s=plain(port,host);
  s.once('connect',()=>{s.destroy();resolve(false);});
  s.once('error',()=>resolve(true));
});
const pair=(session=newPeerSession())=>({session,A:temporaryIdentity(session,a),B:temporaryIdentity(session,b)});
const cert=(identity,session,id)=>readPeerCertificate(identity.cert,session,id);

test('a certificate is made without OpenSSL and names one machine and one session',()=>{
  const {session,A}=pair(),x=cert(A,session,a);
  assert.ok(x instanceof X509Certificate&&x.checkIssued(x));
  assert.ok(new Date(x.validFrom)<new Date()&&new Date(x.validTo)>new Date());
  assert.throws(()=>cert(A,session,b),/another machine or session/);
  assert.throws(()=>cert(A,newPeerSession(),a),/another machine or session/);
  assert.throws(()=>readPeerCertificate('x',session,a),/Invalid/);
  // The signature covers the name.
  const der=Buffer.from(x.raw),at=der.indexOf(a);
  der.write(b,at);
  assert.throws(()=>readPeerCertificate('-----BEGIN CERTIFICATE-----\n'+der.toString('base64')+'\n-----END CERTIFICATE-----\n',session,b),/another machine or session/);
  // Two sessions never share a key.
  assert.notEqual(temporaryIdentity(session,a).key,A.key);
});

test('two introduced machines connect once, know the round trip, and the port closes',async t=>{
  const {session,A,B}=pair(),port=await freePort();
  const waiting=listenPeers({host,port,identity:B,expected:new Map([[a,cert(A,session,a)]])});
  await pause(50);
  const link=await dialPeer({address:{host,port},identity:A,expected:cert(B,session,b)});
  const other=(await waiting).get(a);
  t.after(()=>{link.close();other.close();});
  assert.equal(link.rttMs,other.rttMs);
  assert.ok(await refused(port));
  await send(link.socket,Buffer.alloc(16,7));
  // A header stays until it is taken.
  assert.equal(await other.header(),await other.header());
  assert.deepEqual(await other.header(),Buffer.alloc(16,7));
});

test('strangers, old and swapped certificates and second connections are refused',async t=>{
  const {session,A,B}=pair(),old=pair(),third=temporaryIdentity(session,c),port=await freePort();
  const waiting=listenPeers({host,port,identity:B,expected:new Map([[a,cert(A,session,a)]]),ms:1500});
  await pause(50);
  const address={host,port},expected=cert(B,session,b);
  for(const identity of [old.A,third,B]) await assert.rejects(dialPeer({address,identity,expected,ms:400}));
  // Without any certificate.
  const bare=tls({host,port,rejectUnauthorized:false,ALPNProtocols:['moenet-peer/1']});
  bare.on('error',()=>{});
  await once(bare,'close');
  // The dialing side checks too: this server is not the machine it was told.
  await assert.rejects(dialPeer({address,identity:A,expected:cert(third,session,c)}),e=>e.refused===true);
  const again=(await waiting);
  assert.ok(again.size<=1);
  for(const l of again.values()) l.close();

  const next=await freePort(),second=listenPeers({host,port:next,identity:B,expected:new Map([[a,cert(A,session,a)],[c,cert(third,session,c)]]),ms:800});
  await pause(50);
  const first=await dialPeer({address:{host,port:next},identity:A,expected});
  await assert.rejects(dialPeer({address:{host,port:next},identity:A,expected,ms:400}));
  const links=await second;
  t.after(()=>{first.close();for(const l of links.values()) l.close();});
  assert.deepEqual([...links.keys()],[a]);
  assert.ok(!links.get(a).lost);
});

test('the port closes when nobody comes, also with half-open connections',async()=>{
  const {session,A,B}=pair(),port=await freePort(),started=performance.now();
  const waiting=listenPeers({host,port,identity:B,expected:new Map([[a,cert(A,session,a)]]),ms:400});
  await pause(50);
  const idle=plain(port,host);
  idle.on('error',()=>{});
  const closed=once(idle,'close');
  assert.equal((await waiting).size,0);
  assert.ok(performance.now()-started<1500);
  await closed;
  assert.ok(await refused(port));
  await assert.rejects(dialPeer({address:{host,port},identity:A,expected:cert(B,session,b),ms:400}));
});

test('a link notices silence, and takes only signs of life on the way back',async t=>{
  const {session,A,B}=pair(),port=await freePort(),beating={everyMs:40,silentMs:300};
  const waiting=listenPeers({host,port,identity:B,expected:new Map([[a,cert(A,session,a)]]),beating});
  await pause(50);
  const link=await dialPeer({address:{host,port},identity:A,expected:cert(B,session,b),beating}),other=(await waiting).get(a);
  t.after(()=>{link.close();other.close();});
  const drained=link.drain();
  drained.catch(()=>{});
  await pause(500);
  assert.ok(!link.lost&&!other.lost);
  await send(other.socket,Buffer.alloc(16,1));
  await assert.rejects(drained,/Unexpected data/);
  const closed=new Promise(resolve=>link.socket.once('close',resolve));
  other.life.stop();
  await closed;
});

test('addresses',()=>{
  assert.deepEqual(peerAddress('example.org:18443'),{host:'example.org',port:18443});
  assert.deepEqual(peerAddress('[::1]:1'),{host:'::1',port:1});
  for(const x of ['example.org','x:0','x:70000','a b:1','::1:5','[x]:1',':1',undefined]) assert.throws(()=>peerAddress(x),/HOST:PORT/);
});

// A connection between two ends that both dialed, as simultaneous dialing gives.
async function twins(t) {
  const server=createServer().listen(0,host);
  await once(server,'listening');
  const x=plain(server.address().port,host),[y]=await once(server,'connection');
  server.close();
  t.after(()=>{x.destroy();y.destroy();});
  return [x,y].map(socket=>{
    socket.on('error',()=>{});
    let tries=0;
    return options=>{
      assert.equal(options.localPort,20001);
      // The first try is refused. The second one meets the other side.
      if(!tries++) return plain(1,host);
      setImmediate(()=>socket.emit('connect'));
      return socket;
    };
  });
}
test('two machines that dial each other at once share one checked connection',async t=>{
  const {session,A,B}=pair(),[one,two]=await twins(t),common={address:{host,port:20002},port:20001};
  const [x,y]=await Promise.all([meetPeer({...common,client:true,identity:A,expected:cert(B,session,b),connectTo:one}),
    meetPeer({...common,client:false,identity:B,expected:cert(A,session,a),connectTo:two})]);
  t.after(()=>{x.close();y.close();});
  assert.equal(x.rttMs,y.rttMs);
  await Promise.all([x.warm(),y.warm()]);
  await send(x.socket,Buffer.alloc(16,7));
  assert.deepEqual(await y.header(),Buffer.alloc(16,7));
});

test('a stranger at the other end is refused, and nobody there ends in time',async t=>{
  const {session,A,B}=pair(),third=temporaryIdentity(session,c),[one,two]=await twins(t),common={address:{host,port:20002},port:20001};
  const [x,y]=await Promise.allSettled([meetPeer({...common,client:true,identity:A,expected:cert(B,session,b),connectTo:one}),
    meetPeer({...common,client:false,identity:third,expected:cert(A,session,a),connectTo:two})]);
  assert.equal(x.reason.refused,true);
  assert.equal(y.status,'rejected');
  // The same with the stranger as the one that starts the handshake.
  const [three,four]=await twins(t);
  const [,z]=await Promise.allSettled([meetPeer({...common,client:true,identity:third,expected:cert(B,session,b),connectTo:three}),
    meetPeer({...common,client:false,identity:B,expected:cert(A,session,a),connectTo:four})]);
  assert.equal(z.reason?.refused,true);
  const start=performance.now();
  await assert.rejects(meetPeer({address:{host,port:1},port:0,client:true,identity:A,expected:cert(B,session,b),ms:300}),/No direct connection/);
  assert.ok(performance.now()-start<1500);
});

test('public IPv6 addresses only',()=>{
  const list=x=>({eth0:x.map(address=>({address,family:'IPv6',internal:false}))});
  assert.equal(publicAddress6(list(['fe80::1','fd00::5','2001:db8::7'])),'2001:db8::7');
  assert.equal(publicAddress6(list(['fe80::1','fd00::5','::1'])),undefined);
  assert.ok(!isPublic6('10.0.0.1')&&!isPublic6('ff02::1'));
});

// Machines behind routers. `meet` notes what each one is told to dial.
function homes(session,list) {
  const told=[],machines=list.map(({id,seen,own,rttMs,six,address})=>{
    const site=new PeerSite({id,address,observe:async port=>({seen:{host:seen,port:port+1},own}),address6:()=>six,brokerLimitMs:200,limitMs:200,
      meet:async o=>{told.push({id,...o});throw Error('x');}});
    return {id,enabled:true,rttMs,async talk(m) {return JSON.parse(JSON.stringify(await site.handle(JSON.parse(JSON.stringify(m)))));}};
  });
  return introduceMachines(machines,{formatOf:()=>'float32',sessionId:session}).then(peers=>({told,peers}));
}
test('both dial the seen address at the same moment, and private addresses stay at home',async()=>{
  const {told,peers}=await homes(newPeerSession(),[{id:a,seen:'203.0.113.5',own:'192.168.1.2',rttMs:40},{id:b,seen:'198.51.100.6',own:'192.168.1.2',rttMs:10}]);
  // A pair that misses each other gets one second try, from new ports.
  assert.equal(told.length,4);
  const [x,y]=[a,b].map(id=>told.find(z=>z.id===id));
  // Each dials from its new port to the port that the coordinator saw.
  assert.deepEqual([x.address.host,y.address.host],['198.51.100.6','203.0.113.5']);
  assert.deepEqual([x.address.port,y.address.port],[y.port+1,x.port+1]);
  // The nearer one waits for the difference of half the round trips.
  assert.deepEqual([x.delayMs,y.delayMs,x.client,y.client],[0,15,true,false]);
  assert.deepEqual(peers.links,[]);
  assert.deepEqual(peers.relayed({ids:[a,b],hops:['relay']}),['routers']);
});

test('IPv6 comes first, then IPv4, and one private address beside the coordinator is not dialed',async()=>{
  const both=await homes(newPeerSession(),[{id:a,seen:'203.0.113.5',own:'192.168.1.2',six:'2001:db8::1'},{id:b,seen:'198.51.100.6',own:'192.168.1.3',six:'2001:db8::2'}]);
  assert.deepEqual(both.told.map(x=>x.address.host.includes(':')),[true,true,false,false,false,false]);
  assert.equal(both.told[0].localAddress,both.told[0].id===a?'2001:db8::1':'2001:db8::2');
  const beside=await homes(newPeerSession(),[{id:a,seen:'192.168.1.2',own:'192.168.1.2'},{id:b,seen:'198.51.100.6',own:'192.168.1.3'}]);
  assert.deepEqual(beside.told,[]);
  assert.deepEqual(beside.peers.relayed({ids:[a,b],hops:['relay']}),['no-address']);
});

test('only consecutive opted-in sites can exchange endpoints',async()=>{
  const calls=[];
  const machines=[a,b,c].map((id,index)=>{
    const site=new PeerSite({id,address6:()=>undefined,
      observe:async port=>({seen:{host:'203.0.113.'+(index+1),port},own:'10.0.0.1'}),
      meet:async()=>{throw Error('relay');}});
    return {id,enabled:true,talk:async m=>{
      if(m.meet) calls.push([id,m.meet.map(x=>x.id)]);
      return site.handle(m);
    }};
  });
  await introduceMachines(machines,{formatOf:()=>'float32'});
  const round=[[a,[b]],[b,[a,c]],[c,[b]]];
  assert.deepEqual(calls,[...round,...round]);
  calls.length=0;
  machines[1].enabled=false;
  const peers=await introduceMachines(machines,{formatOf:()=>'float32'});
  assert.equal(calls.length,0);
  assert.deepEqual(peers.links,[]);
});

test('a port that already has a connection to the coordinator is replaced by another one',async t=>{
  const broker=createServer(s=>s.on('error',()=>{})).listen(0,host);
  await once(broker,'listening');
  const sockets=[];
  t.after(()=>{for(const s of sockets) s.destroy();broker.close();});
  const open=async localPort=>{
    const s=plain({host,port:broker.address().port,localAddress:host,localPort});
    sockets.push(s);
    await once(s,'connect');
    return s.localPort;
  };
  const used=await open(),codes=[],tried=[];
  const site=new PeerSite({id:a,address6:()=>undefined,observe:async port=>{
    tried.push(port);
    await open(tried.length===1?used:undefined).catch(e=>{codes.push(e.code);throw e;});
    return {seen:{host:'203.0.113.7',port},own:'10.0.0.7'};
  }});
  const [found]=await site.prepare([{id:b,family:4}]);
  assert.equal(codes.length,1);
  assert.ok(['EADDRNOTAVAIL','EADDRINUSE'].includes(codes[0]),codes[0]);
  assert.deepEqual(found.seen,{host:'203.0.113.7',port:tried[1]});
});

test('a remote named address may not resolve to a private destination',async()=>{
  const {session,B}=pair(),site=new PeerSite({id:a});
  await site.handle({session});
  for(const host of ['127.0.0.1','::ffff:127.0.0.1','localhost']) {
    const {links}=await site.handle({session,introduce:[{id:b,certificate:B.cert,address:{host,port:1},near:false}]});
    assert.deepEqual(links,[{id:b,ok:false,reason:'refused'}]);
  }
  await assert.rejects(site.handle({session,prepare:[{id:b,family:4},{id:b,family:4}]}),/Invalid introduction/);
  await assert.rejects(site.handle({session,keep:[b,c,a]}),/Invalid introduction/);
  site.close();
});

test('a named address gets a second try when a machine was too busy for the first, a wrong certificate does not',async t=>{
  const limitMs=1000;
  for(const wrong of [false,true]) {
    const [open,listen,closed]=[await freePort(),await freePort(),await freePort()];
    const sites=[[a,open,open],[b,closed,listen]].map(([id,port,own])=>
      new PeerSite({id,address:host+':'+port,listen:host+':'+own,limitMs,address6:()=>undefined}));
    t.after(()=>sites.forEach(s=>s.close()));
    // Only `b` can reach `a`. It is busy for longer than `a` waits the first time.
    let calls=0;
    const machines=sites.map(site=>({id:site.id,enabled:true,host,talk:async m=>{
      if(site.id===b&&m.introduce&&++calls===2) {
        if(wrong) return {links:[{id:a,ok:false,reason:'refused'}]};
        await pause(1.5*limitMs);
      }
      return site.handle(m);
    }}));
    const peers=await introduceMachines(machines,{formatOf:()=>'float32'});
    assert.equal(calls,wrong?2:4);
    assert.equal(peers.links.length,wrong?0:1);
    if(wrong) assert.deepEqual(peers.relayed({ids:[a,b],hops:['relay']}),['refused']);
  }
});

// Exercise the coordinator with one endpoint reporting a refusal and
// the other reporting a timeout. No sockets are opened for these cases.
for(const [where,steps] of [
  ['first named direction',['named']],
  ['first named direction on retry',['named','named','named']],
  ['IPv6 before IPv4 and named addresses',[6]],
  ['IPv4 before named addresses',[6,4]],
  ['IPv4 on retry before named addresses',[6,4,'named','named',4]]
]) test('either endpoint can stop introductions on refusal at '+where,async()=>{
  const attempts=[[],[]];
  const machines=[a,b].map((id,i)=>({id,enabled:true,host,talk:async m=>{
    const other=i?a:b;
    if(m.prepare) {
      const ip=m.prepare[0].family===6?'2001:db8::'+(i+1):'203.0.113.'+(i+1);
      return {ports:[{id:other,seen:{host:ip,port:5600+i}}]};
    }
    if(m.introduce||m.meet) {
      const step=m.introduce?'named':m.meet[0].address.host.includes(':')?6:4;
      const stop=attempts[i].push(step)===steps.length&&i===steps.length%2;
      return {links:[{id:other,ok:false,reason:stop?'refused':'unreachable'}]};
    }
    return {certificate:temporaryIdentity(m.session,id).cert,address:{host,port:5700+i},
      ...(steps[0]===6&&{broker:1,ipv6:true})};
  }}));
  const peers=await introduceMachines(machines,{formatOf:()=>'float32'});
  assert.deepEqual(attempts,[steps,steps]);
  assert.deepEqual(peers.links,[]);
  assert.deepEqual(peers.relayed({ids:[a,b],hops:['relay']}),['refused']);
});
