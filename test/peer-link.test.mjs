import test from 'node:test';
import assert from 'node:assert/strict';
import {X509Certificate} from 'node:crypto';
import {once} from 'node:events';
import {connect as plain,createServer} from 'node:net';
import {connect as tls} from 'node:tls';
import {setTimeout as pause} from 'node:timers/promises';
import {dialPeer,listenPeers,newPeerSession,peerAddress,readPeerCertificate,temporaryIdentity} from '../runtime/wan/peer-link.mjs';
import {send} from '../runtime/wan/peer.mjs';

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
