// A direct connection between two neighbouring machines, for one session. The
// coordinator introduces them over the connections that it already trusts: each
// side gets the certificate that the other one made for this session, and its
// address. Nothing here is enrolled, stored or reused, and the link carries
// model frames only.
//
// All trust comes from `temporaryIdentity` and the certificate that a neighbour
// is introduced with. Another system can replace both.
import {X509Certificate,createHash,generateKeyPairSync,randomBytes,sign} from 'node:crypto';
import {once} from 'node:events';
import {isIP} from 'node:net';
import {connect,createServer} from 'node:tls';
import {heartbeat} from './heartbeat.mjs';
import {limit,send} from './peer.mjs';
import {frames,isBeat,reportFrame} from './run-report.mjs';
import {reader} from './transport.mjs';

export const peerLimitMs=3000;
// Why a hop goes through the coordinator.
export const relayReasons=['not-enabled','no-address','unreachable','refused','shorter'];
const alpn='moenet-peer/1',pings=5,beat=reportFrame(frames.beat);
const sessionForm=/^[a-f0-9]{32}$/,idForm=/^[a-f0-9]{16}$/;
export const newPeerSession=()=>randomBytes(16).toString('hex');
const nameOf=(session,id)=>{
  if(!sessionForm.test(session)||!idForm.test(id)) throw Error('Invalid peer session');
  return id+'.'+session+'.peer.moenet.test';
};

// A self-signed X.509 certificate, because Node cannot make one and a worker
// needs no OpenSSL. RFC 5280 names the fields.
const tlv=(tag,...parts)=>{
  const body=Buffer.concat(parts),n=body.length;
  return Buffer.concat([Buffer.from(n<128?[tag,n]:n<256?[tag,0x81,n]:[tag,0x82,n>>8,n&255]),body]);
};
const seq=(...parts)=>tlv(0x30,...parts),oid=hex=>tlv(6,Buffer.from(hex,'hex'));
const utc=date=>tlv(0x17,Buffer.from(date.toISOString().replace(/^20|[-:T]|\.\d+/g,'')));
export function temporaryIdentity(session,id,now=Date.now()) {
  const dns=nameOf(session,id),{privateKey,publicKey}=generateKeyPairSync('ec',{namedCurve:'prime256v1'});
  const algorithm=seq(oid('2a8648ce3d040302')); // ecdsa-with-SHA256
  const name=seq(tlv(0x31,seq(oid('550403'),tlv(0x0c,Buffer.from('moenet peer')))));
  const serial=randomBytes(16);
  serial[0]=serial[0]&0x7f|0x40;
  const day=24*60*60*1000;
  const body=seq(tlv(0xa0,tlv(2,Buffer.from([2]))),tlv(2,serial),algorithm,name,seq(utc(new Date(now-day)),utc(new Date(now+2*day))),name,
    publicKey.export({type:'spki',format:'der'}),
    tlv(0xa3,seq(seq(oid('551d11'),tlv(1,Buffer.from([255])),tlv(4,seq(tlv(0x82,Buffer.from(dns))))))));
  const der=seq(body,algorithm,tlv(3,Buffer.from([0]),sign('sha256',body,privateKey)));
  return {key:privateKey.export({type:'pkcs8',format:'pem'}),cert:'-----BEGIN CERTIFICATE-----\n'+der.toString('base64').replace(/(.{64})(?=.)/g,'$1\n')+'\n-----END CERTIFICATE-----\n'};
}

// The certificate of one machine for one session. It names both, so one from
// another session or machine is refused here already.
export function readPeerCertificate(pem,session,id) {
  if(typeof pem!=='string'||pem.length>2048) throw Error('Invalid peer certificate');
  let cert;
  try {cert=new X509Certificate(pem);} catch {throw Error('Invalid peer certificate');}
  if(cert.subjectAltName!=='DNS:'+nameOf(session,id)||cert.publicKey.asymmetricKeyDetails?.namedCurve!=='prime256v1'||
     !cert.verify(cert.publicKey)) throw Error('This certificate belongs to another machine or session');
  return cert;
}

export function peerAddress(text) {
  const found=/^(?:\[([0-9a-f:.]+)\]|([a-z0-9.-]+)):(\d{1,5})$/i.exec(String(text)),host=found?.[1]??found?.[2],port=Number(found?.[3]);
  if(!host||host.length>253||(found[1]&&isIP(host)!==6)||port<1||port>65535) throw Error('Expected HOST:PORT as a peer address, not '+String(text).slice(0,80));
  return {host,port};
}

// Both ends compare the whole certificate. The TLS handshake has then proved
// that the other side holds its private key. Certificate authorities and dates
// play no part, so clocks that differ between two homes do no harm.
const settings=(identity)=>({key:identity.key,cert:identity.cert,minVersion:'TLSv1.3',maxVersion:'TLSv1.3',ALPNProtocols:[alpn],rejectUnauthorized:false});
const shown=socket=>socket.alpnProtocol===alpn?socket.getPeerX509Certificate()?.raw:undefined;
const same=(a,b)=>Boolean(a&&b)&&createHash('sha256').update(a).digest().equals(createHash('sha256').update(b).digest());

const mark=(text,value=0)=>{const b=Buffer.alloc(16);b.write(text);b.writeDoubleLE(value,8);return b;};
const kindOf=raw=>raw.toString('latin1',0,4);

class PeerLink {
  constructor(socket,read,rttMs,beating) {
    Object.assign(this,{socket,read,rttMs});
    this.life=heartbeat(socket,beat,beating);
  }
  get lost() {return this.socket.destroyed||this.socket.readableEnded;}
  // The next header. It stays available until it is taken, so a session that
  // reloads its layers does not lose what is already on its way.
  header() {return this.waiting??=this.read(16,true);}
  taken() {this.waiting=undefined;}
  // The other direction carries signs of life only.
  async drain() {
    for(;;) {
      const raw=await this.header();
      this.taken();
      if(!raw) return;
      if(!isBeat(raw)) throw Error('Unexpected data on a link between two GPU machines');
    }
  }
  close() {
    this.life.stop();
    this.socket.destroy();
  }
}

// The dialing side measures the round trip and tells the other one.
async function greet(socket,read) {
  const times=[];
  for(let i=0;i<pings;i++) {
    const start=performance.now();
    await send(socket,mark('MNP1',i));
    const raw=await read(16);
    if(!raw.equals(mark('MNP2',i))) throw Error('Wrong answer on a peer link');
    times.push(performance.now()-start);
  }
  const rttMs=times.sort((a,b)=>a-b)[pings>>1];
  await send(socket,mark('MNP3',rttMs));
  return rttMs;
}
async function answer(socket,read) {
  for(;;) {
    const raw=await read(16),kind=kindOf(raw),value=raw.readDoubleLE(8);
    if(kind==='MNP3'&&Number.isFinite(value)&&value>=0) return value;
    if(kind!=='MNP1') throw Error('Wrong greeting on a peer link');
    await send(socket,mark('MNP2',value));
  }
}

export async function dialPeer({address,identity,expected,ms=peerLimitMs,beating}) {
  const {host,port}=address,socket=connect({...settings(identity),host,port,servername:''});
  socket.on('error',()=>{});
  socket.setNoDelay(true);
  try {
    return await limit((async()=>{
      await once(socket,'secureConnect');
      if(!same(shown(socket),expected.raw)) throw Object.assign(Error('Another certificate than introduced'),{refused:true});
      const read=reader(socket,true);
      return new PeerLink(socket,read,await greet(socket,read),beating);
    })(),ms);
  } catch(e) {
    socket.destroy();
    throw e;
  }
}

// Waits for the introduced neighbours, each one once, and closes the port when
// they are all here or the time is up. `expected` maps their codes to
// certificates. Returns the links that came about.
export async function listenPeers({host,port,identity,expected,ms=peerLimitMs,beating}) {
  const links=new Map(),open=new Set(),done=Promise.withResolvers(),started=new Set();
  const server=createServer({...settings(identity),requestCert:true,handshakeTimeout:ms});
  server.maxConnections=expected.size+16;
  server.on('error',e=>done.reject(e));
  server.on('tlsClientError',()=>{});
  server.on('connection',socket=>{open.add(socket);socket.on('error',()=>{});socket.once('close',()=>open.delete(socket));});
  server.on('secureConnection',async socket=>{
    socket.on('error',()=>{});
    const shownCert=shown(socket),id=[...expected].find(([k,c])=>!started.has(k)&&same(shownCert,c.raw))?.[0];
    if(!id) return socket.destroy();
    started.add(id);
    try {
      socket.setNoDelay(true);
      const read=reader(socket,true),rttMs=await limit(answer(socket,read),ms);
      if(finished) throw Error('Too late');
      links.set(id,new PeerLink(socket,read,rttMs,beating));
      if(links.size===expected.size) done.resolve();
    } catch {socket.destroy();}
  });
  let finished=false;
  const timer=setTimeout(()=>done.resolve(),ms);
  try {
    server.listen({host,port,exclusive:true});
    await done.promise;
  } catch(e) {
    for(const l of links.values()) l.close();
    throw e;
  } finally {
    finished=true;
    clearTimeout(timer);
    server.close();
    // Whoever is still in a handshake was not one of them.
    const kept=new Set([...links.values()].map(l=>l.socket.remotePort+' '+l.socket.remoteAddress));
    for(const s of open) if(!kept.has(s.remotePort+' '+s.remoteAddress)) s.destroy();
  }
  return links;
}
