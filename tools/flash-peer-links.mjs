// Use the same introductions, port observations and temporary TLS identities
// as Nano. Only adjacent, consenting sites on this approved Flash route meet.
import {createHash} from 'node:crypto';
import {isIP} from 'node:net';
import {PeerSite,introduceMachines} from './gpu-peer-links.mjs';
import {flashLinkSession} from '../runtime/wan/flash-chain.mjs';
import {plainAddress} from '../runtime/wan/link-class.mjs';
import {isBeat} from '../runtime/wan/run-report.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {maxBoxes} from '../runtime/wan/layer-files.mjs';

const maxBody=65536,exchangeMs=45000;
const formatOf=(session,kind)=>flashLinkSession(session,kind==='local'?'lan':'wan').format;

// Keep control on the enrolled socket, strictly before FLH2. Its ordinary
// 16-byte reader already handles heartbeats and final release/revocation.
// Padding keeps bodies distinct from both header sizes (16 and 53).
async function writeControl(path,body) {
  const data=Buffer.from(JSON.stringify(body).padEnd(64));
  if(data.length>maxBody) throw Error('Flash introduction too large');
  const header=Buffer.alloc(16);
  header.write('FPN1');header.writeUInt32LE(data.length,4);
  await limit(send(path.socket,Buffer.concat([header,data])),15000);
}
async function readControl(path) {
  const head=await path.read(16),n=head.readUInt32LE(4);
  if(head.toString('latin1',0,4)!=='FPN1'||head.readBigUInt64LE(8)!==0n||n<64||n>maxBody)
    throw Error('Invalid Flash introduction');
  return JSON.parse(await limit(path.read(n),15000));
}

// Nano authenticated the session and both neighbouring enrollment IDs.
// Confirm direction, approved model route and format on the new socket
// before allowing either end to submit a single inference frame.
async function confirm(link,session,index,other,format) {
  const mark=(from,to)=>createHash('sha256').update(JSON.stringify(
    ['moenet-flash-peer/1',session.fingerprint,from,to,format])).digest();
  const read=async()=>{
    let head;
    do head=await link.read(16); while(isBeat(head));
    if(!Buffer.concat([head,await link.read(16)]).equals(mark(other,index)))
      throw Error('Direct Flash route mismatch');
  };
  await limit(Promise.all([send(link.socket,mark(index,other)),read()]),6000);
  if(link.lost) throw Error('Lost direct Flash link');
  return {socket:link.socket,read:link.read,format};
}

async function prepare(site,session,index,edges) {
  const peers={};
  if(!Array.isArray(edges)||!edges.length||edges.length>2) throw Error('Invalid Flash neighbours');
  await Promise.all(edges.map(async({id,other,kind,format})=>{
    const direction=other<index?'before':'after';
    const link=site.links.get(id);
    if(!Number.isInteger(other)||other<1||other>=session.sites.length||Math.abs(index-other)!==1||
       !link||link.lost||peers[direction]||!['local','internet'].includes(kind)||format!==formatOf(session,kind))
      throw Error('Invalid direct Flash edge');
    peers[direction]=true;
    peers[direction]=await confirm(link,session,index,other,format);
  }));
  return peers;
}

// Only one reader may own this path. After the start acknowledgment the
// ordinary Flash handshake takes it back, also when all hops use the relay.
export async function waitFlashPeers(path,session,index,settings,log) {
  const site=new PeerSite(settings);
  const close=()=>site.close();
  path.socket.once('close',close);
  path.closePeers=close;
  const until=performance.now()+path.waitMs;
  let candidate;
  try {
    for(let i=0;i<24;i++) {
      const left=until-performance.now();
      if(left<=0) throw Error('Flash peer setup expired');
      const msg=await limit(readControl(path),left);
      if(msg.route!==session.fingerprint) throw Error('Wrong Flash introduction route');
      if(typeof msg.start==='boolean') {
        if(!msg.start) close();
        else if(!candidate) throw Error('Unconfirmed direct Flash link');
        path.peers=msg.start?candidate:undefined;
        await writeControl(path,{ready:true});
        path.waitMs=Math.max(1,until-performance.now());
        const directions=Object.keys(path.peers??{});
        log(directions.length?'Flash direct link active: '+directions.join(' and '):'Flash using coordinator relay.');
        return;
      }
      let result;
      if(msg.edges!==undefined) {
        try {
          candidate=await prepare(site,session,index,msg.edges);
          result={ready:true};
        } catch {close();candidate=undefined;result={ready:false};}
      } else if(msg.peer) {
        try {result=await site.handle(msg.peer);}
        catch {close();result={};}
      } else throw Error('Unknown Flash peer message');
      await writeControl(path,result);
    }
    throw Error('Too many Flash introductions');
  } catch(e) {
    close();
    throw e;
  }
}

// Ensure a worker cannot advertise another machine's external endpoint
// through automatic discovery. Only addresses witnessed on its authenticated
// sockets during this preparation are eligible.
async function talk(entry,session,body) {
  const seen=body.peer?.prepare?.some(p=>p.family===4)?entry.observed=new Set():undefined;
  try {
    await writeControl(entry.path,{route:session.fingerprint,...body});
    const answer=await limit(readControl(entry.path),exchangeMs);
    if(seen&&Array.isArray(answer?.ports))
      answer.ports=answer.ports.filter(p=>seen.delete(JSON.stringify([p?.seen?.host,p?.seen?.port])));
    const host=plainAddress(entry.socket.remoteAddress);
    if(body.peer?.prepare?.some(p=>p.family===6)&&Array.isArray(answer?.ports))
      answer.ports=answer.ports.filter(p=>host&&isIP(host)===6&&plainAddress(p?.seen?.host)===host);
    if(answer?.ipv6&&(!host||isIP(host)!==6)) delete answer.ipv6;
    return answer;
  } catch(e) {
    // An interrupted control exchange cannot be reused as a frame stream.
    entry.socket.destroy();throw e;
  } finally {delete entry.observed;}
}

export async function introduceFlash(group,session,log) {
  const ids=group.map(m=>m.id);
  if(group.length>maxBoxes||new Set(ids).size!==ids.length||group.length!==session.sites.length-1||
     group.some((m,i)=>m.site!==session.sites[i+1].id||m.fingerprint!==session.fingerprint))
    throw Error('Incorrect Flash peer membership');
  const machines=group.map(m=>({id:m.id,host:m.socket.remoteAddress,enabled:m.peerLinks,
    rttMs:m.path.link.rttMs,talk:peer=>talk(m,session,{peer})}));
  const broker=await introduceMachines(machines,{formatOf:kind=>formatOf(session,kind)});
  const edges=group.slice(1).map((b,i)=>broker.links.find(l=>l.ids.includes(ids[i])&&l.ids.includes(b.id)));
  const hops=edges.map(e=>e?'direct':'relay');
  const neighbors=group.map(()=>[]);
  let ok=await broker.keep({ids,hops});
  if(ok) {
    edges.forEach((edge,i)=>{
      if(!edge) return;
      for(const [a,b] of [[i,i+1],[i+1,i]])
        neighbors[a].push({id:ids[b],other:b+1,kind:edge.link,format:edge.format});
    });
    const checked=await Promise.all(group.map(async(m,i)=>!neighbors[i].length||
      (await talk(m,session,{edges:neighbors[i]})).ready===true));
    ok=checked.every(Boolean);
  }
  // A failed probe falls back before any FLH2 handshake. Tell both ends
  // to drop the candidate, including any healthy half of a failed pair.
  await Promise.all(group.map(async(m,i)=>{
    if(!m.peerLinks) return;
    const ack=await talk(m,session,{start:ok&&neighbors[i].length>0});
    if(ack?.ready!==true) throw Error('Missing Flash peer confirmation');
  }));
  const reasons=broker.relayed({ids,hops});
  return edges.map((edge,i)=>{
    const hop={from:group[i].site,to:group[i+1].site};
    const info=edge&&ok?{mode:'direct',format:edge.format,rttMs:edge.rttMs,link:edge.link}:
      {mode:'relay',reason:edge?'unreachable':reasons[i]??'not-enabled'};
    log('Flash '+hop.from+' -> '+hop.to+' '+info.mode+' ('+(info.reason??info.format)+')');
    return {...hop,...info};
  });
}
