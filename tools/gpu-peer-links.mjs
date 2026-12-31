// Introduces workers to each other for one session, over the connections that
// each of them already has to the coordinator. Off unless the coordinator and
// both workers were started with --peer-links.
import {lookup} from 'node:dns/promises';
import {isIP} from 'node:net';
import {limit} from '../runtime/wan/peer.mjs';
import {maxBoxes} from '../runtime/wan/layer-files.mjs';
import {agree,isPrivate,ownView,plainAddress,readView} from '../runtime/wan/link-class.mjs';
import {dialPeer,freshPort,isPublic6,listenPeers,meetPeer,newPeerSession,peerAddress,peerLimitMs,publicAddress6,readPeerCertificate,relayReasons,temporaryIdentity} from '../runtime/wan/peer-link.mjs';

const localMbps=1000,brokerMs=3000;
// Keep the per-round resource use of an eight-site mesh. A dial can
// require an observer connection from each end as well as the peer socket.
// Bound the introductions, not the links that stay open after setup.
const peersPerRound=7,pairsPerRound=28;
function introductionRounds(pairs) {
  const groups=[];
  for(const [a,b] of pairs) {
    let next=groups.find(g=>g.pairs.length<pairsPerRound&&
      (g.loads.get(a)??0)<peersPerRound&&(g.loads.get(b)??0)<peersPerRound);
    if(!next) {
      next={pairs:[],loads:new Map()};
      groups.push(next);
    }
    next.pairs.push([a,b]);
    for(const m of [a,b]) next.loads.set(m,(next.loads.get(m)??0)+1);
  }
  return groups;
}
const text=a=>(a.host.includes(':')?'['+a.host+']':a.host)+':'+a.port;
const okAddress=a=>a&&typeof a.host==='string'&&isIP(a.host)&&Number.isInteger(a.port)&&a.port>0&&a.port<65536;

// Resolve an owner's hostname once, then dial that numeric address. Public
// peers cannot name a destination on this machine's private network.
async function namedTarget(address,near) {
  const {host,port}=address;
  const ip=plainAddress(isIP(host)?host:(await limit(lookup(host),peerLimitMs)).address);
  if(!ip) return;
  if(isPrivate(ip)) return near===true?{host:ip,port}:undefined;
  if(isIP(ip)===6?!isPublic6(ip):/^(?:0|22[4-9]|23[0-9]|24[0-9]|25[0-5])\./.test(ip)) return;
  return {host:ip,port};
}
const sameNetwork=(a,b)=>Boolean(a&&b)&&(a===b||(isPrivate(a)&&isPrivate(b)));

// The worker's part. It holds the keys of the current session and its links.
export class PeerSite {
  // `identity` makes this site's credentials for a session. Together with the
  // certificates that arrive in an introduction, that is all the trust there is.
  // `observe(port)` opens a short connection to the coordinator from that port
  // and returns {seen, own}: this machine's address as seen there and as it is here.
  constructor({id,address,listen,site={},mesh=false,identity=temporaryIdentity,limitMs=peerLimitMs,brokerLimitMs=brokerMs,observe,address6=publicAddress6,meet=meetPeer}) {
    Object.assign(this,{id,site,make:identity,limitMs,brokerLimitMs,observe,address6,meet,links:new Map(),ports:new Map()});
    this.mesh=mesh===true;
    this.introduced=new Set();
    this.address=address===undefined?undefined:peerAddress(address);
    this.listen=listen===undefined?this.address&&{host:isIP(this.address.host)===6?'::':'0.0.0.0',port:this.address.port}:peerAddress(listen);
    if(this.listen&&!this.address) throw Error('--peer-listen needs --peer-address');
  }
  // What the owner of this machine should know before anything is shared.
  notice() {
    if(this.mesh) return 'Direct mesh links are on. All participating peers may learn the public address of this machine and peers on a shared network may learn a private address'+
      (this.address?' and the configured address '+text(this.address):'');
    return 'Direct links to other workers are on. Neighbours may learn a private address on a shared network. The owners of neighbouring machines will learn the public address of this machine'+
      (this.address?' and this one: '+text(this.address):'');
  }
  async handle({session,introduce,keep,prepare,meet,skipWarm}) {
    if(skipWarm!==undefined&&(!this.mesh||!Array.isArray(keep)||!Array.isArray(skipWarm)||
       skipWarm.length>=maxBoxes||skipWarm.length>keep.length||skipWarm.some(id=>!keep.includes(id)))) throw Error('Invalid peer retention');
    if([introduce,keep,prepare,meet].every(x=>x===undefined)) {
      this.close();
      Object.assign(this,{session,own:this.make(session,this.id)});
      return {certificate:this.own.cert,address:this.address,...(this.mesh&&{mesh:1}),...(this.observe&&{broker:1,...(this.address6()&&{ipv6:true})})};
    }
    if(!this.own||session!==this.session) throw Error('Unknown peer session');
    // A chain has at most two neighbours per worker. Mesh participants
    // can see every other worker, bounded across all rounds of this session.
    const operations=[introduce,keep,prepare,meet].filter(x=>x!==undefined);
    const allowed=this.mesh?(keep?maxBoxes-1:peersPerRound):2;
    if(operations.length!==1||!Array.isArray(operations[0])||operations[0].length>allowed) throw Error('Invalid introduction');
    const ids=operations[0].map(item=>keep?item:item?.id);
    if(ids.some(id=>typeof id!=='string'||!/^[a-f0-9]{16}$/.test(id)||id===this.id)||new Set(ids).size!==ids.length) throw Error('Invalid introduction');
    if(this.mesh) {
      const all=new Set([...this.introduced,...ids]);
      if(all.size>=maxBoxes) throw Error('Too many mesh peers');
      this.introduced=all;
    }
    if(keep) {
      for(const [id,link] of this.links) if(!keep.includes(id)||link.lost) {link.close();this.links.delete(id);}
      await Promise.all([...this.links].filter(([id])=>!skipWarm?.includes(id))
        .map(([id,link])=>limit(link.warm(),20000).catch(()=>{link.close();this.links.delete(id);})));
      return {kept:[...this.links].filter(([,l])=>!l.lost).map(([id])=>id)};
    }
    if(prepare) return {ports:await this.prepare(prepare)};
    if(meet) return {links:await this.meetAll(meet,session)};
    const list=introduce.map(({id,certificate,address,near})=>({id,near,expected:readPeerCertificate(certificate,session,id),address:address&&peerAddress(address.host.includes(':')?'['+address.host+']:'+address.port:address.host+':'+address.port)}));
    const mine={identity:this.own,ms:this.limitMs},waiting=list.filter(l=>!l.address),out=[];
    const note=(id,link,reason)=>out.push(this.note(id,link,reason));
    await Promise.all([
      ...list.filter(l=>l.address).map(async({id,expected,address,near})=>{
        address=await namedTarget(address,near).catch(()=>undefined);
        if(!address) return note(id,undefined,'refused');
        // The other side may open its port a moment later.
        const until=performance.now()+this.limitMs;
        for(;;) {
          try {return note(id,await dialPeer({address,expected,...mine,ms:Math.max(1,until-performance.now())}));}
          catch(e) {
            if(e.code!=='ECONNREFUSED'||performance.now()+100>until) return note(id,undefined,e.refused?'refused':'unreachable');
            await new Promise(r=>setTimeout(r,100));
          }
        }
      }),
      waiting.length&&(async()=>{
        let links=new Map();
        if(this.listen) try {links=await listenPeers({...this.listen,expected:new Map(waiting.map(l=>[l.id,l.expected])),...mine});}
        catch { /* The port is taken, for example. The other way or the relay remains. */ }
        for(const {id} of waiting) note(id,links.get(id),'unreachable');
      })()
    ]);
    return {links:out};
  }
  note(id,link,reason) {
    if(!link) return {id,ok:false,reason};
    this.links.get(id)?.close();
    this.links.set(id,link);
    const {localAddress,remoteAddress}=link.socket;
    return {id,ok:true,rttMs:link.rttMs,view:ownView({...this.site,codes:[id],localAddress,remoteAddress,rttMs:link.rttMs})};
  }
  // A port that just served another look-up binds, but then fails to connect
  // with EADDRNOTAVAIL. Another port helps there too.
  // A new port for each neighbour and try. Its public address is what the
  // coordinator sees, or for IPv6, where no router changes it, the own one.
  async prepare(list) {
    if(!this.observe||list.some(x=>![4,6].includes(x.family))) throw Error('Invalid peer preparation');
    return await Promise.all(list.map(async({id,family})=>{
      this.ports.delete(id);
      const host=family===6?this.address6():undefined;
      if(family===6) {
        const port=freshPort();
        if(host) this.ports.set(id,{port,localAddress:host});
        return {id,...(host&&{seen:{host,port}})};
      }
      for(let i=0;i<3;i++) {
        const port=freshPort();
        try {
          const {seen,own}=await this.observe(port);
          this.ports.set(id,{port,localAddress:own});
          // The coordinator shares this with a neighbour only on a shared network.
          return {id,seen,own:{host:own,port}};
        } catch(e) {if(!['EADDRINUSE','EADDRNOTAVAIL','EACCES'].includes(e.code)) break;}
      }
      return {id};
    }));
  }
  async meetAll(list,session) {
    return await Promise.all(list.map(async({id,certificate,address,client,delayMs,near})=>{
      const expected=readPeerCertificate(certificate,session,id),mine=this.ports.get(id);
      this.ports.delete(id);
      if(!mine||!okAddress(address)||!(delayMs>=0&&delayMs<=2000)) throw Error('Invalid introduction');
      const common={identity:this.own,ms:this.brokerLimitMs};
      try {
        // In one home no router needs to be opened. One side listens.
        if(near) {
          if(!isPrivate(address.host)) throw Error('Invalid introduction');
          if(!client) return this.note(id,(await listenPeers({...common,host:mine.localAddress,port:mine.port,expected:new Map([[id,expected]])})).get(id),'unreachable');
          const until=performance.now()+this.brokerLimitMs;
          for(;;) try {return this.note(id,await dialPeer({...common,address,expected,ms:Math.max(1,until-performance.now())}));}
          catch(e) {
            if(e.code!=='ECONNREFUSED'||performance.now()+100>until) throw e;
            await new Promise(r=>setTimeout(r,100));
          }
        }
        if(isPrivate(address.host)) throw Error('Invalid introduction');
        return this.note(id,await this.meet({...common,...mine,address,expected,client:client===true,delayMs}));
      } catch(e) {return this.note(id,undefined,e.refused?'refused':near?'unreachable':'routers');}
    }));
  }
  // The links of this machine's place in the chain.
  neighbours({hops=[],box,before,after}) {
    const get=(id,way)=>{
      if((way==='direct')!==(id!==undefined)) throw Error('Invalid neighbour in this session');
      if(id===undefined) return undefined;
      const link=this.links.get(id);
      if(!link||link.lost) throw Error('The direct link to a neighbour was lost before the start');
      return link;
    };
    return {before:get(before,hops[box-2]),after:get(after,hops[box-1])};
  }
  close() {
    for(const link of this.links.values()) link.close();
    this.links.clear();
    this.ports.clear();
    this.introduced.clear();
    this.own=this.session=undefined;
  }
}

const both=(a,b)=>[a,b].sort().join(' ');
// The coordinator's part. `machines` are {id, enabled, talk, up, down, rttMs}. `talk`
// sends one message to a worker and returns its answer.
export async function introduceMachines(machines,{formatOf,sessionId=newPeerSession(),mesh=false}) {
  if(mesh===true&&(machines.length>maxBoxes||new Set(machines.map(m=>m.id)).size!==machines.length))
    throw Error('Invalid mesh roster');
  // Do not compact the original order around opt-outs. Non-neighbours
  // must both have negotiated mesh before they can exchange endpoints.
  const candidate=m=>mesh===true&&m.mesh===true;
  const eligible=[];
  for(const [i,a] of machines.entries()) if(a.enabled) {
    for(let j=i+1;j<machines.length;j++) {
      const b=machines[j],adjacent=j===i+1;
      if(b.enabled&&(adjacent||candidate(a)&&candidate(b))) eligible.push({a,b,adjacent});
    }
  }
  // Pairs that dialed each other over IPv4 and didn't meet.
  const apart=new Set();
  const reasons=new Map(),links=[],able=[...new Set(eligible.flatMap(({a,b})=>[a,b]))],known=new Map();
  const talk=async(m,message)=>{try {return await m.talk({session:sessionId,...message});} catch {m.enabled=false;return undefined;}};
  if(able.length>1) await Promise.all(able.map(async m=>{
    const {certificate,address,broker,ipv6,mesh:advertised}=await talk(m,{})??{};
    try {
      readPeerCertificate(certificate,sessionId,m.id);
      if(address!==undefined&&address!==null) peerAddress(address.host.includes(':')?'['+address.host+']:'+address.port:address.host+':'+address.port);
      known.set(m.id,{certificate,address:address??undefined,broker:broker===1,ipv6:ipv6===true,mesh:candidate(m)&&advertised===1});
    } catch { /* It stays behind the relay. */ }
  }));
  const meshPair=(a,b)=>known.get(a)?.mesh&&known.get(b)?.mesh;
  const pairs=eligible.filter(({a,b,adjacent})=>known.has(a.id)&&known.has(b.id)&&
    (adjacent||meshPair(a.id,b.id))).map(({a,b})=>[a,b]);
  const joined=(a,b,x,y)=>{
    let kind,format,network;
    try {
      const u=readView(x.view),v=readView(y.view),forward=agree(u,v);
      kind=forward.class;
      if(meshPair(a.id,b.id)) network={[a.id]:forward,[b.id]:agree(v,u)};
      format=formatOf(kind,[a.id,b.id]);
    } catch {reasons.set(both(a.id,b.id),'refused');return;}
    const rates=[a.up,a.down,b.up,b.down].filter(Number.isFinite);
    reasons.delete(both(a.id,b.id));
    apart.delete(both(a.id,b.id));
    links.push({ids:[a.id,b.id],rttMs:x.rttMs,link:kind,mbps:Math.max(kind==='local'?localMbps:0,rates.length?Math.min(...rates):0)||undefined,format,
      ...(network&&{network})});
  };
  // A refusal from either end is final for this pair. A timeout on
  // another path must never replace it or schedule another introduction.
  const settled=(a,b,x,y)=>{
    if(x?.reason==='refused'||y?.reason==='refused') reasons.set(both(a.id,b.id),'refused');
    else if(x?.ok===true&&y?.ok===true&&Number.isFinite(x.rttMs)&&x.rttMs>=0&&x.rttMs===y.rttMs)
      joined(a,b,x,y);
    else return false;
    return true;
  };
  // Sends each machine its part of a list of [machine, entry], all at once.
  const spread=async(kind,entries)=>{
    const asks=new Map();
    for(const [m,entry] of entries) asks.set(m,[...(asks.get(m)??[]),entry]);
    const answers=new Map(await Promise.all([...asks].map(async([m,list])=>[m,await talk(m,{[kind]:list})])));
    return field=>(m,other)=>Array.isArray(answers.get(m)?.[field])?answers.get(m)[field].find(l=>l?.id===other.id):undefined;
  };
  // Keep both endpoints and the IPv4 observation and dial together. Otherwise
  // a port could be stale by the time its peer receives the introduction.
  for(const group of introductionRounds(pairs)) await connect(group.pairs);
  // A busy machine can miss its few seconds, and the pair would stay on the relay for the
  // whole session. Once all others are done, such a pair tries again: over IPv4 from new
  // ports, and both directions of an address that an owner named. A wrong certificate doesn't.
  const missed=pairs.filter(p=>{
    const key=both(...p.map(m=>m.id)),why=reasons.get(key);
    return why!=='refused'&&(apart.has(key)||why==='unreachable'&&p.some(m=>known.get(m.id).address));
  });
  const again=new Set(apart);
  for(const group of introductionRounds(missed)) await connect(group.pairs,[4],again);
  async function connect(rest,families=[6,4],only) {
    // Two machines dial each other at the same moment. First over IPv6, where only
    // firewalls are in the way, then over IPv4.
    for(const family of families) {
      const able=rest.filter(p=>p.every(m=>known.get(m.id).broker&&(family===4||known.get(m.id).ipv6))&&
        (!only||only.has(both(...p.map(m=>m.id)))));
      if(!able.length) continue;
      const said=(await spread('prepare',able.flatMap(([a,b])=>[[a,{id:b.id,family}],[b,{id:a.id,family}]])))('ports');
      const entries=[],tried=[];
      for(const [a,b] of able) {
        let [x,y]=[said(a,b),said(b,a)];
        if(!okAddress(x?.seen)||!okAddress(y?.seen)||(family===6&&![x,y].every(z=>isPublic6(z.seen.host)))) continue;
        // Behind one router, or both beside the coordinator, their own addresses work.
        const near=family===4&&sameNetwork(x.seen.host,y.seen.host)&&[x,y].every(z=>okAddress(z.own)&&isIP(z.own.host)===4&&isPrivate(z.own.host));
        if(!near&&[x,y].some(z=>isPrivate(z.seen.host))) continue;
        const slow=Math.max(a.rttMs||0,b.rttMs||0),wait=m=>Math.min(2000,(slow-(m.rttMs||0))/2),at=z=>near?z.own:z.seen;
        tried.push([a,b]);
        if(family===4) apart.add(both(a.id,b.id));
        entries.push([a,{id:b.id,certificate:known.get(b.id).certificate,address:at(y),client:true,delayMs:wait(a),near}],
          [b,{id:a.id,certificate:known.get(a.id).certificate,address:at(x),client:false,delayMs:wait(b),near}]);
      }
      if(!tried.length) continue;
      const result=(await spread('meet',entries))('links'),done=new Set();
      for(const [a,b] of tried) {
        const x=result(a,b),y=result(b,a);
        if(settled(a,b,x,y)) done.add(both(a.id,b.id));
        else reasons.set(both(a.id,b.id),[x,y].find(z=>relayReasons.includes(z?.reason))?.reason??'unreachable');
      }
      rest=rest.filter(([a,b])=>!done.has(both(a.id,b.id)));
    }
    // Then the addresses that owners named. First one direction for every pair,
    // then the other for those that failed.
    let open=rest.map(([a,b])=>known.get(b.id).address?[a,b]:[b,a]);
    for(let round=0;round<2&&open.length;round++) {
      const tries=open.filter(([,to])=>known.get(to.id).address),entries=[];
      for(const [from,to] of open) if(!known.get(to.id).address&&!reasons.has(both(from.id,to.id))) reasons.set(both(from.id,to.id),'no-address');
      for(const [from,to] of tries) {
        entries.push([from,{id:to.id,certificate:known.get(to.id).certificate,address:known.get(to.id).address,near:sameNetwork(plainAddress(from.host),plainAddress(to.host))}],[to,{id:from.id,certificate:known.get(from.id).certificate}]);
      }
      if(!tries.length) break;
      const said=(await spread('introduce',entries))('links');
      const next=[];
      for(const [from,to] of tries) {
        const a=said(from,to),b=said(to,from),key=both(from.id,to.id);
        if(!settled(from,to,a,b)) {
          reasons.set(key,'unreachable');
          next.push([to,from]);
        }
      }
      open=next;
    }
  }
  const spares=new Map();
  return {
    links,
    // A healthy idle socket is not a model route. Only report confirmed
    // links, and never expose the mutable internal list to a planner.
    standby:id=>[...(spares.get(id)??[])],
    // Why each hop of a plan is not direct.
    relayed:({ids,hops})=>hops.map((way,i)=>{
      if(way==='direct') return undefined;
      const [a,b]=[ids[i],ids[i+1]];
      if(links.some(l=>l.ids.includes(a)&&l.ids.includes(b))) return 'shorter';
      const reason=reasons.get(both(a,b));
      return relayReasons.includes(reason)?reason:'not-enabled';
    }),
    // Both ends of a mesh socket skip the bulk warm-up together. Active
    // Flash neighbours confirm the route separately before model traffic.
    async keep({ids=[],hops=[],standby=false}={}) {
      spares.clear();
      const wanted=new Map(),extras=new Map(),kept=new Map();
      hops.forEach((way,i)=>{if(way==='direct') for(const [a,b] of [[ids[i],ids[i+1]],[ids[i+1],ids[i]]]) wanted.set(a,[...(wanted.get(a)??[]),b]);});
      if(standby===true) for(const {ids:[a,b]} of links) {
        if(!meshPair(a,b)||!ids.includes(a)||!ids.includes(b)||wanted.get(a)?.includes(b)) continue;
        extras.set(a,[...(extras.get(a)??[]),b]);
        extras.set(b,[...(extras.get(b)??[]),a]);
      }
      const ready=await Promise.all([...known.keys()].map(async id=>{
        const m=machines.find(m=>m.id===id),active=wanted.get(id)??[],keep=[...active,...(extras.get(id)??[])];
        const skipWarm=standby===true?keep.filter(other=>meshPair(id,other)):[];
        const answer=await talk(m,{keep,...(skipWarm.length&&{skipWarm})});
        const alive=Array.isArray(answer?.kept)?keep.filter(k=>answer.kept.includes(k)):[];
        kept.set(id,alive);
        return active.every(k=>alive.includes(k));
      }));
      if(ready.every(Boolean)) {
        for(const [id,others] of extras) spares.set(id,others.filter(k=>kept.get(id).includes(k)&&kept.get(k).includes(id)));
        return true;
      }
      await Promise.all(able.map(m=>talk(m,{keep:[]})));
      for(const link of links) reasons.set(both(...link.ids),'unreachable');
      links.length=0;
      return false;
    }
  };
}
