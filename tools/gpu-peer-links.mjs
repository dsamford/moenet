// Introduces workers to each other for one session, over the connections that
// each of them already has to the coordinator. Off unless the coordinator and
// both workers were started with --peer-links.
import {ownView,agree} from '../runtime/wan/link-class.mjs';
import {dialPeer,listenPeers,newPeerSession,peerAddress,peerLimitMs,readPeerCertificate,relayReasons,temporaryIdentity} from '../runtime/wan/peer-link.mjs';

const localMbps=1000;

// The worker's part. It holds the keys of the current session and its links.
export class PeerSite {
  // `identity` makes this site's credentials for a session. Together with the
  // certificates that arrive in an introduction, that is all the trust there is.
  constructor({id,address,listen,site={},identity=temporaryIdentity,limitMs=peerLimitMs}) {
    Object.assign(this,{id,site,make:identity,limitMs,links:new Map()});
    this.address=address===undefined?undefined:peerAddress(address);
    this.listen=listen===undefined?this.address&&{host:'0.0.0.0',port:this.address.port}:peerAddress(listen);
    if(this.listen&&!this.address) throw Error('--peer-listen needs --peer-address');
  }
  // What the owner of this machine should know before anything is shared.
  notice() {
    const shown=a=>(a.host.includes(':')?'['+a.host+']':a.host)+':'+a.port;
    return 'Direct links to other workers are on. '+(this.address?'The owners of neighbouring machines will learn this address: '+shown(this.address):
      'This machine only connects out. The owners of neighbouring machines will see the address that its connection comes from');
  }
  async handle({session,introduce,keep}) {
    if(introduce===undefined&&keep===undefined) {
      this.close();
      Object.assign(this,{session,own:this.make(session,this.id)});
      return {certificate:this.own.cert,address:this.address};
    }
    if(!this.own||session!==this.session) throw Error('Unknown peer session');
    if(keep) {
      for(const [id,link] of this.links) if(!keep.includes(id)) {link.close();this.links.delete(id);}
      return {kept:[...this.links].filter(([,l])=>!l.lost).map(([id])=>id)};
    }
    if(!Array.isArray(introduce)||introduce.length>64) throw Error('Invalid introduction');
    const list=introduce.map(({id,certificate,address})=>({id,expected:readPeerCertificate(certificate,session,id),address:address&&peerAddress(address.host.includes(':')?'['+address.host+']:'+address.port:address.host+':'+address.port)}));
    const mine={identity:this.own,ms:this.limitMs},waiting=list.filter(l=>!l.address),out=[];
    const note=(id,link,reason)=>{
      if(!link) return out.push({id,ok:false,reason});
      this.links.get(id)?.close();
      this.links.set(id,link);
      const {localAddress,remoteAddress}=link.socket;
      out.push({id,ok:true,rttMs:link.rttMs,view:ownView({...this.site,codes:[id],localAddress,remoteAddress,rttMs:link.rttMs})});
    };
    await Promise.all([
      ...list.filter(l=>l.address).map(async({id,expected,address})=>{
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
    this.own=this.session=undefined;
  }
}

const both=(a,b)=>[a,b].sort().join(' ');
// The coordinator's part. `machines` are {id, enabled, talk, up, down}. `talk`
// sends one message to a worker and returns its answer.
export async function introduceMachines(machines,{formatOf,sessionId=newPeerSession()}) {
  const reasons=new Map(),links=[],able=machines.filter(m=>m.enabled),known=new Map();
  const talk=async(m,message)=>{try {return await m.talk({session:sessionId,...message});} catch {m.enabled=false;return undefined;}};
  if(able.length>1) await Promise.all(able.map(async m=>{
    const {certificate,address}=await talk(m,{})??{};
    try {
      readPeerCertificate(certificate,sessionId,m.id);
      if(address!==undefined&&address!==null) peerAddress(address.host.includes(':')?'['+address.host+']:'+address.port:address.host+':'+address.port);
      known.set(m.id,{certificate,address:address??undefined});
    } catch { /* It stays behind the relay. */ }
  }));
  const pairs=able.flatMap((a,i)=>able.slice(i+1).map(b=>[a,b])).filter(p=>p.every(m=>known.has(m.id)));
  // First one direction for every pair, then the other for those that failed.
  let open=pairs.map(([a,b])=>known.get(b.id).address?[a,b]:[b,a]);
  for(let round=0;round<2&&open.length;round++) {
    const tries=open.filter(([,to])=>known.get(to.id).address),asks=new Map();
    for(const [from,to] of open) if(!known.get(to.id).address&&!reasons.has(both(from.id,to.id))) reasons.set(both(from.id,to.id),'no-address');
    const ask=(m,entry)=>asks.set(m,[...(asks.get(m)??[]),entry]);
    for(const [from,to] of tries) {
      ask(from,{id:to.id,...known.get(to.id)});
      ask(to,{id:from.id,certificate:known.get(from.id).certificate});
    }
    const answers=new Map(await Promise.all([...asks].map(async([m,introduce])=>[m,await talk(m,{introduce})])));
    const said=(m,other)=>Array.isArray(answers.get(m)?.links)?answers.get(m).links.find(l=>l?.id===other.id):undefined;
    const next=[];
    for(const [from,to] of tries) {
      const a=said(from,to),b=said(to,from),key=both(from.id,to.id);
      if(a?.ok&&b?.ok&&Number.isFinite(a.rttMs)&&a.rttMs>=0) {
        reasons.delete(key);
        const {class:kind}=agree(a.view,b.view);
        const rates=[from.up,from.down,to.up,to.down].filter(Number.isFinite);
        links.push({ids:[from.id,to.id],rttMs:a.rttMs,link:kind,mbps:Math.max(kind==='local'?localMbps:0,rates.length?Math.min(...rates):0)||undefined,format:formatOf(kind,[from.id,to.id])});
      } else {
        reasons.set(key,[a,b].some(x=>x?.reason==='refused')?'refused':'unreachable');
        next.push([to,from]);
      }
    }
    open=next;
  }
  return {
    links,
    // Why each hop of a plan is not direct.
    relayed:({ids,hops})=>hops.map((way,i)=>{
      if(way==='direct') return undefined;
      const [a,b]=[ids[i],ids[i+1]];
      if(links.some(l=>l.ids.includes(a)&&l.ids.includes(b))) return 'shorter';
      const reason=reasons.get(both(a,b));
      return relayReasons.includes(reason)?reason:'not-enabled';
    }),
    // Only the links of the chosen chain stay open.
    async keep({ids=[],hops=[]}={}) {
      const wanted=new Map();
      hops.forEach((way,i)=>{if(way==='direct') for(const [a,b] of [[ids[i],ids[i+1]],[ids[i+1],ids[i]]]) wanted.set(a,[...(wanted.get(a)??[]),b]);});
      await Promise.all([...known.keys()].map(async id=>{
        const m=machines.find(m=>m.id===id),keep=wanted.get(id)??[],answer=await talk(m,{keep});
        if(keep.some(k=>!answer?.kept?.includes(k))) throw Error('A direct link was lost while the session was planned. Start the run again');
      }));
    }
  };
}
