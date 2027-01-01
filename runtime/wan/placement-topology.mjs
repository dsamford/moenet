// Coordinator-only evidence for the *next* admission. Store scalar link
// samples by enrolled worker ID. Never carry sockets, addresses, credentials,
// per-batch observations, or approval decisions across sessions.
import {estimatePipeline} from './site-cost.mjs';
import {flashCodec,flashFormats} from './flash-codec.mjs';
import {flashGeometry} from './flash-model.mjs';
import {pipelineDepth} from './lanes.mjs';

const validRtt=n=>Number.isFinite(n)&&n>=0&&n<=60000;
const validRate=n=>Number.isFinite(n)&&n>=0.001&&n<=1e6;
export function placementHistory({now=Date.now,ttlMs=15*60*1000}={}) {
  let last=[],until=0;
  return {
    record(links) {
      last=[];
      for(const {ids,rttMs,mbps,link} of links) {
        if(!Array.isArray(ids)||ids.length!==2||ids[0]===ids[1]||!validRtt(rttMs)) continue;
        last.push({ids:[...ids],rttMs,...(validRate(mbps)&&{mbps}),link:link==='local'?'local':'internet'});
      }
      until=now()+ttlMs;
    },
    samples(members) {
      if(now()>=until) return [];
      const names=new Map(members.map(({id,site})=>[id,site??id]));
      return last.filter(l=>l.ids.every(id=>names.has(id))).map(l=>({...l,ids:l.ids.map(id=>names.get(id))}));
    }
  };
}

const lex=(a,b)=>a.score-b.score||a.key.localeCompare(b.key,'en');

// A cold Flash offer has coordinator links but normally no peer timings
// yet. With evidence, find a lower cost order for the intermediate sites.
// Discovery already selected a tail-capable last site. Never rotate it,
// an explicit order, or fixed layer owners. The order is sent in the normal
// snapshot, so replay does not need (or receive) the coordinator's history.
export function orderFlashSites(sites,{relay,include,privateExperts,expertPlan,links={},peerCosts,
  rows=8,pipeline=5,format,formats}) {
  if(!relay||include?.length||privateExperts||expertPlan?.exact?.fixed?.length||sites.length<4||peerCosts===undefined||Array.isArray(peerCosts)&&!peerCosts.length)
    return sites;
  const names=new Set(sites.slice(1).map(s=>s.id));
  if(!Array.isArray(peerCosts)||peerCosts.length>names.size*(names.size-1)) throw Error('Invalid Flash peer cost count');
  const formatOf=link=>{
    const kind=link==='local'?'lan':'wan';
    return formats?.[kind]??format??flashFormats[kind];
  };
  const directions=new Map();
  for(const m of peerCosts) {
    if(!Array.isArray(m?.ids)||m.ids.length!==2||m.ids[0]===m.ids[1]||!m.ids.every(id=>names.has(id))||
       !validRtt(m.rttMs)||m.mbps!==undefined&&!validRate(m.mbps)||!['local','internet'].includes(m.link)||
       m.directed!==undefined&&typeof m.directed!=='boolean') throw Error('Invalid Flash peer cost');
    const entry={ids:m.ids,rttMs:m.rttMs,link:m.link,mbps:m.mbps,format:formatOf(m.link)};
    const [a,b]=m.ids;
    for(const k of m.directed?[a+'/'+b]:[a+'/'+b,b+'/'+a]) {
      if(directions.has(k)) throw Error('Duplicate Flash peer cost');
      directions.set(k,entry);
    }
  }
  const tail=sites.at(-1),candidates=sites.slice(1,-1),depth=pipelineDepth(pipeline,rows);
  const prices=new Map(sites.slice(1).map(s=>{
    const sample=Object.hasOwn(links,s.id)?links[s.id]:{};
    const link=sample.class??'internet';
    return [s,{id:s.id,rttMs:sample.rttMs,upMbps:sample.upMbps,downMbps:sample.downMbps,link,format:formatOf(link)}];
  }));
  // Only paths that were measured can displace the ordinary relay.
  const score=path=>{
    const chain=path.map(s=>prices.get(s)),edges=[];
    for(let i=1;i<path.length;i++) {
      const edge=directions.get(path[i-1].id+'/'+path[i].id);
      if(edge) edges.push(edge);
    }
    const {roundMs,batchMs}=estimatePipeline(chain,[],{rows,tile:flashGeometry.mtpDepth+1,depth,head:true,
      links:edges,wireSize:flashCodec.wireSize});
    return {path,key:path.map(s=>s.id).join('/'),score:Math.log(roundMs)+Math.log(batchMs)};
  };
  // At 4–6 sites this visits every order of the intermediate workers.
  // Longer chains bound the number of partial routes retained per step.
  let frontier=[{path:[]}];
  for(let k=0;k<candidates.length;k++) {
    const next=[];
    for(const {path} of frontier) for(const s of candidates)
      if(!path.includes(s)) next.push(score([...path,s,...(k+1===candidates.length?[tail]:[])]));
    frontier=next.sort(lex).slice(0,24);
  }
  const current=score(sites.slice(1)),best=frontier[0];
  return best.score<current.score-1e-9?[sites[0],...best.path]:sites;
}
