// Network and pipeline timing for a fixed ordered set of sites. The caller
// supplies model-specific wire sizes, stage costs, rows and any fixed costs.
import {phaseFormats} from './link-format.mjs';

const mbps=(bytes,rate)=>bytes*8/1000/(rate??100);
const total=list=>list.reduce((a,b)=>a+b,0);

// The direct link between two machines, in either direction.
const between=(links,a,b)=>links?.find(l=>l.ids.includes(a.id)&&l.ids.includes(b.id));

export function estimatePipeline(chain,cost,{rows,tile,depth,head,links,hops:fixed,wireSize,roundOtherMs=0,cardMs=0,
  expertPrefillMs=cost,expertServiceMs=[]}) {
  // Bytes to and from one machine. Only the last one sends the short reply.
  const hop=(m,i,n,phase)=>{
    const format=phaseFormats(m.format)[phase],short=head&&i===chain.length-1;
    return {out:mbps(wireSize(n,false,format),m.upMbps),back:mbps(wireSize(n,short,format),m.downMbps)};
  };
  // One batch around the chain. Every hop takes the shorter way, unless the
  // session has settled that already.
  const half=m=>(m.rttMs??50)/2;
  const trip=(n,phase,hops)=>{
    const each=chain.map((m,i)=>hop(m,i,n,phase)),last=chain.length-1;
    const legs=chain.slice(1).map((m,i)=>{
      const link=between(links,chain[i],m),relay=each[i].back+half(chain[i])+half(m)+each[i+1].out;
      const send=link?mbps(wireSize(n,false,phaseFormats(link.format)[phase]),link.mbps):undefined,direct=link?link.rttMs/2+send:Infinity;
      const way=hops?.[i]??(direct<relay?'direct':'relay');
      return {way,ms:way==='direct'?direct:relay,send,local:link?.link==='local'};
    });
    const outs=[chain[0],...chain.slice(1).filter((_,i)=>legs[i].way==='relay')],backs=[...chain.slice(0,-1).filter((_,i)=>legs[i].way==='relay'),chain[last]];
    const at=m=>each[chain.indexOf(m)],sum=(list,key,local)=>total(list.filter(m=>(m.link==='local')===local).map(m=>at(m)[key]));
    return {hops:legs.map(l=>l.way),ms:half(chain[0])+each[0].out+total(legs.map(l=>l.ms))+each[last].back+half(chain[last]),
      // Machines on the internet share the coordinator's connection, a local one
      // has its own, and so has a direct link.
      stages:[sum(outs,'out',false),sum(backs,'back',false),...outs.filter(m=>m.link==='local').map(m=>at(m).out),
        ...backs.filter(m=>m.link==='local').map(m=>at(m).back),...legs.filter(l=>l.way==='direct').map(l=>l.send)]};
  };
  const round=trip(tile,'decode',fixed),{hops}=round,linkMs=round.ms;
  const roundMs=roundOtherMs+total(cost)+cost.length*cardMs+linkMs;
  // Each stage already waits for helpers. Count that elapsed time once
  // around the loop. A GPU can also service jobs for several other stages,
  // so its aggregate device work bounds the period independently.
  const batch=trip(rows,'prefill',hops);
  const stages=[...expertPrefillMs.map(ms=>ms+cardMs),...expertServiceMs,...batch.stages];
  const loop=total(expertPrefillMs)+cost.length*cardMs+batch.ms;
  const batchMs=Math.max(...stages,loop/depth);
  return {hops,roundMs,linkMs,batchMs};
}
