// Fixed expert sets for the lifetime of a resident assignment. Prices are
// microseconds per observed batch. This module never opens a file or a GPU.
import {kernelPolicy,poolAllowed,poolPair} from './expert-pool.mjs';

const MiB=2**20,margin=512*MiB,ipcBytes=16*MiB;
const integer=(v,lo,hi)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;
const positive=n=>Number.isFinite(n)&&n>0&&n<=1e6;
const keys=(v,names)=>v&&typeof v==='object'&&!Array.isArray(v)&&
  Object.keys(v).length===names.length&&names.every(k=>Object.hasOwn(v,k));
const requireExact=(ok,why)=>{if(!ok) throw Error('Invalid exact expert placement: '+why);};
const device=(s,id)=>s+'/'+id;
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const units=1e6;
// Bound the local native launch text before promising a layout. Reserve
// room for the digest header and one block/backend/PCI prefix per record.
// Include a separator for every ID, even the last one on a line.
const maxText=30000,header=180,prefix=44;
const idBytes=ids=>ids.reduce((n,id)=>n+(id<10?2:id<100?3:4),0);
export function exactExpertBytes(model) {
  if(model==='nano') return 2*768*4096*17/32;
  if(model==='flash') return 2*1536*7168*17/32;
  throw Error('Unknown exact expert model');
}

function bytesOf(text,n) {
  requireExact(typeof text==='string'&&text.length===4*Math.ceil(n/3),'malformed cost data');
  const bytes=Buffer.from(text,'base64');
  requireExact(bytes.length===n&&bytes.toString('base64')===text,'malformed cost data');
  return bytes;
}
function unpack(b) {
  const packed=bytesOf(b.tiles,256),use=bytesOf(b.usage,128);
  const groups=Array.from({length:16},(_,i)=>({ids:[],jobs:use.readUInt32LE(8*i)/units,distinct:use.readUInt32LE(8*i+4)/units}));
  for(let i=0;i<512;i++) groups[(packed[i>>1]>>((i&1)*4))&15].ids.push(i);
  const jobs=sum(groups.map(x=>x.jobs)),distinct=sum(groups.map(x=>x.distinct));
  requireExact(groups.every(g=>g.ids.length===32&&g.distinct<=g.jobs&&g.distinct<=32)&&
    jobs>=9.99999&&jobs<=160.00001&&distinct>=9.99999&&distinct<=jobs+1e-5,'invalid group counts');
  return {groups,jobs,distinct};
}

// Every Flash site reconstructs the same map. Validate all nested input
// before evaluating costs, including maps from a remote coordinator.
export function validateExact(x,model,cards) {
  const count=model==='flash'?36:28;
  requireExact(keys(x,['version','maxHelpers','maxExperts','rates','edges','blocks','fixed'])&&
    x.version===1&&integer(x.maxHelpers,1,12)&&integer(x.maxExperts,1,480)&&
    Array.isArray(x.rates)&&x.rates.length===cards.length&&Array.isArray(x.edges)&&x.edges.length<=512&&
    Array.isArray(x.blocks)&&integer(x.blocks.length,1,count)&&Array.isArray(x.fixed)&&x.fixed.length<=count*12,'policy');
  for(const r of x.rates) requireExact(Array.isArray(r)&&r.length===2&&positive(r[0])&&positive(r[1]),'card rates');
  const links=new Set(),blocks=new Map();
  for(const edge of x.edges) {
    requireExact(Array.isArray(edge)&&edge.length===4,'link');
    const [i,j,latency,bandwidth]=edge;
    requireExact(integer(i,0,cards.length-1)&&integer(j,0,cards.length-1)&&i!==j&&cards[i].site===cards[j].site&&
      !links.has(i+'/'+j)&&(latency===0||positive(latency))&&positive(bandwidth),'directed link');
    links.add(i+'/'+j);
  }
  for(const b of x.blocks) {
    requireExact(keys(b,['layer','tiles','usage'])&&integer(b.layer,1,count)&&!blocks.has(b.layer),'layer');
    blocks.set(b.layer,unpack(b));
  }
  const owners=new Map(),targets=new Map();
  for(const m of x.fixed) {
    requireExact(keys(m,['site','from','to','layer','ids','jobs','distinct'])&&blocks.has(m.layer)&&
      Array.isArray(m.ids)&&integer(m.ids.length,1,x.maxExperts)&&Number.isFinite(m.jobs)&&Number.isFinite(m.distinct)&&
      m.jobs>=m.distinct-1e-8&&m.distinct>=0&&m.distinct<=m.ids.length+1e-8,'fixed group');
    const index=id=>cards.findIndex(c=>c.site===m.site&&c.id===id);
    const i=index(m.from),j=index(m.to);
    requireExact(links.has(i+'/'+j),'missing fixed link');
    if(!owners.has(m.layer)) owners.set(m.layer,{i,ids:new Set(),helpers:new Set(),jobs:0,distinct:0});
    const o=owners.get(m.layer),b=blocks.get(m.layer);
    requireExact(o.i===i&&!o.helpers.has(j),'ambiguous owner or helper');
    o.helpers.add(j);
    if(!targets.has(i)) targets.set(i,new Set());
    targets.get(i).add(j);
    for(const [k,id] of m.ids.entries()) {
      requireExact(integer(id,0,511)&&(!k||m.ids[k-1]<id)&&!o.ids.has(id),'duplicate or unordered ID');
      o.ids.add(id);
    }
    o.jobs+=m.jobs;o.distinct+=m.distinct;
    requireExact(o.ids.size<=x.maxExperts&&targets.get(i).size<=x.maxHelpers&&o.jobs<=b.jobs+1e-5&&
      o.distinct<=b.distinct+1e-5,'fixed assignments exceed policy');
  }
}

// Models owner work and each helper queue as parallel; host transfers
// contend. Batch presence sums bound the chance of needing a helper.
// Never use the suffix histogram for a different set of experts.
export function exactLayout({model,cards,plan,partial=false}) {
  const x=plan?.exact;
  if(!x) return;
  const failed={fits:false};
  const bytes=exactExpertBytes(model),latent=model==='nano'?768:1536;
  const ids=new Map(plan.cards.map((c,i)=>[device(c.site,c.id),i]));
  const idx=cards.map(d=>ids.get(device(d.site,d.id)));
  if(idx.some(i=>i===undefined)||new Set(idx).size!==cards.length||cards.some(c=>!Number.isSafeInteger(c.spareBytes))) return failed;
  const available=new Map(idx.map((v,k)=>[v,k])),links=cards.map(()=>new Map());
  for(const [a,b,latency,bandwidth] of x.edges) {
    const i=available.get(a),j=available.get(b);
    if(i===undefined||j===undefined) continue;
    const from=cards[i],to=cards[j];
    if(from.site!==to.site||!poolPair(from.worker,to.worker)||!poolAllowed(from.worker,to.worker,plan.inexact)||
      from.expertIpc===false||to.expertIpc===false||
      from.worker.expertIpc===false||to.worker.expertIpc===false||
      model==='nano'&&(!from.nanoSplit||!to.nanoSplit)) continue;
    links[i].set(j,{latency,bandwidth});
  }
  const blocks=new Map(x.blocks.map(b=>[b.layer,unpack(b)]));
  const work=(i,distinct,jobs)=>{
    const [bw,tops]=x.rates[idx[i]];
    return Math.max(distinct*bytes/(1000*bw),jobs*bytes*(64/17)/(1e6*tops));
  };
  function price(i,b,groups) {
    if(!groups.size) return 0;
    let jobs=b.jobs,reads=b.distinct,helper=0,transfer=0,slowest=Infinity;
    for(const [j,p] of groups) {
      const {latency,bandwidth}=links[i].get(j);
      jobs-=p.jobs;reads-=p.distinct;
      helper=Math.max(helper,work(j,p.distinct,p.jobs));
      transfer+=Math.min(1,p.distinct)*latency+4*p.jobs*(3*latent+2)/(1000*bandwidth);
      slowest=Math.min(slowest,bandwidth);
    }
    transfer+=4*(b.jobs/10)*(latent+10)/(1000*slowest);
    return Math.round(Math.max(work(i,reads,jobs),helper)+transfer-work(i,b.distinct,b.jobs));
  }
  const zeros=()=>cards.map(()=>0),deltas=zeros(),ipc=zeros(),costUs=zeros();
  const owned=cards.map(()=>new Map()),partners=cards.map(()=>new Set());
  const text=cards.map(()=>header);
  const room=i=>cards[i].spareBytes-deltas[i]-ipc[i]-(ipc[i]?margin:0);
  const add=(i,j,layer,p)=>{
    const bank=owned[i].get(layer)??new Map();
    const charge=(bank.has(j)?0:prefix)+idBytes(p.ids);
    if(text[i]+charge>maxText) return false;
    if(!partners[i].has(j)) {
      if(partners[i].size>=x.maxHelpers) return false;
      ipc[i]+=ipcBytes;ipc[j]+=ipcBytes;
      partners[i].add(j);
    }
    const group=bank.get(j)??{ids:[],distinct:0,jobs:0};
    group.ids.push(...p.ids);group.jobs+=p.jobs;group.distinct+=p.distinct;
    bank.set(j,group);owned[i].set(layer,bank);
    text[i]+=charge;
    deltas[i]-=p.ids.length*bytes;deltas[j]+=p.ids.length*bytes;
    return true;
  };
  if(x.fixed.length) {
    for(const m of x.fixed) {
      if(partial&&!cards.some(c=>c.site===m.site)) continue;
      const i=cards.findIndex(c=>c.site===m.site&&c.id===m.from),j=cards.findIndex(c=>c.site===m.site&&c.id===m.to);
      if(i>=0&&j>=0&&poolPair(cards[i].worker,cards[j].worker)&&!poolAllowed(cards[i].worker,cards[j].worker,plan.inexact))
        throw Error('Fixed mixed expert kernels require inexact:true in resident pricing');
      if(i<0||!links[i].has(j)||cards[i].firstLayer>m.layer||cards[i].lastLayer<m.layer||!add(i,j,m.layer,m)) return failed;
    }
  } else {
    // Resolve memory deficits before considering speed-only improvements.
    // Consider a range of tile counts per edge, including several layers
    // on the same pair. Re-evaluate contention after each allocation.
    const next=new Map();
    function choice(i,required,{minimum=0,via,credit=0}={}) {
      let best;
      for(const [layer,b] of blocks) {
        if(layer<cards[i].firstLayer||layer>cards[i].lastLayer) continue;
        const start=next.get(layer)??0,bank=owned[i].get(layer)??new Map(),prior=price(i,b,bank);
        if((start+1)*32>x.maxExperts) continue;
        for(const j of links[i].keys()) {
          if(via!==undefined&&j!==via) continue;
          const fresh=!partners[i].has(j);
          if(fresh&&partners[i].size>=x.maxHelpers) continue;
          const free=room(j)+credit-(fresh?ipcBytes:0)-(ipc[j]?0:margin);
          const limit=Math.min(Math.floor(x.maxExperts/32)-start,Math.floor(free/(32*bytes)));
          if(limit<1) continue;
          const old=bank.get(j),rows={jobs:0,distinct:0};
          let length=text[i]+(old?0:prefix);
          const trial=new Map(bank);
          for(let size=1;size<=limit;size++) {
            const t=b.groups[start+size-1];
            length+=idBytes(t.ids);
            if(length>maxText) break;
            rows.jobs+=t.jobs;rows.distinct+=t.distinct;
            trial.set(j,{jobs:(old?.jobs??0)+rows.jobs,distinct:(old?.distinct??0)+rows.distinct});
            const us=price(i,b,trial)-prior;
            if(!required&&us>=0) continue;
            const relief=size*32*bytes-(fresh?ipcBytes:0);
            const need=minimum||-room(i)+(ipc[i]?0:margin);
            if(relief<minimum||!required&&relief<need) continue;
            const score=required&&us>=0?us/Math.min(need,relief):us;
            if(!best||score<best.score||score===best.score&&size<best.size)
              best={score,size,j,layer,start,relief,jobs:rows.jobs,distinct:rows.distinct};
          }
        }
      }
      return best;
    }
    function apply(i,best) {
      const {j,layer,start,size,jobs,distinct}=best;
      next.set(layer,start+size);
      const ids=blocks.get(layer).groups.slice(start,start+size).flatMap(t=>t.ids);
      return add(i,j,layer,{ids,jobs,distinct});
    }
    // One extra hop, only after direct placement stalls. For A -> B,
    // move B's own experts to C if that makes room for at least one
    // more tile on B. There is no recursion, and each accepted choice
    // consumes a new tile. C cannot be A because A is over budget.
    function makeRoom(i) {
      let best;
      for(const j of links[i].keys()) {
        const fresh=!partners[i].has(j);
        if(fresh&&partners[i].size>=x.maxHelpers) continue;
        const minimum=32*bytes+(fresh?ipcBytes:0)+(ipc[j]?0:margin)-room(j);
        if(minimum<=0) continue;
        const move=choice(j,true,{minimum});
        if(!move) continue;
        const incoming=choice(i,true,{via:j,credit:move.relief});
        if(!incoming) continue;
        const score=move.score+incoming.score;
        if(!best||score<best.score) best={score,j,move,incoming};
      }
      return best&&apply(best.j,best.move)&&apply(i,best.incoming);
    }
    const order=cards.map((_,i)=>i).sort((a,b)=>room(a)-room(b)||a-b);
    for(const i of order) while(room(i)<0) {
      const move=choice(i,true);
      if(!(move?apply(i,move):makeRoom(i))) return failed;
    }
    for(const i of order) {
      let move;
      while((move=choice(i,false))) if(!apply(i,move)) return failed;
    }
  }
  if(cards.some((_,i)=>room(i)<0)) return failed;
  const moves=[];
  for(const [i,layers] of owned.entries()) for(const [layer,groups] of layers) {
    const us=price(i,blocks.get(layer),groups);
    if(!Number.isSafeInteger(us)||Math.abs(us)>600000000) return failed;
    costUs[i]+=Math.max(us,1-plan.cards[idx[i]].us[layer-1]);
    for(const [j,p] of groups) moves.push({site:cards[i].site,from:cards[i].id,to:cards[j].id,layer,
      ...kernelPolicy(cards[i].worker,cards[j].worker,plan.inexact),
      ids:p.ids.sort((a,b)=>a-b),experts:p.ids.length,bytes:bytes*p.ids.length});
  }
  return {fits:true,moves,deltas,ipc,costUs};
}
